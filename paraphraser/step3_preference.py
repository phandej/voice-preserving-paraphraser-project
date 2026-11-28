"""Step 3: preference tuning (DPO). The fine-tuned model writes several drafts of each passage, a scorer ranks
them, and a second LoRA add-on learns to prefer the better draft of each pair.

    python -m paraphraser.step3_preference [--force] [--set preference.use_my_text_as_winner=false]

  1. WRITE  drafts_per_passage drafts of each training passage.
  2. SCORE  -1 if a draft changes a fact or the meaning; otherwise how much it sounds like me (style A).
  3. PAIR   best vs worst draft (if they differ enough), and my real text vs the worst draft.
  4. LEARN  DPO loss: make the better text more likely than the worse one, compared with the step-2 model.
            The step-2 model is the same network with the new add-on switched off, so no second copy is needed.
"""
import json
import math
import random
from collections import Counter

from .config import parse_args
from .data import append_jsonl, log, read_jsonl, set_seed, usable_pairs, write_jsonl
from .facts import facts_match
from .prompts import clean_output, rewrite_messages
from .style import fit_reward_checker


def reward(draft, original, meaning, style, min_meaning):
    """Hard checks first: a draft that changes a fact or the meaning gets -1, however good it sounds."""
    if not facts_match(original, draft)["ok"]:
        return -1.0, "changed a fact"
    if meaning < min_meaning:
        return -1.0, "changed the meaning"
    return float(style), "passed"


def preference_pairs(passages, min_gap, use_my_text):
    """passages: [{"id", "plain", "original", "drafts": [{"text", "reward"}]}] -> [{"plain", "better", "worse", "kind"}]"""
    pairs = []
    for p in passages:
        drafts = sorted(p["drafts"], key=lambda d: d["reward"], reverse=True)
        if not drafts:
            continue
        best, worst = drafts[0], drafts[-1]
        if (len(drafts) > 1 and best["reward"] > 0 and best["reward"] - worst["reward"] >= min_gap
                and best["text"].strip() != worst["text"].strip()):
            pairs.append({"id": p["id"], "plain": p["plain"], "better": best["text"], "worse": worst["text"],
                          "kind": "best vs worst"})
        # my real text is always a good answer; these pairs keep the model close to how I actually write
        if use_my_text and worst["text"].strip() != p["original"].strip():
            pairs.append({"id": p["id"], "plain": p["plain"], "better": p["original"], "worse": worst["text"],
                          "kind": "mine vs worst"})
    return pairs


def write_drafts(cfg, run, model, tok, passages, force):
    """Step 3.1, resumable: drafts already saved are kept."""
    P = cfg["preference"]
    path = run.file("dpo_drafts.jsonl")
    if force and path.exists():
        path.unlink()
    done = {d["id"] for d in read_jsonl(path)}
    todo = [p for p in passages if p["id"] not in done]
    from .models import generate
    for start in range(0, len(todo), P["batch_size"] * 4):
        chunk = todo[start:start + P["batch_size"] * 4]
        drafts = generate(model, tok, [rewrite_messages(p["plain"]) for p in chunk],
                          max_new_tokens=cfg["evaluate"]["max_new_tokens"],
                          temperature=P["temperature"], batch_size=P["batch_size"], n=P["drafts_per_passage"],
                          label="drafts")
        append_jsonl(path, [{"id": p["id"], "plain": p["plain"], "original": p["original"],
                             "drafts": [clean_output(t) for t in texts]} for p, texts in zip(chunk, drafts)])
    return read_jsonl(path)


def score_drafts(cfg, run, saved, style_checker):
    """Step 3.2: give every draft its reward."""
    from .meaning import MeaningScorer
    meaning = MeaningScorer(cfg["models"]["meaning"], batch_size=16)  # small batches: the model is still on the GPU
    flat = [(s, text) for s in saved for text in s["drafts"]]
    meanings = meaning.score([(text, s["original"]) for s, text in flat])
    styles = style_checker.sounds_like_me([text for _, text in flat])
    meaning.close()
    scored, reasons = {}, Counter()
    for (s, text), m, st in zip(flat, meanings, styles):
        value, why = reward(text, s["original"], m, st, cfg["pairs"]["min_meaning"])
        reasons[why] += 1
        entry = scored.setdefault(s["id"], {"id": s["id"], "plain": s["plain"], "original": s["original"], "drafts": []})
        entry["drafts"].append({"text": text, "reward": round(value, 4), "why": why, "meaning": round(m, 3), "style": round(st, 3)})
    write_jsonl(run.file("dpo_scored_drafts.jsonl"), list(scored.values()))
    return list(scored.values()), reasons


def main():
    cfg, run, args = parse_args("Step 3: preference tuning")
    P = cfg["preference"]
    if not P["enabled"]:
        log("preference.enabled is false; skipping.")
        return
    if (run.dpo_adapter / "adapter_config.json").exists() and not args.force:
        log(f"{run.dpo_adapter} already exists; add --force to train again.")
        return
    if not (run.sft_adapter / "adapter_config.json").exists():
        raise SystemExit("No fine-tuned model yet: run step 2 first.")
    set_seed(cfg["seed"])
    pairs = read_jsonl(run.pairs)
    passages = usable_pairs(pairs, "train", one_per_passage=True)

    import torch
    import torch.nn.functional as F
    from .models import add_lora, answer_logprob, load_model, load_tokenizer, pad, prepare_for_training, require_peft, training_example
    require_peft()
    from peft import PeftModel

    tok = load_tokenizer(cfg["models"]["learner"])
    # start from the fine-tuned model, with add-on 1 merged into the weights
    model = PeftModel.from_pretrained(load_model(cfg["models"]["learner"]), str(run.sft_adapter)).merge_and_unload()

    saved = write_drafts(cfg, run, model, tok, passages, args.force)
    scored, reasons = score_drafts(cfg, run, saved, fit_reward_checker(pairs))
    prefs = preference_pairs(scored, P["min_reward_gap"], P["use_my_text_as_winner"])
    kinds = Counter(p["kind"] for p in prefs)
    log(f"drafts: {dict(reasons)}; preference pairs: {dict(kinds)}")
    if not prefs:
        log("No preference pairs; nothing to learn.")
        return

    examples = []
    for p in prefs:
        better = training_example(tok, rewrite_messages(p["plain"]), p["better"], P["max_len"])
        worse = training_example(tok, rewrite_messages(p["plain"]), p["worse"], P["max_len"])
        if better and worse:
            examples.append((better, worse))

    model = add_lora(prepare_for_training(model), P)
    trainable = [w for w in model.parameters() if w.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=P["learning_rate"], weight_decay=0.0)
    total_steps = max(1, math.ceil(len(examples) * P["epochs"] / P["grad_accum"]))
    warmup = max(1, total_steps // 10)
    # learning rate: linear warm-up over the first 10% of steps, then cosine decay to 0
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else
                                                 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    history, running, seen, step = [], Counter(), 0, 0
    rng = random.Random(cfg["seed"])
    model.train()
    for epoch in range(P["epochs"]):
        for i in rng.sample(range(len(examples)), len(examples)):
            batch = {k: v.to(model.device) for k, v in pad(list(examples[i]), tok.pad_token_id).items()}
            logp, n_tokens = answer_logprob(model, batch)              # row 0 = better, row 1 = worse
            with torch.no_grad(), model.disable_adapter():
                ref_logp, _ = answer_logprob(model, batch)             # the step-2 model
            # margin: how much more the new model prefers the better text than the step-2 model does
            margin = (logp[0] - logp[1]) - (ref_logp[0] - ref_logp[1])
            # DPO loss, plus a small loss on the better text that keeps the writing fluent
            loss = -F.logsigmoid(P["beta"] * margin) + P["nll_weight"] * (-logp[0] / n_tokens[0].clamp(min=1))
            (loss / P["grad_accum"]).backward()
            seen += 1
            running.update(loss=loss.item(), correct=float(margin.item() > 0), margin=margin.item(), n=1)
            if seen % P["grad_accum"] == 0 or seen == len(examples) * P["epochs"]:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step(); schedule.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == total_steps:
                    n = running["n"]
                    history.append({"step": step, "loss": running["loss"] / n,
                                    "prefers_better": running["correct"] / n, "margin": running["margin"] / n})
                    log(f"step {step}/{total_steps}: loss {history[-1]['loss']:.3f}, "
                        f"prefers the better text {history[-1]['prefers_better']:.0%} of the time")
                    running = Counter()

    model.save_pretrained(str(run.dpo_adapter))
    tok.save_pretrained(str(run.dpo_adapter))
    run.file("dpo_log.json").write_text(json.dumps(
        {"drafts": dict(reasons), "pairs": dict(kinds), "settings": P, "history": history}, indent=1))
    log(f"saved the add-on to {run.dpo_adapter}")


if __name__ == "__main__":
    main()
