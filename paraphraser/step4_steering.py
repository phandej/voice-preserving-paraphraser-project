"""Step 4: steering, a baseline with no training. It finds the average difference between how the untrained
model represents my passages and their plain versions (at a middle layer), and adds that "style direction"
while the model writes. The strength is picked on the validation passages with the same reward as step 3.

    python -m paraphraser.step4_steering [--force]
"""
import json

from .config import parse_args
from .data import log, read_jsonl, set_seed, usable_pairs
from .prompts import clean_output, rewrite_messages
from .step3_preference import reward
from .style import fit_reward_checker


def average_state(model, tok, texts, layer, batch_size=4):
    """Average hidden state at one layer for each text, and the average size of those states."""
    import torch
    states, sizes = [], []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tok(texts[start:start + batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=512).to(model.device)
            hidden = model(**batch, output_hidden_states=True).hidden_states[layer + 1].float()  # [0] = embeddings
            mask = batch["attention_mask"].unsqueeze(-1).float()
            states.append((hidden * mask).sum(1) / mask.sum(1))
            sizes.append((hidden.norm(dim=-1) * mask.squeeze(-1)).sum(1) / mask.squeeze(-1).sum(1))
    return torch.cat(states), torch.cat(sizes)


def main():
    cfg, run, args = parse_args("Step 4: steering baseline")
    St = cfg["steering"]
    if not St["enabled"]:
        log("steering.enabled is false; skipping.")
        return
    if run.style_vector.exists() and not args.force:
        log(f"{run.style_vector} already exists; add --force to compute it again.")
        return
    set_seed(cfg["seed"])
    pairs = read_jsonl(run.pairs)
    train = usable_pairs(pairs, "train", one_per_passage=True)
    val = usable_pairs(pairs, "val", one_per_passage=True)

    import torch
    from .meaning import MeaningScorer
    from .models import decoder_layers, generate, load_model, load_tokenizer, steer

    tok = load_tokenizer(cfg["models"]["learner"])
    model = load_model(cfg["models"]["learner"]).eval()
    layer = int(St["layer_fraction"] * len(decoder_layers(model)))
    mine, size_mine = average_state(model, tok, [p["original"] for p in train], layer)
    plain, size_plain = average_state(model, tok, [p["plain"] for p in train], layer)
    direction = (mine - plain).mean(0)
    direction = direction / direction.norm()
    scale = float(torch.cat([size_mine, size_plain]).mean())  # strength is a share of the typical state size

    checker, meaning, results = fit_reward_checker(pairs), MeaningScorer(cfg["models"]["meaning"]), []
    for strength in St["strengths"]:
        with steer(model, layer, (strength * scale * direction).to(model.device)):
            outputs = generate(model, tok, [rewrite_messages(p["plain"]) for p in val],
                               max_new_tokens=cfg["evaluate"]["max_new_tokens"], batch_size=cfg["evaluate"]["batch_size"],
                               label=f"strength {strength}")
        outputs = [clean_output(o) for o in outputs]
        meanings = meaning.score([(o, p["original"]) for o, p in zip(outputs, val)])
        styles = checker.sounds_like_me(outputs)
        rewards = [reward(o, p["original"], m, s, cfg["pairs"]["min_meaning"])[0]
                   for o, p, m, s in zip(outputs, val, meanings, styles)]
        results.append({"strength": strength, "mean_reward": sum(rewards) / len(rewards)})
        log(results[-1])
    best = max(results, key=lambda r: r["mean_reward"])["strength"]

    torch.save({"direction": direction.cpu(), "scale": scale, "strength": best, "layer": layer}, run.style_vector)
    run.file("steering_log.json").write_text(json.dumps({"layer": layer, "chosen": best, "results": results}, indent=1))
    log(f"saved the style direction (layer {layer}, strength {best}) to {run.style_vector}")


if __name__ == "__main__":
    main()
