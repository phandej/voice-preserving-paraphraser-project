"""Step 5: the final test. Every system rewrites the plain version of each test passage (from documents never
used in training), and each rewrite is scored on style, meaning and facts.

    python -m paraphraser.step5_evaluate [--systems sft sft_dpo] [--force]

Writes scores.jsonl (one row per system and passage), report.md, and a blind human-test sheet.
A system's rewrites are saved in outputs/ and only regenerated when that system has been retrained.
"""
import csv
import random

from .config import parse_args
from .data import load_passages, log, read_jsonl, set_seed, write_jsonl
from .facts import facts_match
from .prompts import clean_output, few_shot_messages, rewrite_messages
from .stats import bootstrap_ci, fmt, paired_ci
from .style import StyleScorer, training_texts
from .systems import is_trained, last_trained, load
from .text import copy_ratio

ALL_SYSTEMS = ["zero_shot", "few_shot", "steering", "sft", "sft_dpo"]
NAMES = {"original": "My own writing", "plain": "Plain input", "zero_shot": "Untrained, just asked",
         "few_shot": "Untrained, with examples", "steering": "Steering", "sft": "After step 2 (fine-tuning)",
         "sft_dpo": "After step 3 (final model)"}


def weights_of(system):
    """zero_shot and few_shot are the untrained model with two different prompts."""
    return "base" if system in ("zero_shot", "few_shot") else system


def import_old_outputs(run):
    """Runs made with the first version of this code saved every rewrite in test_outputs.jsonl. Split that file
    into outputs/<system>.jsonl (keeping its date), so those rewrites are reused instead of regenerated."""
    import os
    old = run.file("test_outputs.jsonl")
    if not old.exists() or run.outputs.exists():
        return
    renamed = {"base_zero_shot": "zero_shot", "base_few_shot": "few_shot"}
    by_system = {}
    for r in read_jsonl(old):
        by_system.setdefault(renamed.get(r["system"], r["system"]), []).append({"id": r["id"], "text": r["text"]})
    for system, rows in by_system.items():
        path = run.outputs / f"{system}.jsonl"
        write_jsonl(path, rows)
        os.utime(path, (old.stat().st_mtime, old.stat().st_mtime))
    log(f"reusing the saved rewrites of {sorted(by_system)} from test_outputs.jsonl")


def rewrite_test_set(cfg, run, systems, test, examples, force):
    """{system: {passage id: rewrite}}; generates only what is missing or out of date."""
    import_old_outputs(run)
    outputs, todo = {}, []
    for system in systems:
        path = run.outputs / f"{system}.jsonl"
        fresh = path.exists() and path.stat().st_mtime > last_trained(run, weights_of(system)) and not force
        if fresh:
            outputs[system] = {r["id"]: r["text"] for r in read_jsonl(path)}
        else:
            todo.append(system)
    for weights in dict.fromkeys(weights_of(s) for s in todo):  # load each model once
        model, tok, context = load(cfg, run, weights)
        for system in [s for s in todo if weights_of(s) == weights]:
            prompts = [few_shot_messages(p["plain"], examples) if system == "few_shot" else rewrite_messages(p["plain"])
                       for p in test]
            with context():
                texts = generate_all(cfg, model, tok, prompts, system)
            outputs[system] = {p["id"]: clean_output(t) for p, t in zip(test, texts)}
            write_jsonl(run.outputs / f"{system}.jsonl", [{"id": i, "text": t} for i, t in outputs[system].items()])
        del model
        free_gpu()
    return outputs


def generate_all(cfg, model, tok, prompts, label):
    from .models import generate
    E = cfg["evaluate"]
    return generate(model, tok, prompts, max_new_tokens=E["max_new_tokens"], batch_size=E["batch_size"], label=label)


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def score_all(cfg, outputs, test, style_b):
    """One row per system and passage. Meaning is judged against my original; facts against the input
    the system was given (a system can't restore a fact its input had already lost)."""
    from .meaning import MeaningScorer
    meaning = MeaningScorer(cfg["models"]["meaning"])
    rows = []
    for system, texts in outputs.items():
        ids = [p["id"] for p in test if p["id"] in texts]
        by_id = {p["id"]: p for p in test}
        meanings = meaning.score([(texts[i], by_id[i]["original"]) for i in ids])
        styles = style_b.sounds_like_me([texts[i] for i in ids])
        for i, m, s in zip(ids, meanings, styles):
            p, text = by_id[i], texts[i]
            facts = facts_match(p["plain"], text)
            rows.append({"system": system, "id": i, "category": p["category"], "style": round(s, 4),
                         "meaning": round(m, 4), "facts_ok": float(facts["ok"]), "facts_missing": facts["missing"],
                         "facts_extra": facts["extra"], "copy": round(copy_ratio(p["plain"], text), 3),
                         "length": round(len(text.split()) / max(1, len(p["original"].split())), 3)})
    meaning.close()
    return rows


def write_report(cfg, run, rows, style_b_accuracy):
    B = cfg["evaluate"]["bootstrap_samples"]
    systems = [s for s in ["original", "plain"] + ALL_SYSTEMS if any(r["system"] == s for r in rows)]
    values = lambda s, key: [r[key] for r in sorted(rows, key=lambda r: r["id"]) if r["system"] == s]
    lines = ["# Results", "",
             f"Test: {len(values('original', 'style'))} passages from documents not used in training. "
             "Means with 95% bootstrap intervals.",
             f"Style checker B tells my writing from plain text correctly {style_b_accuracy:.0%} of the time on "
             "unseen passages (50% would be guessing).", "",
             "| System | Sounds like me | Same meaning | Kept all facts | Copied input |", "|---|---|---|---|---|"]
    for s in systems:
        facts = values(s, "facts_ok")
        lines.append(f"| {NAMES[s]} | {fmt(bootstrap_ci(values(s, 'style'), B))} | "
                     f"{fmt(bootstrap_ci(values(s, 'meaning'), B))} | {int(sum(facts))} of {len(facts)} | "
                     f"{fmt(bootstrap_ci(values(s, 'copy'), B))} |")
    final = "sft_dpo" if "sft_dpo" in systems else "sft" if "sft" in systems else None
    if final:
        lines += ["", f"## {NAMES[final]} compared with each other system, on the same passages", "",
                  "If an interval excludes 0, the difference is real.", "",
                  "| Compared with | Δ sounds like me | Δ meaning | Δ kept all facts |", "|---|---|---|---|"]
        for other in [s for s in systems if s != final]:
            cells = [fmt(paired_ci(values(final, k), values(other, k), B)) for k in ("style", "meaning", "facts_ok")]
            lines.append(f"| {NAMES[other]} | " + " | ".join(cells) + " |")
    lines += ["", "Notes: `Copied input` is word overlap with the input; a system can keep facts and meaning just by "
              "copying, so read it with the other columns. The reference rows compare my original with the plain input."]
    run.file("report.md").write_text("\n".join(lines), encoding="utf-8")


def write_human_test(cfg, run, outputs, test, system):
    """Blind test: for each item, which of A and B did I write? The answer key is a separate file."""
    rng = random.Random(cfg["seed"])
    items = rng.sample(test, min(cfg["evaluate"]["human_test_items"], len(test)))
    sheet, key = [], []
    for n, p in enumerate(items, 1):
        texts = [("original", p["original"]), (system, outputs[system][p["id"]])]
        rng.shuffle(texts)
        sheet.append({"item": n, "text_A": texts[0][1], "text_B": texts[1][1], "which_did_I_write (A/B)": ""})
        key.append({"item": n, "answer": "A" if texts[0][0] == "original" else "B", "id": p["id"]})
    for name, rows in (("human_test_sheet.csv", sheet), ("human_test_key.csv", key)):
        with open(run.file(name), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    def options(parser):
        parser.add_argument("--systems", nargs="+", choices=ALL_SYSTEMS, help="default: every system trained so far")
    cfg, run, args = parse_args("Step 5: final test", options)
    set_seed(cfg["seed"])
    pairs = read_jsonl(run.pairs)
    test = sorted([p for p in pairs if p["split"] == "test" and p["variant"] == 0], key=lambda p: p["id"])
    if not test:
        raise SystemExit("No test pairs yet: run step 1 first.")
    systems = args.systems or [s for s in ALL_SYSTEMS if is_trained(run, weights_of(s))]
    examples = random.Random(cfg["seed"]).sample([p["text"] for p in load_passages(cfg)["train"]],
                                                 cfg["evaluate"]["few_shot_examples"])

    outputs = rewrite_test_set(cfg, run, systems, test, examples, args.force)
    outputs["original"] = {p["id"]: p["original"] for p in test}
    outputs["plain"] = {p["id"]: p["plain"] for p in test}

    # style checker B, trained on train + validation passages only
    mine, mine_ids, plain, plain_ids = training_texts(pairs, ("train", "val"))
    style_b = StyleScorer("words").fit(mine, plain)
    accuracy = StyleScorer("words").accuracy(mine, plain, mine_ids, plain_ids)

    rows = score_all(cfg, outputs, test, style_b)
    write_jsonl(run.file("scores.jsonl"), rows)
    write_report(cfg, run, rows, accuracy)
    final = next((s for s in ("sft_dpo", "sft") if s in outputs), None)
    if final:
        write_human_test(cfg, run, outputs, test, final)
    log(f"wrote {run.file('report.md')}")


if __name__ == "__main__":
    main()
