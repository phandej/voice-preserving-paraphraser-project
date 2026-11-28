"""Step 1: make training examples. A larger model rewrites each of my passages in plain English; each
(plain version -> my original) pair is kept only if the plain version passes three checks.

    python -m paraphraser.step1_make_pairs [--force]
    python -m paraphraser.step1_make_pairs --check_only    (only re-check the stored pairs; no model is loaded)

Resumable: passages that already have a plain version are skipped. The checks are re-run on every stored pair
each time (it takes seconds), so a changed rule or threshold takes effect without regenerating anything.

Hand review of the facts check: every pair the facts check rejects is listed in facts_to_review.csv in the run
folder. Read each one; if the "change" is a false alarm (the fact is really still there), copy the row into
facts_hand_labels.csv with label "false alarm". On the next run those pairs count as keeping their facts.
"""
import csv
from collections import Counter, defaultdict

from .config import parse_args
from .data import append_jsonl, load_passages, log, read_jsonl, set_seed, write_jsonl
from .facts import facts_match
from .prompts import clean_output, neutralize_messages
from .text import copy_ratio


def check_pair(original, plain, meaning, settings):
    """The three checks. A pair is usable only if the plain version
    1. keeps every number, citation and acronym (facts),
    2. says the same thing: meaning score >= min_meaning,
    3. is really reworded, not almost copied: word overlap <= max_copy_ratio."""
    facts = facts_match(original, plain)
    overlap = copy_ratio(plain, original)
    return {"meaning": round(meaning, 3), "copy_ratio": round(overlap, 3), "facts_ok": facts["ok"],
            "facts_missing": facts["missing"], "facts_extra": facts["extra"],
            "usable": facts["ok"] and meaning >= settings["min_meaning"] and overlap <= settings["max_copy_ratio"]}


def read_hand_labels(path):
    """{(id, variant): label} from facts_hand_labels.csv (columns: id, variant, label)."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return {(r["id"], int(r["variant"])): r["label"].strip().lower() for r in csv.DictReader(f)}


def apply_hand_labels(pairs, labels, settings):
    """A pair hand-labelled "false alarm" keeps its facts; the other two checks still apply."""
    for p in pairs:
        if labels.get((p["id"], p["variant"])) == "false alarm" and not p["facts_ok"]:
            p["facts_ok"], p["facts_hand_label"] = True, "false alarm"
            p["usable"] = p["meaning"] >= settings["min_meaning"] and p["copy_ratio"] <= settings["max_copy_ratio"]


def write_review_sheet(path, pairs, labels):
    """Flagged pairs that nobody has labelled yet, for hand review."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "variant", "missing", "added", "label"])
        for p in pairs:
            if not p["facts_ok"] and (p["id"], p["variant"]) not in labels:
                writer.writerow([p["id"], p["variant"], "; ".join(p["facts_missing"]), "; ".join(p["facts_extra"]), ""])


def check_all(run, pairs, settings):
    """Re-run the checks on every pair, apply hand labels, and refresh the review sheet."""
    labels = read_hand_labels(run.file("facts_hand_labels.csv"))
    for p in pairs:
        p.update(check_pair(p["original"], p["plain"], p["meaning"], settings))
        p.pop("facts_hand_label", None)
    apply_hand_labels(pairs, labels, settings)
    write_review_sheet(run.file("facts_to_review.csv"), pairs, labels)
    return pairs


def rejection_reason(pair, settings):
    if not pair["facts_ok"]:
        return "facts changed"
    if pair["meaning"] < settings["min_meaning"]:
        return "meaning changed"
    if pair["copy_ratio"] > settings["max_copy_ratio"]:
        return "almost a copy"
    return None


def summarize(pairs, settings):
    for split in ("train", "val", "test"):
        rows = [p for p in pairs if p["split"] == split]
        if rows:
            reasons = Counter(rejection_reason(p, settings) for p in rows if not p["usable"])
            log(f"{split}: {sum(p['usable'] for p in rows)} of {len(rows)} pairs usable; rejected: {dict(reasons) or 'none'}")


def main():
    def options(parser):
        parser.add_argument("--check_only", action="store_true",
                            help="re-check the stored pairs and stop; never write new plain versions")
    cfg, run, args = parse_args("Step 1: make training pairs", options)
    settings = cfg["pairs"]
    set_seed(cfg["seed"])
    if args.force and run.pairs.exists():
        run.pairs.unlink()

    pairs = check_all(run, read_jsonl(run.pairs), settings)  # the meaning score is stored, so this is fast
    if pairs:
        write_jsonl(run.pairs, pairs)
    if args.check_only:
        if not pairs:
            raise SystemExit(f"--check_only needs existing pairs, but {run.pairs} is missing or empty.")
        log(f"re-checked {len(pairs)} stored pairs (check-only: no plain versions written)")
        summarize(pairs, settings)
        return

    # what still needs a plain version: two per train/val passage (two temperatures, two wordings of the same
    # target), one per test passage (the input of the final test)
    done = {(p["id"], p["variant"]) for p in pairs}
    temperatures = settings["temperatures"]
    todo = defaultdict(list)  # temperature -> [(split, passage, variant)]
    for split, passages in load_passages(cfg).items():
        versions = 1 if split == "test" else settings["versions_per_passage"]
        for passage in passages:
            for variant in range(versions):
                if (passage["id"], variant) not in done:
                    todo[temperatures[min(variant, len(temperatures) - 1)]].append((split, passage, variant))
    if not todo:
        log("Every passage already has its plain versions.")
        summarize(pairs, settings)
        return

    from .meaning import MeaningScorer
    from .models import generate, load_model, load_tokenizer
    log(f"writing {sum(map(len, todo.values()))} plain versions with {cfg['models']['neutralizer']}")
    tok = load_tokenizer(cfg["models"]["neutralizer"])
    model = load_model(cfg["models"]["neutralizer"], four_bit=cfg["models"]["neutralizer_4bit"])
    meaning = MeaningScorer(cfg["models"]["meaning"])
    chunk_size = settings["batch_size"] * 4  # progress is saved after every chunk
    for temperature, jobs in todo.items():
        for start in range(0, len(jobs), chunk_size):
            chunk = jobs[start:start + chunk_size]
            plains = generate(model, tok, [neutralize_messages(p["text"]) for _, p, _ in chunk],
                              max_new_tokens=settings["max_new_tokens"], temperature=temperature,
                              batch_size=settings["batch_size"], label=f"plain versions (T={temperature})")
            plains = [clean_output(t) for t in plains]
            scores = meaning.score([(plain, p["text"]) for plain, (_, p, _) in zip(plains, chunk)])
            append_jsonl(run.pairs, [
                {"id": p["id"], "doc": p["doc"], "category": p["category"], "split": split, "variant": variant,
                 "temperature": temperature, "original": p["text"], "plain": plain,
                 **check_pair(p["text"], plain, score, settings)}
                for plain, score, (split, p, variant) in zip(plains, scores, chunk)])
    pairs = check_all(run, read_jsonl(run.pairs), settings)
    write_jsonl(run.pairs, pairs)
    summarize(pairs, settings)


if __name__ == "__main__":
    main()
