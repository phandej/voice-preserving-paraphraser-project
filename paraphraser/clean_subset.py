"""Results on the clean test passages only: those whose plain input passes the same checks as a training pair.

The test pairs are not filtered in step 1, so some plain inputs already dropped or changed a fact of my original
(or barely reworded it). Every system is scored against the input it was given, so those passages test the
systems on a flawed input. This re-scores the saved step-5 results on the passages whose input is clean, next to
the full test set. It reads scores.jsonl only: no model, no GPU, seconds.

    python -m paraphraser.clean_subset

Writes report_clean.md. A passage is clean when its plain input, compared with my original,
  1. keeps every number, citation and acronym (facts),
  2. has meaning >= pairs.min_meaning, and
  3. is really reworded: word overlap <= pairs.max_copy_ratio.
"""
from .config import parse_args
from .data import log, read_jsonl
from .stats import bootstrap_ci, fmt, paired_ci
from .step5_evaluate import ALL_SYSTEMS, NAMES


def input_problems(original_row, plain_row, settings):
    """Why a test passage's plain input fails the training-pair checks ([] when it is clean).

    original_row: the "original" scores row (my text scored against the plain input: facts and copy).
    plain_row: the "plain" scores row (the plain input's meaning, scored against my original)."""
    problems = []
    if not original_row["facts_ok"]:
        changed = original_row["facts_missing"] + original_row["facts_extra"]
        problems.append("facts differ: " + ", ".join(changed))
    if plain_row["meaning"] < settings["min_meaning"]:
        problems.append(f"meaning {plain_row['meaning']:.2f}")
    if original_row["copy"] > settings["max_copy_ratio"]:
        problems.append(f"almost a copy ({original_row['copy']:.2f})")
    return problems


def split_passages(rows, settings):
    """(clean ids, {excluded id: problems}) from the step-5 scores."""
    by = {}
    for r in rows:
        by.setdefault(r["system"], {})[r["id"]] = r
    clean, excluded = [], {}
    for i in sorted(by["original"]):
        problems = input_problems(by["original"][i], by["plain"][i], settings)
        if problems:
            excluded[i] = problems
        else:
            clean.append(i)
    return clean, excluded


def tables(rows, ids, samples):
    """The results table and the paired comparison, as markdown lines, on the passages in ids."""
    by = {}
    for r in rows:
        if r["id"] in ids:
            by.setdefault(r["system"], {})[r["id"]] = r
    systems = [s for s in ["original", "plain"] + ALL_SYSTEMS if s in by]
    values = lambda s, key: [by[s][i][key] for i in sorted(ids)]
    lines = ["| System | Sounds like me | Same meaning | Kept all facts | Copied input |", "|---|---|---|---|---|"]
    for s in systems:
        facts = values(s, "facts_ok")
        lines.append(f"| {NAMES[s]} | {fmt(bootstrap_ci(values(s, 'style'), samples))} | "
                     f"{fmt(bootstrap_ci(values(s, 'meaning'), samples))} | {int(sum(facts))} of {len(facts)} | "
                     f"{fmt(bootstrap_ci(values(s, 'copy'), samples))} |")
    final = "sft_dpo" if "sft_dpo" in systems else "sft" if "sft" in systems else None
    if final:
        lines += ["", f"{NAMES[final]} compared with each other system (an interval that excludes 0 is a real "
                  "difference):", "", "| Compared with | Δ sounds like me | Δ meaning | Δ kept all facts |",
                  "|---|---|---|---|"]
        for other in [s for s in systems if s != final]:
            cells = [fmt(paired_ci(values(final, k), values(other, k), samples))
                     for k in ("style", "meaning", "facts_ok")]
            lines.append(f"| {NAMES[other]} | " + " | ".join(cells) + " |")
    return lines


def main():
    cfg, run, _ = parse_args("Results on the clean test passages")
    path = run.file("scores.jsonl")
    if not path.exists():
        raise SystemExit(f"{path} is missing: run step 5 first.")
    rows = read_jsonl(path)
    clean, excluded = split_passages(rows, cfg["pairs"])
    every = clean + list(excluded)
    samples = cfg["evaluate"]["bootstrap_samples"]
    lines = ["# Results on the clean test passages", "",
             f"{len(clean)} of {len(every)} test passages have a plain input that passes the training-pair checks "
             f"(facts identical, meaning ≥ {cfg['pairs']['min_meaning']}, word overlap ≤ "
             f"{cfg['pairs']['max_copy_ratio']}). Means with 95% bootstrap intervals.", "",
             "## Excluded passages", "", "| Passage | Problem with the plain input |", "|---|---|"]
    lines += [f"| {i} | {'; '.join(problems)} |" for i, problems in excluded.items()] or ["| – | none |"]
    lines += ["", f"## Clean passages ({len(clean)})", ""] + tables(rows, set(clean), samples)
    lines += ["", f"## All passages ({len(every)}), for comparison", ""] + tables(rows, set(every), samples)
    lines += ["", "Excluded passages were not reviewed by hand: some facts-check differences may be false alarms, "
              "as in step 1. Facts and copy are scored against the plain input; meaning against my original."]
    run.file("report_clean.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"{len(clean)} clean and {len(excluded)} excluded test passages; wrote {run.file('report_clean.md')}")


if __name__ == "__main__":
    main()
