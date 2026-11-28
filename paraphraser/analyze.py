"""Result analysis: charts and plain-language findings from the files the steps saved. CPU only, no models,
so it runs on a fresh Colab runtime after training has finished.

    python -m paraphraser.analyze [--compare 1_epoch=runs/epoch1]

Writes <run>/analysis/analysis.html (everything, charts included) and each chart as a PNG.
"""
import base64
import csv
import difflib
import html
import io
import json
import math
import re

import numpy as np

from .config import parse_args
from .data import read_jsonl
from .facts import facts_match
from .stats import bootstrap_ci, fmt, paired_ci
from .step5_evaluate import ALL_SYSTEMS, NAMES
from .style import writing_habits
from .text import split_sentences

COLORS = {"sft_dpo": "#2a78d6", "original": "#eb6834", "sft": "#1baf7a", "plain": "#8f8d86",
          "zero_shot": "#b4b2aa", "few_shot": "#b4b2aa", "steering": "#b4b2aa"}
CSS = """body{background:#fcfcfb;color:#0b0b0b;font:15px/1.55 system-ui,sans-serif;max-width:1080px;margin:0 auto;
padding:24px 16px}h2{margin-top:36px;border-top:1px solid #e4e2dc;padding-top:14px}table{border-collapse:collapse;
display:block;overflow-x:auto;font-size:14px}th,td{padding:5px 10px;border-bottom:1px solid #e4e2dc;text-align:left;
vertical-align:top}th{background:#f3f2ee}img{max-width:100%}.cap{color:#52514e;font-size:13px}.cols{display:grid;
grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}.col{background:#f3f2ee;padding:10px;border-radius:8px;
font-size:14px}.chg{background:#dbe8f8}mark{background:#fde2d4}"""


# ---------------------------------------------------------------- helpers (tested in tests/)

def number_value(fact):
    """"15%" -> 0.15, "0.15" -> 0.15; None for citations and acronyms."""
    text = fact.replace(",", "")
    try:
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        return None


def kind_of_change(missing, extra):
    """Sort a facts failure. "same digits, new form" (15 -> 0.15) still needs reading: in the first run,
    "15% of variance" became "r = 0.15", a different statistic."""
    if missing and extra and len(missing) == len(extra):
        a = sorted(v for v in map(number_value, missing) if v is not None)
        b = sorted(v for v in map(number_value, extra) if v is not None)
        if len(a) == len(missing) and len(b) == len(extra) and all(math.isclose(x * 100, y) or math.isclose(x, y * 100)
                                                                   for x, y in zip(a, b)):
            return "same digits, new form: check the meaning"
    if missing and extra:
        return "changed"
    return "dropped" if missing else "added"


def plural_slips(plain, original, output):
    """Plural words that both the input and my original use, but the output has only in the singular."""
    words = lambda t: set(re.findall(r"[a-z]+", t.lower()))
    a, b, out = words(plain), words(original), words(output)
    slips = []
    for w in sorted(a & b):
        if len(w) < 5 or not w.endswith("s") or w.endswith(("ss", "us", "is", "ics", "ous")):
            continue
        singular = w[:-3] + "y" if w.endswith("ies") else w[:-1]
        if singular in out and w not in out:
            slips.append((w, singular))
    return slips


def binomial_p(k, n):
    """Chance of a result at least this far from 50% if the reader was guessing (two-sided)."""
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[k] * (1 + 1e-9)))


# ---------------------------------------------------------------- page building

class Page:
    def __init__(self, folder):
        self.folder, self.parts = folder, []
        folder.mkdir(parents=True, exist_ok=True)

    def add(self, raw):
        self.parts.append(raw)

    def heading(self, text):
        self.add(f"<h2>{html.escape(text)}</h2>")

    def table(self, header, rows):
        self.add("<table><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"
                 + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")

    def chart(self, fig, name, caption):
        import matplotlib.pyplot as plt
        fig.savefig(self.folder / f"{name}.png", dpi=150, bbox_inches="tight")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        self.add(f"<img alt='{html.escape(caption)}' src='data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}'>"
                 f"<p class=cap>{html.escape(caption)}</p>")

    def save(self):
        path = self.folder / "analysis.html"
        path.write_text(f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                        f"<title>Result analysis</title><style>{CSS}</style>{''.join(self.parts)}", encoding="utf-8")
        return path


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e2dc", "axes.axisbelow": True, "font.size": 10})
    return plt


def mark(text, terms):
    out = html.escape(text)
    for t in sorted(set(terms), key=len, reverse=True):
        out = re.sub(r"(?<![\w.])(" + re.escape(html.escape(t)) + r")(?!\w)", r"<mark>\1</mark>", out)
    return out


def changed_words(plain, output):
    """The output with the words that differ from the plain input highlighted."""
    a, b = plain.split(), output.split()
    norm = lambda ws: [w.lower().strip(".,;:()") for w in ws]
    parts = []
    for op, _, _, j1, j2 in difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).get_opcodes():
        chunk = html.escape(" ".join(b[j1:j2]))
        if chunk:
            parts.append(chunk if op == "equal" else f"<span class=chg>{chunk}</span>")
    return " ".join(parts)


# ---------------------------------------------------------------- main

def main():
    def options(parser):
        parser.add_argument("--compare", action="append", default=[], metavar="LABEL=FOLDER",
                            help="add another evaluated run, e.g. --compare 1_epoch=runs/epoch1")
    cfg, run, args = parse_args("Result analysis", options)
    B = cfg["evaluate"]["bootstrap_samples"]
    rows = read_jsonl(run.file("scores.jsonl"))
    if not rows:
        raise SystemExit("No scores.jsonl yet: run step 5 first.")
    S = {}
    for r in rows:
        S.setdefault(r["system"], {})[r["id"]] = r
    systems = [s for s in ["original", "plain"] + ALL_SYSTEMS if s in S]
    final = next((s for s in ("sft_dpo", "sft") if s in S), None)
    ids = sorted(S["original"])
    col = lambda s, key: [S[s][i][key] for i in ids if i in S[s]]
    test = {p["id"]: p for p in read_jsonl(run.pairs) if p["split"] == "test" and p["variant"] == 0}
    outputs = {s: {r["id"]: r["text"] for r in read_jsonl(run.outputs / f"{s}.jsonl")} for s in ALL_SYSTEMS}
    outputs["original"] = {i: test[i]["original"] for i in ids}
    outputs["plain"] = {i: test[i]["plain"] for i in ids}
    plt = plt_setup()
    page = Page(run.analysis)
    page.add(f"<h1>Result analysis</h1><p class=cap>Run {html.escape(str(run.dir))} · {len(ids)} test passages</p>")

    # 1. verdict
    page.heading("1. Verdict")
    if final:
        checks = []
        for other in ("few_shot", "steering"):
            if other in S:
                m, lo, hi = paired_ci(col(final, "style"), col(other, "style"), B)
                checks.append((lo > 0, f"Sounds more like me than {NAMES[other].lower()}: {m:+.2f} [{lo:.2f}, {hi:.2f}]"))
        m, lo, hi = paired_ci(col(final, "style"), col("original", "style"), B)
        level = "above" if lo > 0 else "below" if hi < 0 else "at"
        checks.append((level != "below", f"Style is {level} the level of my own writing: {m:+.2f} [{lo:.2f}, {hi:.2f}]"))
        kept = int(sum(col(final, "facts_ok")))
        checks.append((kept == len(ids), f"Keeps every fact in {kept} of {len(ids)} passages"))
        page.add("<ul>" + "".join(f"<li>{'✅' if ok else '⚠️'} {html.escape(t)}</li>" for ok, t in checks) + "</ul>")
        for ok, t in checks:
            print(("OK   " if ok else "WARN ") + t)

    # 2. all systems
    page.heading("2. All systems")
    page.table(["System", "Sounds like me", "Same meaning", "Kept all facts", "Copied input"],
               [[NAMES[s], fmt(bootstrap_ci(col(s, "style"), B)), fmt(bootstrap_ci(col(s, "meaning"), B)),
                 f"{int(sum(col(s, 'facts_ok')))} of {len(col(s, 'facts_ok'))}", fmt(bootstrap_ci(col(s, "copy"), B))]
                for s in systems])
    for item in args.compare:
        label, _, folder = item.partition("=")
        other = read_jsonl(f"{folder}/scores.jsonl")
        for s in ("sft", "sft_dpo"):
            v = [r for r in other if r["system"] == s]
            if v:
                page.add(f"<p>{html.escape(label)} · {NAMES[s]}: sounds like me {np.mean([r['style'] for r in v]):.2f}, "
                         f"meaning {np.mean([r['meaning'] for r in v]):.2f}, kept all facts "
                         f"{int(sum(r['facts_ok'] for r in v))} of {len(v)}</p>")

    generated = [s for s in systems if s in ALL_SYSTEMS]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(generated) + 1.2))
    for y, s in enumerate(generated):
        m, lo, hi = bootstrap_ci(col(s, "style"), B)
        ax.barh(y, m, color=COLORS[s], height=0.55)
        ax.plot([lo, hi], [y, y], color="#0b0b0b", lw=1.2)
        ax.text(hi + 0.01, y, f"{m:.2f}", va="center")
    for ref, style in (("original", "--"), ("plain", ":")):
        ax.axvline(np.mean(col(ref, "style")), color=COLORS[ref], ls=style, lw=1.6, label=NAMES[ref])
    ax.set_yticks(range(len(generated)), [NAMES[s] for s in generated])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Sounds like me (style checker B, 0-1)")
    ax.legend(loc="lower right", frameon=False)
    page.chart(fig, "style_by_system", "Bars are means, black lines 95% intervals.")

    # 3. fact failures
    page.heading("3. Fact failures, one by one")
    for s in [x for x in ("sft", "sft_dpo") if x in S]:
        failed = [i for i in ids if not S[s][i]["facts_ok"]]
        page.add(f"<h3>{NAMES[s]}: {len(failed)} of {len(ids)} passages</h3>")
        table = []
        for i in failed:
            f = facts_match(test[i]["plain"], outputs[s][i])
            terms = [t.split()[0] if " " in t else t for t in f["missing"] + f["extra"]]
            near = lambda text: [x for x in split_sentences(text) if any(re.search(r"(?<![\w.])" + re.escape(t) + r"(?!\w)", x) for t in terms)][:2]
            where = ["<b>input:</b> " + mark(x, terms) for x in near(test[i]["plain"])] + \
                    ["<b>output:</b> " + mark(x, terms) for x in near(outputs[s][i])]
            table.append([i, ", ".join(f["missing"]) or "–", ", ".join(f["extra"]) or "–",
                          kind_of_change(f["missing"], f["extra"]), "<br>".join(where) or "–"])
        page.table(["Passage", "Lost", "Added", "Kind", "Where"], table)

    # 4. writing habits and plural slips
    page.heading("4. Sentence building and plural slips")
    shown = [s for s in ("original", "plain", "sft", "sft_dpo") if s in S and outputs.get(s)]
    habit = lambda s, key: np.mean([writing_habits(t)[key] for t in outputs[s].values()])
    slips = lambda s: sum(len(plural_slips(test[i]["plain"], test[i]["original"], t)) for i, t in outputs[s].items())
    page.table(["", *[NAMES[s] for s in shown]],
               [["Words per sentence", *[f"{habit(s, 'words_per_sentence'):.1f}" for s in shown]],
                ["Sentences per passage", *[f"{np.mean([len(split_sentences(t)) for t in outputs[s].values()]):.1f}" for s in shown]],
                ["Dashes per sentence", *[f"{habit(s, 'dashes_per_sentence'):.2f}" for s in shown]],
                ["Possible plural → singular slips", *[str(slips(s)) for s in shown]]])
    page.add("<p class=cap>Plural slips: plural words that the input and my original share but the output "
             "writes only in the singular. A rough count: read the examples before trusting it.</p>")

    # 5. training curves
    page.heading("5. Training")
    sft_log = run.file("sft_log.json")
    if sft_log.exists():
        log = json.loads(sft_log.read_text())
        history = log.get("history") or log.get("log_history", [])
        train = [(h["epoch"], h["loss"]) for h in history if "loss" in h and "epoch" in h]
        val = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        if train:
            ax.plot(*zip(*train), color=COLORS["sft"], label="training loss")
        if val:
            ax.plot(*zip(*val), color=COLORS["original"], marker="o", label="validation loss")
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False)
        page.chart(fig, "finetune_curves", "If validation loss rises while training loss falls, the model is memorising.")
    dpo_log = run.file("dpo_log.json")
    if dpo_log.exists():
        history = json.loads(dpo_log.read_text()).get("history", [])
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for ax, key, title in zip(axes, ("loss", "prefers_better"), ("Loss", "Prefers the better text")):
            ax.plot([h["step"] for h in history], [h.get(key, h.get("pref_acc")) for h in history], color=COLORS["sft_dpo"], marker="o")
            ax.set_title(title)
            ax.set_xlabel("Step")
        page.chart(fig, "preference_curves", "Measured on the training pairs: it shows learning, not test performance.")

    # 6. examples
    if final:
        page.heading("6. Examples")
        page.add("<p class=cap>Blue: words the model changed in the plain input.</p>")
        best = max(ids, key=lambda i: S[final][i]["style"])
        worst = min(ids, key=lambda i: S[final][i]["style"])
        for i in dict.fromkeys([best, worst]):
            page.add(f"<h3>{i} · sounds like me {S[final][i]['style']:.2f}</h3><div class=cols>"
                     f"<div class=col><b>Plain input</b><br>{html.escape(test[i]['plain'])}</div>"
                     f"<div class=col><b>{NAMES[final]}</b><br>{changed_words(test[i]['plain'], outputs[final][i])}</div>"
                     f"<div class=col><b>My original</b><br>{html.escape(test[i]['original'])}</div></div>")

    # 7. human test
    sheet, key = run.file("human_test_sheet.csv"), run.file("human_test_key.csv")
    if sheet.exists() and key.exists():
        page.heading("7. Blind human test")
        read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
        answers = {r["item"]: r.get("which_did_I_write (A/B)", "").strip().upper()[:1] for r in read(sheet)}
        truth = {r["item"]: r["answer"] for r in read(key)}
        filled = [i for i, a in answers.items() if a in ("A", "B")]
        if filled:
            k = sum(answers[i] == truth[i] for i in filled)
            page.add(f"<p>The reader found my real text in {k} of {len(filled)} pairs ({k / len(filled):.0%}); guessing "
                     f"gives 50% (p = {binomial_p(k, len(filled)):.2f}). Near 50% means the model can't be told apart from me.</p>")
        else:
            page.add("<p>Not filled in yet: give human_test_sheet.csv to someone who knows my writing, then run this again.</p>")

    print(f"wrote {page.save()}")


if __name__ == "__main__":
    main()
