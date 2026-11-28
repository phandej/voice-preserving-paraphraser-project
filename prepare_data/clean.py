"""Data preparation, part 2: clean the extracted text into de-identified English passages.

    python prepare_data/clean.py

Reads raw_text/*.txt (from extract.py) and prepare_data/sources.json, writes data/{train,val,test}.jsonl and
data/cleaning_report.md. Standard library only.

prepare_data/sources.json is private (git ignores it): it lists your files and the names and ID patterns to
remove. Copy prepare_data/sources.example.json to start.
"""
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW, OUT, SOURCES = ROOT / "raw_text", ROOT / "data", HERE / "sources.json"
MIN_WORDS, TARGET_WORDS, MAX_WORDS = 40, 200, 260
SEED, VAL_SHARE = 13, 0.10

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'",
          "“": '"', "”": '"', "„": '"', " ": " ", "…": "..."}
ABBREV = {"e.g.", "i.e.", "et al.", "al.", "fig.", "figs.", "eq.", "vs.", "dr.", "mr.", "mrs.", "ms.",
          "prof.", "no.", "approx.", "ca.", "cf.", "etc.", "m.d.", "ph.d.", "u.s.", "st.", "jr.", "inc."}
LEAD_HEADING = re.compile(r"^(?i:Abstract|Introduction|Background|Conclusions?|Discussion|Results?|Methods?|Objectives?|Aims?)\s*[:.]?\s+(?=[A-Z\[])")
SECTION_SPLIT = re.compile(r"\s(?=\d+(?:\.\d+)+\.?\s+[A-Z])")  # "... end. 2.1.1 Significance of Deep Learning Deep learning ..."
SECTION_NUM = re.compile(r"^\d+(?:\.\d+)+\.?\s+")
STARTERS = {"The", "This", "These", "Those", "In", "We", "A", "An", "To", "Our", "It", "For", "Each", "After",
            "As", "Since", "Because", "Although", "However", "Many", "Most", "Several", "One", "There", "Using", "When"}
REPEATED_HEADING = re.compile(r"^(([A-Z][\w\-()]*)(?:\s+[\w\-()]+){0,5})\s+(?=\2\s)")  # "Standardized exam Standardized examinations..."
NUMBERING = re.compile(r"^\d+(\.\d+)*\.?\s+(?=[A-Z])")
FORM_RESIDUE = re.compile(r"^[^.!?]{0,80}?\)\s*\*?\s*(?=(\d+(\.\d+)*\.?\s+)?[A-Z])")  # leftover "(English label)" from Thai forms
THAI_RUN = re.compile(r"[฀-๿][฀-๿\s]*")
REF_ENTRY = re.compile(r"^(\[\d+\]|[A-Z][A-Za-z'\-]+,\s+(?:[A-Z]\.\s?)+).{0,200}\(\d{4}[a-z]?\)")
CAPTION = re.compile(r"^(Fig(ure)?s?\.?|Table|Supplementary)\s*[S]?\d", re.I)
TOC = re.compile(r"\.{4,}|^(TABLE OF CONTENTS|LIST OF (TABLES|FIGURES|ABBREVIATIONS))\b")
PAGE_NUM = re.compile(r"^(page\s*)?(\d+|[ivx]{1,5})(\s*(of|/)\s*\d+)?$", re.I)
SEQUENCE = re.compile(r"\b[ACGTU]{12,}\b")
URL_EMAIL = re.compile(r"(https?://\S+|www\.\S+|forms\.gle/\S+|\S+@\S+\.\w+)")
CITATION = re.compile(r"\([A-Z][^()]{0,80}\d{4}[a-z]?\)|\[\d+(?:[,–-]\s*\d+)*\]")


def norm_chars(s):
    for a, b in {**LIGATURES, **QUOTES}.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFC", s)
    return " ".join(s.split())


def has_thai(s):
    return any("฀" <= c <= "๿" for c in s)


def alpha_ratio(s):
    chars = [c for c in s if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def load_dict():
    p = Path("/usr/share/dict/words")
    return {w.strip().lower() for w in p.read_text().split()} if p.exists() else set()


SHORT = {"i", "a", "to", "it", "the", "this", "these", "with", "of", "in", "is", "and", "on",
         "at", "for", "as", "be", "my", "me", "we", "an", "or", "by", "file", "that"}
MODERN = {"online", "offline", "website", "email", "healthcare", "inbox", "cannot", "into", "onto",
          "within", "without", "itself", "anyone", "another", "toward", "towards"}


def fix_glued(text, vocab):
    """Split words glued by PDF extraction, e.g. 'Iam' -> 'I am', only when one half is a short function word."""
    text = re.sub(r"([a-z]),(?=[A-Za-z])", r"\1, ", text)

    def known(w):
        w = w.lower()
        return (w in vocab or w in MODERN or (w.endswith("s") and w[:-1] in vocab)
                or (w.endswith("ed") and w[:-2] in vocab) or (w.endswith("ing") and w[:-3] in vocab))

    def split(m):
        w = m.group(0)
        if known(w):
            return w
        for i in range(1, len(w)):
            a, b = w[:i], w[i:]
            short_part = a.lower() in SHORT or b.lower() in SHORT
            if short_part and (known(a) or a == "I") and known(b):
                return a + " " + b
        return w

    return re.sub(r"[A-Za-z]{3,}", split, text)


MATH_CHARS = re.compile(r"[\U0001D400-\U0001D7FF∑∏∫≤≥]")


def junk_sentence(s):
    """Table rows, equations and captions that got merged into running text."""
    toks = s.split()
    if not toks:
        return True
    if MATH_CHARS.search(s):
        return True
    if re.match(r"^(Table|Figure|Fig\.)\b", s):
        return True
    numeric = sum(bool(re.fullmatch(r"[\d.,±%()=\-–]+", t)) for t in toks)
    return numeric / len(toks) > 0.25 or len(re.findall(r"\b\d{1,3}(?:,\d{3})+\b", s)) >= 3


def split_numbered_sections(line):
    """Split a PDF line where numbered headings were merged into running text, and drop the heading words."""
    pieces = SECTION_SPLIT.split(line)
    out = []
    for p in pieces:
        if not SECTION_NUM.match(p):
            out.append(p)
            continue
        words = SECTION_NUM.sub("", p).split()
        cut = 0
        for i, w in enumerate(words[1:11], 1):  # heading ends where a sentence starter appears
            if w in STARTERS:
                cut = i
                break
        if not cut:
            for i, w in enumerate(words[1:11], 1):  # or where a heading word repeats: "...Deep Learning Deep learning"
                if w[:1].isupper() and w in words[:i]:
                    cut = i
                    break
        out.append(" ".join(words[cut:]))
    return [p for p in out if p.strip()]


def english_segments(line):
    """Thai forms often hold English paragraphs inside the same line; keep only substantial English prose pieces."""
    keep = []
    for seg in THAI_RUN.split(line):
        seg = seg.strip(" |()*-–:;,.✔☑")
        seg = FORM_RESIDUE.sub("", seg) if ")" in seg[:80] else seg
        seg = NUMBERING.sub("", seg).strip()
        if len(re.findall(r"[A-Za-z]{2,}", seg)) >= 12 and alpha_ratio(seg) >= 0.6 and re.search(r"[.!?]", seg):
            keep.append(seg)
    return keep


def drop_reason(line, cfg, repeated):
    if not line:
        return "empty"
    if has_thai(line):
        return "thai_or_form"
    for pat in cfg.get("drop_lines", []):
        if re.search(pat, line):
            return "prompt_or_form"
    if line.startswith("[TABLE]"):
        return "table"
    if PAGE_NUM.match(line):
        return "page_number"
    if line in repeated:
        return "header_footer"
    if TOC.search(line):
        return "table_of_contents"
    if REF_ENTRY.match(line):
        return "reference_entry"
    if CAPTION.match(line):
        return "caption"
    if SEQUENCE.search(line):
        return "sequence_or_table"
    if URL_EMAIL.fullmatch(line):
        return "url_or_email"
    if alpha_ratio(line) < 0.55:
        return "non_prose"
    return None


def is_heading(line, nxt, is_docx=False):
    if is_docx:  # DOCX paragraphs: short and unpunctuated means title or heading
        return len(line.split()) <= 25 and not re.search(r"[.!?:;\"')\]]$", line)
    return (len(line) < 80 and not re.search(r"[.!?:;,\"')\]]$", line)
            and len(line.split()) <= 12 and (not nxt or nxt[:1].isupper() or nxt[:1].isdigit()))


def section_filter(lines, cfg):
    """Apply start_after / stop_at / stop_at_last / drop_sections. Returns kept lines and a count of cut lines."""
    cut = 0
    if cfg.get("start_after"):
        for i, l in enumerate(lines):
            m = re.search(cfg["start_after"], l)
            if m:
                keep_from = i if cfg.get("keep_start_line") else i + 1
                cut += keep_from
                lines = lines[keep_from:]
                if cfg.get("keep_start_line"):  # also drop title/author text before the match on that line
                    lines[0] = lines[0][m.start():]
                break
    if cfg.get("stop_at"):
        for i, l in enumerate(lines):
            if re.search(cfg["stop_at"], l):
                cut += len(lines) - i
                lines = lines[:i]
                break
    if cfg.get("stop_at_last"):
        idx = [i for i, l in enumerate(lines) if re.search(cfg["stop_at_last"], l)]
        if idx:
            cut += len(lines) - idx[-1]
            lines = lines[:idx[-1]]
    for start, end in cfg.get("drop_sections", []):
        out, skipping = [], False
        for l in lines:
            if not skipping and re.search(start, l):
                skipping = True
                cut += 1
                continue
            if skipping and re.search(end, l):
                skipping = False
            if skipping:
                cut += 1
            else:
                out.append(l)
        lines = out
    return lines, cut


def build_paragraphs(lines, is_docx, vocab):
    """Rebuild paragraphs from wrapped PDF lines; DOCX lines are already paragraphs. Headings split sections."""
    sections, paras, cur = [], [], []
    lens = sorted(len(l) for l in lines if l)
    p90 = lens[int(0.9 * (len(lens) - 1))] if lens else 0

    def flush_para():
        if cur:
            paras.append(" ".join(cur))
            cur.clear()

    for i, l in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if is_heading(l, nxt, is_docx):
            flush_para()
            if paras:
                sections.append(paras)
                paras = []
            continue
        if cur and cur[-1].endswith("-") and len(cur[-1]) > 1 and l[:1].islower():
            # word broken across lines: drop the hyphen only if the rejoined word is a real word
            head, tail = cur[-1][:-1], l
            rejoined = (head.split()[-1] + tail.split()[0]).lower() if head.split() else ""
            cur[-1] = (head + tail) if rejoined in vocab else (cur[-1] + tail)
        else:
            cur.append(l)
        ends_sentence = re.search(r"[.!?\"')\]]$", l)
        if is_docx or (ends_sentence and (len(l) < 0.8 * p90 or not nxt)):
            flush_para()
    flush_para()
    if paras:
        sections.append(paras)
    tidy = []
    for paras in sections:
        out = []
        for p in paras:
            m = re.search(r"\s*\bReferences?\s*:\s", p)  # reference list glued onto the last paragraph
            if m:
                p = p[:m.start()]
            p = NUMBERING.sub("", p)
            p = LEAD_HEADING.sub("", p)
            p = REPEATED_HEADING.sub("", p)
            if p.strip():
                out.append(p.strip())
        if out:
            tidy.append(out)
    return tidy


def dedupe_paragraphs(sections):
    """Within one document, drop repeated paragraphs (e.g. the same essay reused for two applications).
    When one paragraph mostly contains another, keep the longer version."""
    kept, dropped = [], 0  # kept: list of [section_index, text, shingles]
    for si, paras in enumerate(sections):
        for p in paras:
            sh = shingles(p)
            match = next((k for k in kept if len(sh & k[2]) / max(1, min(len(sh), len(k[2]))) >= 0.6), None)
            if match is None:
                kept.append([si, p, sh])
            else:
                dropped += 1
                if len(p) > len(match[1]):
                    match[1], match[2] = p, sh
    out = [[] for _ in sections]
    for si, p, _ in kept:
        out[si].append(p)
    return [s for s in out if s], dropped


def trim_fragments(t):
    """Drop a dangling sentence fragment at the start (lowercase start) or end (no final punctuation)."""
    trimmed = False
    if t[:1].islower():
        m = re.search(r"[.!?][\"')\]]?\s+(?=[A-Z\"(\[])", t)
        if m:
            t, trimmed = t[m.end():], True
    if not re.search(r"[.!?][\"')\]]?$", t.rstrip()):
        idx = max(t.rfind(". "), t.rfind("? "), t.rfind("! "), t.rfind(".\n"))
        if idx > 0:
            t, trimmed = t[:idx + 1], True
    return t.strip(), trimmed


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])", text)
    out = []
    for p in parts:
        if out and (out[-1].split()[-1].lower() in ABBREV if out[-1].split() else False):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def wc(s):
    return len(s.split())


def chunk(sections):
    """Group paragraphs into passages of MIN..MAX words without crossing section boundaries."""
    passages, short_dropped = [], 0
    for paras in sections:
        sec_passages, buf = [], []

        def flush():
            nonlocal short_dropped
            if not buf:
                return
            text = "\n\n".join(buf)
            if wc(text) >= MIN_WORDS:
                sec_passages.append(text)
            elif sec_passages and wc(sec_passages[-1]) + wc(text) <= MAX_WORDS:
                sec_passages[-1] += "\n\n" + text
            else:
                short_dropped += 1
            buf.clear()

        for p in paras:
            if wc(p) > MAX_WORDS:
                flush()
                group = []
                for s in split_sentences(p):
                    if group and wc(" ".join(group)) + wc(s) > TARGET_WORDS:
                        sec_passages.append(" ".join(group))
                        group = []
                    group.append(s)
                if group:
                    tail = " ".join(group)
                    if wc(tail) < MIN_WORDS and sec_passages and wc(sec_passages[-1]) + wc(tail) <= MAX_WORDS:
                        sec_passages[-1] += " " + tail
                    else:
                        buf.append(tail)
            elif wc("\n\n".join(buf + [p])) <= TARGET_WORDS:
                buf.append(p)
            else:
                flush()
                buf.append(p)
        flush()
        passages.extend(sec_passages)
    return passages, short_dropped


def passage_problem(t):
    words = t.split()
    letters = [c for c in t if c.isalpha()]
    if not MIN_WORDS <= len(words) <= MAX_WORDS + 40:
        return "length"
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.98:
        return "non_english"
    if len(split_sentences(t)) < 2:
        return "single_sentence"
    if sum(any(ch.isdigit() for ch in w) for w in words) / len(words) > 0.2:
        return "number_heavy"
    if sum(w.isupper() and len(w) > 1 for w in words) / len(words) > 0.3:
        return "all_caps"
    return None


def shingles(t, n=5):
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def main():
    if not SOURCES.exists():
        raise SystemExit("Missing prepare_data/sources.json: copy sources.example.json and fill it in.")
    cfg_all = json.loads(SOURCES.read_text(encoding="utf-8"))
    # sentences naming a person (you, co-authors, teachers) or holding an ID number are removed
    patterns = [rf"\b{re.escape(n)}\b" for n in cfg_all.get("_names", [])] + cfg_all.get("_id_patterns", [])
    name_re = re.compile("|".join(patterns) or r"(?!x)x", re.I)
    vocab = load_dict()
    OUT.mkdir(exist_ok=True)
    report, kept, ident_hits = [], [], Counter()
    for fname, cfg in cfg_all.items():
        if fname.startswith("_"):
            continue
        raw_path = RAW / (Path(fname).stem + ".txt")
        raw = raw_path.read_text(encoding="utf-8") if raw_path.exists() else ""
        row = {"file": fname, "include": bool(cfg.get("include")) and not cfg.get("locked"),
               "category": cfg.get("category"), "split": cfg.get("split"), "reason": cfg.get("reason", ""),
               "raw_words": wc(raw), "kept_words": 0, "passages": 0, "drops": Counter()}
        report.append(row)
        if not row["include"]:
            continue
        lines = [norm_chars(l) for l in raw.replace("\f", "\n").split("\n")]
        for pat in cfg.get("strip_regex", []):
            lines = [re.sub(pat, "", l) for l in lines]
        lines = [l for l in lines if l]
        lines, cut = section_filter(lines, cfg)
        row["drops"]["section_cut"] += cut
        counts = Counter(l for l in lines if len(l) < 100)
        repeated = {l for l, c in counts.items() if c >= 3}
        good = []
        for l in lines:
            pieces = english_segments(l) if has_thai(l) else [l]
            if has_thai(l):
                row["drops"]["thai_or_form" if not pieces else "thai_removed_english_kept"] += 1
            for piece in pieces:
                r = drop_reason(piece, cfg, repeated)
                if r:
                    row["drops"][r] += 1
                elif cfg.get("split_sections"):
                    good.extend(split_numbered_sections(piece))
                else:
                    good.append(piece)
        if cfg.get("strip_title") and good:
            title = re.escape(Path(fname).stem).replace("\\ ", r"\s+")
            good[0] = re.sub(rf"^{title}\??\s*", "", good[0], flags=re.I)
        sections = build_paragraphs(good, fname.endswith(".docx"), vocab)
        sections, repeats = dedupe_paragraphs(sections)
        row["drops"]["repeated_paragraph"] += repeats
        passages, short = chunk(sections)
        row["drops"]["short_fragment"] += short
        for p in passages:
            # drop whole sentences that name a person (you, co-authors, teachers) instead of leaving broken grammar
            kept_paras = []
            for para in p.split("\n\n"):
                sents = []
                for s in split_sentences(para):
                    hit = name_re.search(s)
                    if hit:
                        ident_hits["id" if hit.group(0)[:1].isdigit() else "name"] += 1
                    elif junk_sentence(s):
                        row["drops"]["table_or_equation_sentence"] += 1
                    else:
                        sents.append(s)
                if sents:
                    kept_paras.append(" ".join(sents))
            p = "\n\n".join(kept_paras)
            p, n = URL_EMAIL.subn("", p)
            ident_hits["url_or_email"] += n
            if cfg.get("fix_glued"):
                p = fix_glued(p, vocab)
            for pattern, replacement in cfg_all.get("_replace", []):  # e.g. a placeholder left in a draft
                p = re.sub(rf"(^|[.!?]\s+|\n\n){pattern}", lambda m: m.group(1) + replacement[:1].upper() + replacement[1:], p, flags=re.I)
                p = re.sub(pattern, replacement, p, flags=re.I)
            p = re.sub(r"^\([^()]{0,80}\d{4}[a-z]?\)\s*", "", p)  # citation left over from the previous passage
            p = re.sub(r"[ \t]+", " ", p).replace(" ,", ",").replace(" .", ".").strip()
            p, was_trimmed = trim_fragments(p)
            if was_trimmed:
                row["drops"]["trimmed_fragment"] += 1
            prob = passage_problem(p)
            if prob:
                row["drops"]["passage_" + prob] += 1
                continue
            kept.append({"source": fname, "category": cfg["category"], "split": cfg["split"], "text": p})

    # de-duplicate (exact + near-duplicate) across all kept passages, keeping the first seen
    seen, final = [], []
    for k in kept:
        sh = shingles(k["text"])
        if any(len(sh & s) / max(1, len(sh | s)) >= 0.5 for s in seen):
            next(r for r in report if r["file"] == k["source"])["drops"]["near_duplicate"] += 1
            continue
        seen.append(sh)
        final.append(k)

    rng = random.Random(SEED)
    per_doc = defaultdict(int)
    doc_index = {f: i for i, f in enumerate(f for f in cfg_all if not f.startswith("_"))}
    for k in final:
        per_doc[k["source"]] += 1
        cfg = cfg_all[k["source"]]
        stem = cfg.get("short_id") or re.sub(r"[^A-Za-z0-9]+", "_", Path(k["source"]).stem).strip("_")[:24]
        stem = stem or f"doc{doc_index[k['source']]:02d}"
        k["doc"] = stem  # anonymous document label; file names stay out of the dataset
        k["id"] = f"{stem}-{per_doc[k['source']]:03d}"
        k["n_words"] = wc(k["text"])
        k["n_sentences"] = len(split_sentences(k["text"].replace("\n\n", " ")))
        k["has_citation"] = bool(CITATION.search(k["text"]))
        k["has_numbers"] = bool(re.search(r"\d", k["text"]))
    train_idx = [i for i, k in enumerate(final) if k["split"] == "train"]
    for i in rng.sample(train_idx, max(1, round(VAL_SHARE * len(train_idx)))):
        final[i]["split"] = "val"
    for r in report:
        r["passages"] = sum(1 for k in final if k["source"] == r["file"])
        r["kept_words"] = sum(k["n_words"] for k in final if k["source"] == r["file"])

    order = ["id", "doc", "category", "split", "n_words", "n_sentences", "has_citation", "has_numbers", "text"]
    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for k in rows:
                f.write(json.dumps({key: k[key] for key in order}, ensure_ascii=False) + "\n")
    dump(OUT / "all_passages.jsonl", final)
    for s in ("train", "val", "test"):
        dump(OUT / f"{s}.jsonl", [k for k in final if k["split"] == s])
    write_report(report, final, ident_hits, rng)


def write_report(report, final, ident_hits, rng):
    lines = ["# Cleaning report", "",
             "Built by `prepare_data/clean.py` from `prepare_data/sources.json`. Edit `include` there and rerun to change what goes in.", "",
             "| Source | In? | Category | Split | Raw words | Kept words | Passages | Main drops | Note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report:
        drops = ", ".join(f"{k} {v}" for k, v in r["drops"].most_common() if v)[:120] or "-"
        lines.append(f"| {r['file']} | {'yes' if r['include'] else 'no'} | {r['category']} | {r['split']} | "
                     f"{r['raw_words']:,} | {r['kept_words']:,} | {r['passages']} | {drops} | {r['reason']} |")
    tot = Counter(k["split"] for k in final)
    name_hits, id_hits = ident_hits["name"], ident_hits["id"]
    words = Counter()
    for k in final:
        words[k["split"]] += k["n_words"]
    lines += ["", "## Totals", "",
              f"- Passages kept: **{len(final)}** ({sum(words.values()):,} words)",
              *[f"- {s}: {tot[s]} passages, {words[s]:,} words" for s in ("train", "val", "test")],
              f"- Passages with citations: {sum(k['has_citation'] for k in final)}; with numbers: {sum(k['has_numbers'] for k in final)}",
              f"- Sentences removed because they named a person: {name_hits}; with a student ID: {id_hits}; "
              f"URLs/emails removed: {ident_hits['url_or_email']} (most name/ID lines were already dropped as headers)",
              "", "## Spot-check samples (random)", ""]
    for k in rng.sample(final, min(4, len(final))):
        snippet = k["text"].replace("\n\n", " / ")
        lines += [f"**{k['id']}** ({k['split']}, {k['n_words']} words)", "", "> " + snippet[:600] + ("…" if len(snippet) > 600 else ""), ""]
    (OUT / "cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:len(report) + 14]))


if __name__ == "__main__":
    main()
