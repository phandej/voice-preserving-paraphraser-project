"""Data preparation, part 1: extract the raw text of your PDF and Word documents.

    pip install pypdf python-docx
    python prepare_data/extract.py raw_text <folder or file> [<folder or file> ...]

Writes one .txt per document plus extract_summary.json into raw_text/ (git ignores that folder).
"""
import json
import re
import sys
from pathlib import Path

import docx  # python-docx
import pypdf


def glued(text):
    """True when spaces were lost in extraction (very long 'words')."""
    toks = re.findall(r"[A-Za-z]+", text)
    return bool(toks) and sum(map(len, toks)) / len(toks) > 12


def pdf_text(path):
    reader = pypdf.PdfReader(str(path))
    pages = []
    for p in reader.pages:
        t = p.extract_text() or ""
        if glued(t):  # some PDFs drop spaces in plain mode; layout mode keeps them
            t = p.extract_text(extraction_mode="layout") or t
        pages.append(t)
    return "\n\f\n".join(pages), len(pages)


def docx_text(path):
    d = docx.Document(str(path))
    paras = [p.text for p in d.paragraphs]
    # include table cells too, marked so they can be dropped later
    for t in d.tables:
        for row in t.rows:
            paras.append("[TABLE] " + " | ".join(c.text.strip() for c in row.cells))
    return "\n".join(paras), None


def thai_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("฀" <= c <= "๿" for c in letters) / len(letters)


def main(out, sources):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for s in map(Path, sources):
        files += sorted(s.iterdir()) if s.is_dir() else [s]
    summary = []
    for f in files:
        if f.name.startswith(".") or f.suffix.lower() not in {".pdf", ".docx"}:
            continue
        try:
            text, pages = pdf_text(f) if f.suffix.lower() == ".pdf" else docx_text(f)
            err = None
        except Exception as e:  # keep going on bad files
            text, pages, err = "", None, repr(e)
        (out / (f.stem + ".txt")).write_text(text, encoding="utf-8")
        words = len(re.findall(r"\S+", text))
        summary.append({
            "file": f.name, "pages": pages, "words": words,
            "thai_ratio": round(thai_ratio(text), 2), "error": err,
        })
    (out / "extract_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in summary:
        print(f"{s['words']:>7} words | pages {s['pages']} | thai {s['thai_ratio']:.2f} | {s['file']}" + (f" | ERROR {s['error']}" if s['error'] else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
