"""The facts check: a rewrite must keep every number, citation and acronym of its source, and add none.

Each text is reduced to three sets (numbers, citations, acronyms) and the sets must be equal. Order doesn't
matter, so moving a fact within the passage is fine; dropping, adding or changing one is not.

Rules, each added after a false alarm in the first run:
  - "%" is ignored: "4 percent" = "4%", and "16.7–72.7%" = "16.7% to 72.7%".
  - A number written as a word counts as kept: "6" = "six", "0" = "zero". ("one" is excluded on purpose:
    it is also a pronoun, so it would hide a dropped "1".)
  - List and footnote numbers left over from PDF extraction are ignored: "…the matrix. 6 The data…".
  - A hyphenated term counts by its acronym parts: "PAM-proximal" -> PAM, "CAR-T" -> CAR, "qPCR-like" -> qPCR.
  - An acronym has two capitals in a row (CML, qPCR, crRNA) or a capital and a digit (IC50, 3D).
    "BioMedical" is not an acronym.
  - A plural acronym counts as singular, on both sides: PLOs -> PLO, SMILES -> SMILE.

What it still can't see: a number that keeps its digits but changes meaning (15% of variance -> r = 0.15
is caught only because the digits differ), and an acronym replaced by its full name.
"""
import re

NUMBER_WORDS = {"0": "zero", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
                "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve", "15": "fifteen",
                "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
                "80": "eighty", "90": "ninety", "100": "hundred"}

# A number that is not part of a word: the 1 in "ABL1" is not a number, the 1 in "HIV-1" is.
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?!\w)")
# A list or footnote number: at the start of a sentence ("… matrix. 6 The data", "…: 1) supervised"),
# written as "2.)" anywhere, or after a paragraph sign ("¶4").
LIST_MARKER = re.compile(r"(^|[.!?:;]\s+)(?:\d{1,2}[.)]?\s+(?=[A-Z])|\d{1,2}\)\s+)|\b\d{1,2}\.\)|[¶§]\s*\d+")
# Numbered citations: [4], [4, 7], [4–7]
NUMBERED_CITATION = re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]")
# An author-year citation, kept as "Surname Year": (Smith, 2020), (Smith et al., 2020), (Smith & Lee, 2020)
SURNAME = r"([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)(?:\s+and)?\s+[A-Z][A-Za-z'’\-]+)?"
CITATION_IN_BRACKETS = re.compile(SURNAME + r",?\s+(\d{4}[a-z]?)\b")
CITATION_IN_SENTENCE = re.compile(SURNAME + r"\s+\((\d{4}[a-z]?)\)")  # Smith et al. (2020)
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*[A-Za-z0-9]|[A-Za-z0-9]")


def is_acronym(token):
    return bool(re.search(r"[A-Z]{2}", token) or (re.search(r"[A-Z]", token) and re.search(r"\d", token)))


def numbers(text):
    text = LIST_MARKER.sub(lambda m: m.group(1) or "", text)
    found = set()
    for n in NUMBER.findall(text):
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", n):
            n = n.replace(",", "")  # 100,000 -> 100000
        found.add(n)
    return found


def citations(text):
    found = {" ".join(c.replace("–", "-").split()) for c in NUMBERED_CITATION.findall(text)}
    for inside in re.findall(r"\(([^()]*)", text):  # from each "(" to the next bracket
        found |= {f"{name} {year}" for name, year in CITATION_IN_BRACKETS.findall(inside)}
    found |= {f"{name} {year}" for name, year in CITATION_IN_SENTENCE.findall(text)}
    return found


def acronyms(text):
    found = set()
    for token in WORD.findall(text):
        for part in token.split("-"):
            if len(part) >= 3 and part[-1] in "sS" and is_acronym(part[:-1]):
                part = part[:-1]  # plural: PLOs -> PLO
            if is_acronym(part):
                found.add(part)
    return found


def extract_facts(text):
    return {"numbers": numbers(text), "citations": citations(text), "acronyms": acronyms(text)}


def facts_match(source, rewrite):
    """Compare the facts of a rewrite with its source.
    Returns {"ok": bool, "missing": [facts of the source not in the rewrite], "extra": [facts added]}."""
    a, b = extract_facts(source), extract_facts(rewrite)
    words_a = set(re.findall(r"[a-z]+", source.lower()))
    words_b = set(re.findall(r"[a-z]+", rewrite.lower()))
    missing, extra = [], []
    for kind in a:
        lost, added = a[kind] - b[kind], b[kind] - a[kind]
        if kind == "numbers":  # a number written as a word on the other side is kept
            lost = {n for n in lost if NUMBER_WORDS.get(n) not in words_b}
            added = {n for n in added if NUMBER_WORDS.get(n) not in words_a}
        missing += sorted(lost)
        extra += sorted(added)
    return {"ok": not missing and not extra, "missing": missing, "extra": extra}
