"""Small text helpers that need no model."""
import difflib
import re

ABBREVIATIONS = {"e.g.", "i.e.", "et al.", "al.", "fig.", "eq.", "vs.", "dr.", "mr.", "ms.", "no.", "approx.",
                 "cf.", "etc."}


def split_sentences(text):
    """Split after . ! or ? when the next sentence starts with a capital, digit, quote or bracket.
    A split right after an abbreviation such as "et al." is undone."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])", " ".join(text.split()))
    sentences = []
    for part in parts:
        if sentences and sentences[-1].split()[-1].lower() in ABBREVIATIONS:
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return [s for s in sentences if s.strip()]


def copy_ratio(a, b):
    """How much of the wording two texts share, from 0 (nothing) to 1 (identical)."""
    return difflib.SequenceMatcher(None, a.lower().split(), b.lower().split(), autojunk=False).ratio()
