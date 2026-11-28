"""Reading and writing data files, and choosing which training pairs to use."""
import json
import os
import random
import time
from pathlib import Path


def log(message):
    print(time.strftime("[%H:%M:%S] ") + str(message), flush=True)


def read_jsonl(path):
    """All rows of a JSON-lines file, or [] if the file doesn't exist yet."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    """Write all rows. A temporary file is renamed over the old one, so a Colab disconnect in the middle of
    writing can't leave a half-written file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path, rows):
    """Add rows to the end of a file. The slow steps save each finished chunk this way, so a disconnect
    loses at most one chunk of work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_passages(cfg):
    """My passages, by split: {"train": [...], "val": [...], "test": [...]}."""
    folder = Path(cfg["data_dir"])
    return {split: read_jsonl(folder / f"{split}.jsonl") for split in ("train", "val", "test")}


def usable_pairs(pairs, split, one_per_passage=False):
    """Pairs of a split that passed the checks in step 1.

    A passage can have two plain versions (two pairs with the same answer). one_per_passage keeps only the
    first, for steps that need each passage once.
    """
    rows = [p for p in pairs if p["split"] == split and p["usable"]]
    if one_per_passage:
        first = {}
        for p in sorted(rows, key=lambda p: p["variant"]):
            first.setdefault(p["id"], p)
        rows = list(first.values())
    return rows


def keep_fraction(pairs, fraction, seed):
    """A random share of the passages, for the "how much data is needed" experiment.
    Both plain versions of a kept passage stay together."""
    if fraction >= 1:
        return pairs
    ids = sorted({p["id"] for p in pairs})
    keep = set(random.Random(seed).sample(ids, max(1, round(fraction * len(ids)))))
    return [p for p in pairs if p["id"] in keep]


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
