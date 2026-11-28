"""Settings: read config.json, apply --set overrides, and know where each file of a run is saved."""
import argparse
import json
from pathlib import Path


def load_config(path="config.json", overrides=()):
    """Read the JSON config, then apply overrides such as "finetune.epochs=1" or "out_dir=runs/test".

    Values are parsed as JSON when possible, so "1" becomes 1, "false" becomes False and "[1,2]" a list.
    """
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, _, value = item.partition("=")
        *parents, last = key.strip().split(".")
        node = cfg
        for name in parents:
            node = node.setdefault(name, {})
        try:
            node[last] = json.loads(value)
        except json.JSONDecodeError:
            node[last] = value
    return cfg


class Run:
    """The files of one run folder (runs/main by default)."""

    def __init__(self, cfg):
        self.dir = Path(cfg["out_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        # pairs_file lets an experiment reuse the pairs of another run instead of making new ones
        self.pairs = Path(cfg["pairs_file"]) if cfg.get("pairs_file") else self.dir / "pairs.jsonl"
        self.sft_adapter = self.dir / "sft_adapter"
        self.dpo_adapter = self.dir / "dpo_adapter"
        self.style_vector = self.dir / "style_vector.pt"
        self.outputs = self.dir / "outputs"          # one file of test-set rewrites per system
        self.analysis = self.dir / "analysis"

    def file(self, name):
        return self.dir / name


def parse_args(description, add_arguments=None):
    """Command-line options shared by every step. Returns (cfg, run, args)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="change one setting, e.g. --set finetune.epochs=1 (can be repeated)")
    parser.add_argument("--force", action="store_true", help="redo this step even if its output exists")
    if add_arguments:
        add_arguments(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    return cfg, Run(cfg), args
