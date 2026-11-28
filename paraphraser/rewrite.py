"""Rewrite your own draft in your style, with the best system trained so far.

    python -m paraphraser.rewrite --text "Your draft paragraph..."
    python -m paraphraser.rewrite --file draft.txt [--system sft]

Paragraphs (separated by a blank line) are rewritten one at a time. Any changed number, citation or acronym is
reported under the paragraph, so you can decide whether it matters.
"""
from pathlib import Path

from .config import parse_args
from .data import log
from .facts import facts_match
from .prompts import clean_output, rewrite_messages
from .systems import best_trained, load


def main():
    def options(parser):
        parser.add_argument("--text")
        parser.add_argument("--file")
        parser.add_argument("--system", choices=["sft_dpo", "sft", "steering", "base"], help="default: the best trained")
    cfg, run, args = parse_args("Rewrite text in your style", options)
    source = args.text or Path(args.file).read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in source.split("\n\n") if p.strip()]
    system = args.system or best_trained(run)
    log(f"rewriting with: {system}")

    from .models import generate
    model, tok, context = load(cfg, run, system)
    with context():
        rewrites = generate(model, tok, [rewrite_messages(p) for p in paragraphs],
                            max_new_tokens=cfg["evaluate"]["max_new_tokens"], batch_size=cfg["evaluate"]["batch_size"],
                            label="rewrite")
    for paragraph, rewrite in zip(paragraphs, rewrites):
        rewrite = clean_output(rewrite)
        print(rewrite)
        check = facts_match(paragraph, rewrite)
        if not check["ok"]:
            print(f"\n[facts check] lost: {check['missing']}  added: {check['extra']}")
        print()


if __name__ == "__main__":
    main()
