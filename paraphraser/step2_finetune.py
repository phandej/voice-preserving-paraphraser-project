"""Step 2: fine-tuning (SFT). The model reads a plain version and learns to write my original, word by word.
Only a small LoRA add-on is trained; the base model never changes.

    python -m paraphraser.step2_finetune [--force] [--fraction 0.25 --set out_dir=runs/frac25]

With keep_best_epoch (the default), the model is checked on the validation passages after every epoch and the
best epoch is kept. In the first run, more than one epoch made the model memorise its examples.
"""
import json
import shutil

from .config import parse_args
from .data import keep_fraction, log, read_jsonl, set_seed, usable_pairs
from .prompts import rewrite_messages


def best_epoch(history):
    """(epoch, validation loss) with the lowest validation loss, from the trainer's log."""
    evals = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
    return min(evals, key=lambda e: e[1]) if evals else (None, None)


def main():
    def options(parser):
        parser.add_argument("--fraction", type=float, help="share of training passages to use")
    cfg, run, args = parse_args("Step 2: fine-tuning", options)
    S = cfg["finetune"]
    fraction = args.fraction if args.fraction is not None else S["train_fraction"]
    if (run.sft_adapter / "adapter_config.json").exists() and not args.force:
        log(f"{run.sft_adapter} already exists; add --force to train again (then redo step 3 with --force).")
        return
    set_seed(cfg["seed"])

    pairs = read_jsonl(run.pairs)
    if not pairs:
        raise SystemExit("No training pairs yet: run step 1 first.")
    train = keep_fraction(usable_pairs(pairs, "train"), fraction, cfg["seed"])
    val = usable_pairs(pairs, "val")
    log(f"training on {len(train)} pairs from {len({p['id'] for p in train})} passages; {len(val)} validation pairs")

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    from .models import add_lora, compute_dtype, load_model, load_tokenizer, pad, prepare_for_training, require_peft, training_example
    require_peft()

    tok = load_tokenizer(cfg["models"]["learner"])
    def examples(rows):
        made = [training_example(tok, rewrite_messages(p["plain"]), p["original"], S["max_len"]) for p in rows]
        return [e for e in made if e is not None]
    train_examples, val_examples = examples(train), examples(val)
    keep_best = S["keep_best_epoch"] and bool(val_examples)

    model = add_lora(prepare_for_training(load_model(cfg["models"]["learner"])), S)
    checkpoints = run.file("sft_checkpoints")
    steps = -(-len(train_examples) // S["grad_accum"]) * S["epochs"]
    settings = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=S["epochs"], learning_rate=S["learning_rate"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=S["grad_accum"],          # 1 x 8 = an effective batch of 8 examples
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * steps)), logging_steps=5,
        eval_strategy="epoch" if val_examples else "no",
        save_strategy="epoch" if keep_best else "no",
        load_best_model_at_end=keep_best, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=1, bf16=compute_dtype() == torch.bfloat16, report_to="none",
        remove_unused_columns=False, seed=cfg["seed"])
    trainer = Trainer(model=model, args=settings, train_dataset=Dataset.from_list(train_examples),
                      eval_dataset=Dataset.from_list(val_examples) if val_examples else None,
                      data_collator=lambda batch: pad(batch, tok.pad_token_id))
    trainer.train()

    model.save_pretrained(str(run.sft_adapter))  # only the add-on is saved (tens of MB)
    tok.save_pretrained(str(run.sft_adapter))
    shutil.rmtree(checkpoints, ignore_errors=True)
    epoch, loss = best_epoch(trainer.state.log_history)
    run.file("sft_log.json").write_text(json.dumps(
        {"train_pairs": len(train_examples), "val_pairs": len(val_examples), "fraction": fraction,
         "kept_epoch": epoch if keep_best else S["epochs"], "best_val_loss": loss, "settings": S,
         "history": trainer.state.log_history}, indent=1))
    log(f"saved the add-on to {run.sft_adapter}" + (f" (best epoch {epoch:g}, validation loss {loss:.3f})" if keep_best else ""))


if __name__ == "__main__":
    main()
