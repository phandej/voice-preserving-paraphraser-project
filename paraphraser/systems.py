"""The rewriting systems that can be compared, and loading a trained one.

  base       the untrained small model (used zero-shot and few-shot)
  steering   the untrained model nudged towards my style (step 4)
  sft        the model after fine-tuning (step 2)
  sft_dpo    the model after fine-tuning and preference tuning (step 3): the final model
"""
import contextlib


def required_files(run, system):
    return {"base": [], "steering": [run.style_vector],
            "sft": [run.sft_adapter / "adapter_config.json"],
            "sft_dpo": [run.sft_adapter / "adapter_config.json", run.dpo_adapter / "adapter_config.json"],
            }[system]


def is_trained(run, system):
    return all(path.exists() for path in required_files(run, system))


def best_trained(run):
    return next(s for s in ("sft_dpo", "sft", "steering", "base") if is_trained(run, s))


def last_trained(run, system):
    """When the system was last (re)trained, as a file time; 0 for the untrained model."""
    return max([path.stat().st_mtime for path in required_files(run, system)], default=0)


def load(cfg, run, system):
    """Returns (model, tokenizer, context). Generate inside `with context():` (it adds steering if needed)."""
    if not is_trained(run, system):
        raise SystemExit(f"'{system}' isn't trained yet. Run its step first, or use: {best_trained(run)}")
    import torch
    from .models import load_model, load_tokenizer, require_peft, steer

    tok = load_tokenizer(cfg["models"]["learner"])
    model = load_model(cfg["models"]["learner"])
    if system == "base":
        return model.eval(), tok, contextlib.nullcontext
    if system == "steering":
        saved = torch.load(run.style_vector, map_location="cpu")
        # older runs saved "alpha" and "vector" instead of "strength" and "direction"
        strength, direction = saved.get("strength", saved.get("alpha")), saved.get("direction", saved.get("vector"))
        vector = (strength * saved["scale"] * direction).to(model.device)
        return model.eval(), tok, lambda: steer(model, saved["layer"], vector)

    require_peft()
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(run.sft_adapter))
    if system == "sft_dpo":
        # the preference add-on was trained on top of the fine-tuned model with add-on 1 merged in
        model = PeftModel.from_pretrained(model.merge_and_unload(), str(run.dpo_adapter))
    return model.eval(), tok, contextlib.nullcontext
