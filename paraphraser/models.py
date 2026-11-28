"""Loading the language models, generating text, and the pieces needed to train them. Needs a GPU."""
import contextlib
import warnings

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .data import log

# LoRA add-ons go on every attention and MLP layer of each Qwen2 block
LORA_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def compute_dtype():
    # A free T4 GPU has no bfloat16. Full 32-bit avoids the float16 overflow problems Qwen models can hit.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # needed for batched generation
    return tok


def load_model(name, four_bit=False):
    """four_bit is only used for the 7B neutraliser: it then needs about 5 GB instead of 15 GB."""
    if four_bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(name, device_map="auto", quantization_config=quant)
    try:
        return AutoModelForCausalLM.from_pretrained(name, device_map="auto", dtype=compute_dtype())
    except TypeError:  # transformers before 4.56 calls it torch_dtype
        return AutoModelForCausalLM.from_pretrained(name, device_map="auto", torch_dtype=compute_dtype())


def require_peft():
    """Stop with the fix if peft can't run. Current peft refuses to start when Colab's old torchao is installed."""
    try:
        from peft.import_utils import is_torchao_available
        is_torchao_available()
    except ImportError as error:
        if "torchao" in str(error):
            raise SystemExit(f"{error}\nFix: run  !pip uninstall -y torchao  (this project doesn't use it).")


def prepare_for_training(model):
    """Save GPU memory: recompute activations during the backward pass instead of storing them."""
    model.config.use_cache = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def add_lora(model, settings):
    """Freeze the model and attach a small trainable LoRA add-on (about 1% of the weights)."""
    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(r=settings["lora_r"], lora_alpha=settings["lora_alpha"],
                      lora_dropout=settings.get("lora_dropout", 0.05), task_type="CAUSAL_LM",
                      target_modules=LORA_LAYERS)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def chat_prompt(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, conversations, max_new_tokens=600, temperature=0.0, batch_size=4, n=1, label="generate"):
    """One reply per conversation (a list of n replies when n > 1).
    temperature 0 gives the single most likely reply; higher values sample more varied replies."""
    model.eval()
    replies = []
    for start in range(0, len(conversations), batch_size):
        prompts = [chat_prompt(tok, c) for c in conversations[start:start + batch_size]]
        inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        sampling = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, num_return_sequences=n,
                                pad_token_id=tok.pad_token_id, **sampling)
        # prompts are left-padded to the same length, so the reply starts at the same position in every row
        texts = tok.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        texts = [t.strip() for t in texts]
        replies += [texts[i * n:(i + 1) * n] for i in range(len(prompts))] if n > 1 else texts
        log(f"{label}: {min(start + batch_size, len(conversations))}/{len(conversations)}")
    return replies


# ---------------------------------------------------------------- training examples

def training_example(tok, messages, answer, max_len):
    """Token ids of prompt + answer. Labels are -100 (ignored) on the prompt, so the model is only graded on
    the answer. The answer ends with Qwen's end-of-turn token, so the model learns where to stop."""
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    prompt_ids = tok(chat_prompt(tok, messages), add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer + end, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    if all(label == -100 for label in labels):
        return None  # the prompt alone is longer than max_len
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def pad(examples, pad_id):
    width = max(len(e["input_ids"]) for e in examples)
    fill = lambda seq, value: seq + [value] * (width - len(seq))
    return {"input_ids": torch.tensor([fill(e["input_ids"], pad_id) for e in examples]),
            "attention_mask": torch.tensor([fill(e["attention_mask"], 0) for e in examples]),
            "labels": torch.tensor([fill(e["labels"], -100) for e in examples])}


def answer_logprob(model, batch):
    """Total log-probability of each answer, and its number of tokens."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    labels = batch["labels"][:, 1:]  # the logits at position t predict token t + 1
    token_logprob = -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                     ignore_index=-100, reduction="none").view(labels.shape)
    mask = (labels != -100).float()
    return (token_logprob * mask).sum(-1), mask.sum(-1)


# ---------------------------------------------------------------- steering

def decoder_layers(model):
    """The list of transformer blocks (model.model.layers for Qwen, nested deeper inside peft)."""
    found = [m for name, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers"]
    if not found:
        raise RuntimeError("could not find the decoder layers")
    return max(found, key=len)


@contextlib.contextmanager
def steer(model, layer_index, vector):
    """While active, add `vector` to the output of one decoder layer at every position."""
    def add_vector(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vector.to(output[0].dtype),) + tuple(output[1:])
        return output + vector.to(output.dtype)

    handle = decoder_layers(model)[layer_index].register_forward_hook(add_vector)
    try:
        yield
    finally:
        handle.remove()
