"""The prompts sent to the models, and clean-up of what they write back."""
import re

# Used for every rewrite, in training and at use time. Using exactly the same prompt in both is what
# "switches on" the learned style.
SYSTEM_PROMPT = ("You rewrite text in the author's own writing style. "
                 "Keep every fact, number, unit, citation and technical term unchanged.")

# Step 1: the larger model removes my style. The small model then learns the reverse: plain -> mine.
NEUTRALIZE_PROMPT = (
    "Rewrite the passage below in plain, neutral, generic English, the way a different writer would. "
    "Change the word choice and sentence structure. Keep every fact, number, unit, citation and technical "
    "term exactly as written. Do not add, remove or reorder information. Output only the rewritten passage."
    "\n\nPassage:\n{text}")


def neutralize_messages(text):
    return [{"role": "user", "content": NEUTRALIZE_PROMPT.format(text=text)}]


def rewrite_messages(text):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Rewrite in my style:\n\n" + text}]


def few_shot_messages(text, examples):
    """Baseline without training: show the model a few of my passages in the prompt."""
    shown = "\n\n---\n\n".join(examples)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Here are examples of my writing:\n\n{shown}\n\nRewrite in my style:\n\n{text}"}]


def clean_output(text):
    """Remove chatty openings ("Here is the rewritten passage:") and surrounding quotes."""
    text = text.strip()
    text = re.sub(r"^(here is|here's|sure|certainly|okay)[^\n]*:\s*\n+", "", text, flags=re.I)
    text = re.sub(r"^(rewritten passage|rewritten text|rewrite)\s*:\s*", "", text, flags=re.I)
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    return text
