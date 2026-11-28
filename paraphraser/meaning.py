"""The meaning check: do two texts say the same thing? A score from 0 (unrelated) to 1 (same meaning).

An NLI model (natural language inference) says whether one text supports ("entails") another. NLI models are
trained on short texts and answer "neutral" when given a whole paragraph, so the check works sentence by
sentence (as in SummaC, Laban et al., 2022):

  1. For each sentence of B, find the best-supporting window of 1-2 sentences of A.  (Did A lose anything?)
  2. Do the same the other way round.                                                  (Did B add anything?)
  3. The score is the average of the two directions.
"""
from .text import split_sentences


def windows(sentences, width=2):
    """Every run of 1..width consecutive sentences, joined into one text."""
    return [" ".join(sentences[i:i + k]) for k in range(1, width + 1) for i in range(len(sentences) - k + 1)]


def two_way_entailment(text_pairs, entail, width=2):
    """Meaning score for each (a, b) pair.

    entail(premises, hypotheses) must return P(entailment) for each premise/hypothesis pair. Any function
    works, which lets the tests use a simple stand-in instead of a real model.
    """
    jobs = {}       # (premise, hypothesis) -> index; each unique pair is scored once
    lookups = []    # (pair index, direction, sentence index, job index)
    for k, (a, b) in enumerate(text_pairs):
        for direction, (premise_text, hypothesis_text) in enumerate(((a, b), (b, a))):
            premises = windows(split_sentences(premise_text) or [premise_text], width)
            for s, sentence in enumerate(split_sentences(hypothesis_text) or [hypothesis_text]):
                for premise in premises:
                    lookups.append((k, direction, s, jobs.setdefault((premise, sentence), len(jobs))))
    probs = entail([p for p, _ in jobs], [h for _, h in jobs]) if jobs else []

    best = {}  # best support for each sentence
    for k, direction, s, j in lookups:
        best[k, direction, s] = max(best.get((k, direction, s), 0.0), probs[j])
    scores = []
    for k in range(len(text_pairs)):
        sides = []
        for direction in (0, 1):
            values = [v for (kk, d, _), v in best.items() if kk == k and d == direction]
            sides.append(sum(values) / len(values) if values else 0.0)
        scores.append(sum(sides) / 2)
    return scores


class MeaningScorer:
    """Wraps the NLI cross-encoder (DeBERTa-v3). Needs torch and transformers."""

    def __init__(self, model_name, batch_size=32, max_length=512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {int(i): str(name).lower() for i, name in self.model.config.id2label.items()}
        self.entail_index = next(i for i, name in labels.items() if "entail" in name)
        self.batch_size, self.max_length = batch_size, max_length

    def entail(self, premises, hypotheses):
        # similar lengths go in the same batch, so less padding is computed
        order = sorted(range(len(premises)), key=lambda i: len(premises[i]) + len(hypotheses[i]))
        probs = [0.0] * len(premises)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            batch = self.tokenizer([premises[i] for i in idx], [hypotheses[i] for i in idx], padding=True,
                                   truncation="only_first", max_length=self.max_length,
                                   return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                p = self.model(**batch).logits.float().softmax(-1)[:, self.entail_index].tolist()
            for i, value in zip(idx, p):
                probs[i] = value
        return probs

    def score(self, text_pairs):
        """One meaning score per (a, b) pair."""
        return two_way_entailment(text_pairs, self.entail)

    def close(self):
        """Free the GPU memory before the next big model is loaded."""
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
