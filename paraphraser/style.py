"""The style checks: how much does a text sound like me rather than like a plain version? (0 to 1)

Both checkers are logistic-regression classifiers trained on my passages (label 1) against their plain
versions (label 0). Each pair says the same thing, so the classifier has to learn style, not topic.

  Style A ("char"):  2-4 letter pieces of words. Used as the reward when training (step 3).
  Style B ("words"): whole words and word pairs, plus habits such as sentence length, punctuation and
                     function words. Used only in the final test, so the model is never graded by the
                     checker it was trained to please.
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .text import split_sentences

FUNCTION_WORDS = ("the of and to a in is that for it as with on be by this are which from or an at not can "
                  "their these such however also thus therefore moreover furthermore while although "
                  "because since we our i my").split()


def writing_habits(text):
    """Numbers that describe how a text is written, not what it says."""
    sentences = split_sentences(text) or [text]
    words = re.findall(r"[A-Za-z']+", text)
    lower, n_words, n_sent = [w.lower() for w in words], max(1, len(words)), len(sentences)
    lengths = [len(re.findall(r"[A-Za-z']+", s)) for s in sentences]
    habits = {
        "words_per_sentence": np.mean(lengths),
        "sentence_length_spread": np.std(lengths),
        "word_length": np.mean([len(w) for w in words]) if words else 0.0,
        "vocabulary_variety": len(set(lower)) / n_words,
        "commas_per_sentence": text.count(",") / n_sent,
        "semicolons_colons_per_sentence": (text.count(";") + text.count(":")) / n_sent,
        "dashes_per_sentence": (text.count("—") + text.count(" - ")) / n_sent,
        "brackets_per_sentence": text.count("(") / n_sent,
        "ly_words": sum(w.endswith("ly") for w in lower) / n_words,
    }
    habits.update({f"word_{w}": lower.count(w) / n_words for w in FUNCTION_WORDS})
    return habits


class HabitFeatures(BaseEstimator, TransformerMixin):
    def fit(self, texts, labels=None):
        return self

    def transform(self, texts):
        return np.array([list(writing_habits(t).values()) for t in texts], dtype=float)


class StyleScorer:
    def __init__(self, kind="char"):
        self.kind = kind

    def _new_pipeline(self):
        if self.kind == "char":
            features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2)
            strength = 2.0
        else:
            features = FeatureUnion([
                ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                ("habits", Pipeline([("raw", HabitFeatures()), ("scale", StandardScaler())])),
            ])
            strength = 1.0
        return Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=3000, C=strength))])

    def fit(self, mine, plain):
        self.model = self._new_pipeline().fit(list(mine) + list(plain), [1] * len(mine) + [0] * len(plain))
        return self

    def sounds_like_me(self, texts):
        """Probability, for each text, that it is mine rather than plain."""
        return self.model.predict_proba(list(texts))[:, 1].tolist()

    def accuracy(self, mine, plain, mine_ids, plain_ids, folds=5):
        """How often the checker picks the right label on passages it hasn't seen (cross-validation).
        A passage and its plain versions always land in the same fold, so it can't cheat by topic."""
        texts, labels = list(mine) + list(plain), [1] * len(mine) + [0] * len(plain)
        groups = list(mine_ids) + list(plain_ids)
        scores = []
        for train, test in GroupKFold(n_splits=min(folds, len(set(groups)))).split(texts, labels, groups):
            model = self._new_pipeline().fit([texts[i] for i in train], [labels[i] for i in train])
            predicted = model.predict([texts[i] for i in test])
            scores.append(np.mean(predicted == np.array([labels[i] for i in test])))
        return float(np.mean(scores))


def training_texts(pairs, splits=("train",)):
    """My passages (one per id) and all their plain versions, from usable pairs."""
    rows = [p for p in pairs if p["split"] in splits and p["usable"]]
    mine = {p["id"]: p["original"] for p in rows}
    return list(mine.values()), list(mine.keys()), [p["plain"] for p in rows], [p["id"] for p in rows]


def fit_reward_checker(pairs):
    """Style A, trained on the training passages only."""
    mine, _, plain, _ = training_texts(pairs)
    return StyleScorer("char").fit(mine, plain)
