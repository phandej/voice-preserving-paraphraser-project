"""Tests for everything that runs without a GPU. Run with:  python -m pytest -q"""
import json

import pytest

from paraphraser.analyze import binomial_p, kind_of_change, plural_slips
from paraphraser.clean_subset import input_problems, split_passages
from paraphraser.config import Run, load_config
from paraphraser.data import keep_fraction, usable_pairs
from paraphraser.facts import extract_facts, facts_match
from paraphraser.meaning import two_way_entailment, windows
from paraphraser.prompts import clean_output
from paraphraser.stats import bootstrap_ci, paired_ci
from paraphraser.step1_make_pairs import apply_hand_labels, check_pair, read_hand_labels
from paraphraser.step3_preference import preference_pairs, reward
from paraphraser.style import StyleScorer, writing_habits
from paraphraser.text import copy_ratio, split_sentences

TEXT = ("Chronic Myeloid Leukemia (CML) accounts for 15% to 20% of adult leukemias, with an incidence of "
        "1 to 2 cases per 100,000 adults (Leak et al., 2023). RT-RPA detects BCR-ABL1 within 30 minutes [4].")


# ---------------------------------------------------------------- facts: what counts as a fact

def test_extract_facts():
    f = extract_facts(TEXT)
    assert {"15", "20", "1", "2", "100000", "2023", "30"} <= f["numbers"]
    assert f["citations"] == {"Leak 2023", "[4]"}
    assert {"CML", "RT", "RPA", "BCR", "ABL1"} <= f["acronyms"]
    assert "Chronic" not in f["acronyms"]


def test_same_facts_in_new_words_pass():
    rewrite = ("RT-RPA finds BCR-ABL1 in 30 minutes [4]. CML causes 15% to 20% of adult leukemias, at "
               "1 to 2 cases per 100000 adults (Leak et al., 2023).")
    assert facts_match(TEXT, rewrite)["ok"]


# ---------------------------------------------------------------- facts: real changes are still caught

@pytest.mark.parametrize("rewrite, lost, added", [
    (TEXT.replace("15%", "16%"), ["15"], ["16"]),                       # changed number
    (TEXT.replace(" within 30 minutes", ""), ["30"], []),               # dropped number
    (TEXT.replace("2023", "2022"), ["2023", "Leak 2023"], ["2022", "Leak 2022"]),  # changed citation year
    (TEXT.replace(" [4]", ""), ["[4]"], []),                            # dropped citation
    (TEXT.replace("(CML)", "(CMML)"), ["CML"], ["CMML"]),               # changed acronym
    (TEXT + " Results improved by 32%.", [], ["32"]),                   # added number
])
def test_real_changes_are_caught(rewrite, lost, added):
    result = facts_match(TEXT, rewrite)
    assert not result["ok"]
    assert set(lost) <= set(result["missing"]) and set(added) <= set(result["extra"])


def test_one_is_not_accepted_for_1():
    # "one" is also a pronoun, so "1" -> "one" must still count as a change
    assert not facts_match("Use 1 sample.", "Use one sample.")["ok"]


def test_percent_to_decimal_is_still_a_change():
    assert not facts_match("It explains 15% of the variance.", "It explains r = 0.15.")["ok"]


# ---------------------------------------------------------------- facts: false alarms from the hand review

@pytest.mark.parametrize("source, rewrite", [
    ("The school must hire 4 percent more teachers.", "The school must hire 4% more teachers."),
    ("GC content ranged from 16.7–72.7%.", "GC content ranged from 16.7% to 72.7%."),
    ("Rates went from 0 to 9.1% of cases.", "Rates went from zero to 9.1% of cases."),
    ("Mismatches in the PAM-proximal region matter.", "Mismatches in the region next to the PAM matter."),
    ("Persistence of CAR-T cells was poor.", "Persistence of CAR T cells was poor."),
    ("A qPCR-like approach is impossible.", "An approach similar to qPCR is impossible."),
    ("The structure is given in SMILE format.", "The structures are given in SMILES format."),
    ("Outcomes were mapped to each PLO.", "Outcomes were mapped to the PLOs."),
    ("The Biomedical Admissions Test (BMAT) was used.", "The BioMedical Admissions Test (BMAT) was used."),
    ("It covers the matrix. 6 The data are collected weekly.", "It covers the matrix. The data are collected weekly."),
    ("Methods fall into groups: 1) supervised and 2.) unsupervised.", "Methods fall into groups: supervised and unsupervised."),
    ("People aged nearly seventy joined.", "People aged nearly 70 joined."),
])
def test_false_alarms_found_in_hand_review_now_pass(source, rewrite):
    assert facts_match(source, rewrite)["ok"], facts_match(source, rewrite)


# ---------------------------------------------------------------- the three pair checks and hand labels

def test_check_pair():
    settings = {"min_meaning": 0.7, "max_copy_ratio": 0.9}
    good = check_pair(TEXT, TEXT.replace("accounts for", "makes up"), 0.95, settings)
    assert good["facts_ok"] and not good["usable"]           # facts fine, but almost a copy
    rewritten = ("RT-RPA finds BCR-ABL1 in 30 minutes [4]. CML causes 15% to 20% of adult leukemias, at "
                 "1 to 2 cases per 100000 adults (Leak et al., 2023).")
    assert check_pair(TEXT, rewritten, 0.95, settings)["usable"]
    assert not check_pair(TEXT, rewritten, 0.50, settings)["usable"]   # meaning too low


def test_hand_labels(tmp_path):
    path = tmp_path / "facts_hand_labels.csv"
    path.write_text("id,variant,label\nA-001,0,false alarm\nA-002,0,real\n", encoding="utf-8")
    labels = read_hand_labels(path)
    settings = {"min_meaning": 0.7, "max_copy_ratio": 0.9}
    pairs = [{"id": "A-001", "variant": 0, "facts_ok": False, "meaning": 0.9, "copy_ratio": 0.5, "usable": False},
             {"id": "A-002", "variant": 0, "facts_ok": False, "meaning": 0.9, "copy_ratio": 0.5, "usable": False}]
    apply_hand_labels(pairs, labels, settings)
    assert pairs[0]["usable"] and pairs[0]["facts_hand_label"] == "false alarm"
    assert not pairs[1]["usable"]


# ---------------------------------------------------------------- meaning

def test_windows():
    assert windows(["a", "b", "c"]) == ["a", "b", "c", "a b", "b c"]


def test_two_way_entailment_catches_dropped_and_added_sentences():
    # stand-in for the NLI model: a premise "entails" a hypothesis if it contains all its words
    words = lambda t: set(t.lower().replace(".", "").split())
    entail = lambda premises, hypotheses: [float(words(h) <= words(p)) for p, h in zip(premises, hypotheses)]
    a = "The cat sat. The dog ran. The bird sang."
    assert two_way_entailment([(a, a)], entail)[0] == 1.0
    dropped = two_way_entailment([(a, "The cat sat. The dog ran.")], entail)[0]
    added = two_way_entailment([(a, a + " The fish swam.")], entail)[0]
    assert 0.5 < dropped < 1.0 and 0.5 < added < 1.0


# ---------------------------------------------------------------- rewards and preference pairs

def test_reward_gates_before_style():
    assert reward(TEXT.replace("15%", "16%"), TEXT, 0.95, 0.99, 0.7) == (-1.0, "changed a fact")
    assert reward(TEXT, TEXT, 0.5, 0.99, 0.7) == (-1.0, "changed the meaning")
    assert reward(TEXT, TEXT, 0.95, 0.8, 0.7) == (0.8, "passed")


def test_preference_pairs():
    passage = {"id": "x", "plain": "p", "original": "mine",
               "drafts": [{"text": "good", "reward": 0.8}, {"text": "bad", "reward": -1.0}, {"text": "ok", "reward": 0.5}]}
    pairs = preference_pairs([passage], min_gap=0.15, use_my_text=True)
    assert [(p["better"], p["worse"], p["kind"]) for p in pairs] == [
        ("good", "bad", "best vs worst"), ("mine", "bad", "mine vs worst")]
    assert len(preference_pairs([passage], 0.15, use_my_text=False)) == 1
    close = {**passage, "drafts": [{"text": "a", "reward": 0.6}, {"text": "b", "reward": 0.55}]}
    assert [p["kind"] for p in preference_pairs([close], 0.15, True)] == ["mine vs worst"]


# ---------------------------------------------------------------- style

def test_style_scorer_learns_a_simple_style():
    mine = [f"Moreover, the cohort {i} exhibited markedly heterogeneous outcomes; nevertheless, trends persisted."
            for i in range(20)]
    plain = [f"Also, group {i} had very different results, but the trends stayed the same." for i in range(20)]
    for kind in ("char", "words"):
        checker = StyleScorer(kind).fit(mine, plain)
        p_mine, p_plain = checker.sounds_like_me(["Moreover, the cohort exhibited markedly heterogeneous outcomes.",
                                                  "Also, the group had very different results."])
        assert p_mine > 0.5 > p_plain
    ids = [str(i) for i in range(20)]
    assert StyleScorer("words").accuracy(mine, plain, ids, ids) > 0.9


def test_writing_habits():
    h = writing_habits("One sentence here. Another one — with a dash, and a comma.")
    assert h["words_per_sentence"] == 5.5 and h["dashes_per_sentence"] == 0.5  # 3 and 8 words


# ---------------------------------------------------------------- small helpers

def test_split_sentences_keeps_et_al():
    assert split_sentences("Shown by Smith et al. In 2020 it grew. Then it fell.") == [
        "Shown by Smith et al. In 2020 it grew.", "Then it fell."]


def test_copy_ratio_and_clean_output():
    assert copy_ratio("a b c", "a b c") == 1.0 and copy_ratio("a b c", "x y z") == 0.0
    assert clean_output('Here is the rewritten passage:\n\n"Text."') == "Text."


def test_bootstrap():
    mean, low, high = bootstrap_ci([1, 2, 3, 4, 5])
    assert mean == 3 and low < 3 < high
    assert paired_ci([2, 3, 4], [1, 2, 3])[1:] == (1.0, 1.0)


def test_config_overrides(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"out_dir": "runs/a", "finetune": {"epochs": 3}}))
    cfg = load_config(path, ["finetune.epochs=1", "out_dir=" + str(tmp_path / "b"), "preference.enabled=false"])
    assert cfg["finetune"]["epochs"] == 1 and cfg["preference"]["enabled"] is False
    assert Run(cfg).pairs == tmp_path / "b" / "pairs.jsonl"


def test_pair_selection():
    pairs = [{"id": i, "split": "train", "variant": v, "usable": True} for i in "abcd" for v in (0, 1)]
    assert len(usable_pairs(pairs, "train", one_per_passage=True)) == 4
    half = keep_fraction(pairs, 0.5, seed=1)
    assert len(half) == 4 and all(sum(p["id"] == q["id"] for q in half) == 2 for p in half)


def test_analysis_helpers():
    assert kind_of_change(["15", "36"], ["0.15", "0.36"]).startswith("same digits")
    assert kind_of_change(["UK"], []) == "dropped" and kind_of_change([], ["IRB"]) == "added"
    assert kind_of_change(["32"], ["23"]) == "changed"
    assert plural_slips("Grades and policies.", "Grades and policies.", "Grade and policy.") == [
        ("grades", "grade"), ("policies", "policy")]
    assert binomial_p(6, 12) == 1.0 and binomial_p(12, 12) < 0.001


def test_clean_subset():
    settings = {"min_meaning": 0.70, "max_copy_ratio": 0.90}
    ok = {"facts_ok": 1.0, "facts_missing": [], "facts_extra": [], "copy": 0.6}
    assert input_problems(ok, {"meaning": 0.9}, settings) == []
    lost = dict(ok, facts_ok=0.0, facts_extra=["0.39"])
    assert input_problems(lost, {"meaning": 0.9}, settings) == ["facts differ: 0.39"]
    assert input_problems(dict(ok, copy=0.95), {"meaning": 0.5}, settings) == ["meaning 0.50", "almost a copy (0.95)"]
    rows = [{"system": "original", "id": "a", **ok}, {"system": "plain", "id": "a", "meaning": 0.9},
            {"system": "original", "id": "b", **lost}, {"system": "plain", "id": "b", "meaning": 0.9}]
    clean, excluded = split_passages(rows, settings)
    assert clean == ["a"] and list(excluded) == ["b"]
