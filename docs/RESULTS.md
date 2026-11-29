# Results

Test set: 17 passages from 2 documents never used in training. Scores are means with 95% bootstrap intervals;
style is style checker B (0–1, higher = sounds more like me), which tells my writing from plain text correctly
72% of the time on unseen passages. "Kept all facts" and "Copied input" compare each output with the plain input
it was given.

Two runs so far. The **second run** (the current code) is the main result. The first run used the earlier code:
fine-tuning ran all 3 epochs, and the facts check didn't yet have the rules from the hand review.

## Second run

| System | Sounds like me | Same meaning | Kept all facts | Copied input |
|---|---|---|---|---|
| My own writing (reference) | 0.54 [0.41, 0.66] | — | — | 0.65 |
| Plain input (reference) | 0.30 [0.23, 0.38] | 0.93 [0.90, 0.96] | 17 of 17 | 1.00 |
| Untrained, just asked | 0.25 [0.18, 0.32] | 0.76 [0.69, 0.84] | 5 of 17 | 0.52 |
| Untrained, with examples | 0.34 [0.23, 0.46] | 0.69 [0.59, 0.78] | 5 of 17 | 0.47 |
| Steering | 0.29 [0.21, 0.37] | 0.92 [0.88, 0.95] | 14 of 17 | 0.89 |
| After step 2 (fine-tuning) | 0.57 [0.46, 0.68] | 0.88 [0.83, 0.92] | 11 of 17 | 0.60 |
| **After step 3 (final model)** | **0.53 [0.41, 0.64]** | **0.92 [0.89, 0.95]** | **16 of 17** | **0.75** |

Paired differences for the final model, on the same passages. If an interval excludes 0, the difference is real.

| Compared with | Δ sounds like me | Δ meaning | Δ kept all facts |
|---|---|---|---|
| My own writing | −0.01 [−0.11, 0.09] | — | — |
| Plain input | +0.23 [0.12, 0.35] | −0.01 [−0.03, 0.01] | −0.06 [−0.18, 0.00] |
| Untrained, with examples | +0.18 [0.01, 0.34] | +0.23 [0.14, 0.33] | +0.65 [0.41, 0.88] |
| Steering | +0.24 [0.14, 0.34] | +0.00 [−0.02, 0.03] | +0.12 [0.00, 0.29] |
| After step 2 (fine-tuning) | −0.05 [−0.11, 0.03] | +0.04 [0.00, 0.09] | +0.29 [0.12, 0.53] |

### Training

| | Second run | First run |
|---|---|---|
| Training pairs (train / validation) | 267 / 27 | 254 / 23 |
| Fine-tuning: validation loss after epochs 1, 2, 3 | **0.976**, 1.018, 1.094 | 0.966, …, 1.096 |
| Fine-tuning: epoch kept | 1 (lowest validation loss) | 3 (the last) |
| Preference tuning: drafts that passed / changed a fact / changed the meaning | 34% / 41% / 25% of 552 | 61% / 27% / 12% of 524 |
| Preference pairs: best vs worst, mine vs worst | 93, 138 | — |
| Preference tuning: share of training pairs where the model prefers the better text | 0.50 → 0.95 | — |
| Steering: strength chosen (tried 0.02, 0.05, 0.1) | 0.1, at layer 14 | — |

### What this shows

1. **Style reaches my level, and only training gets there.** The final model shows no clear difference from
   my own writing (−0.01 [−0.11, 0.09]; 17 passages can't prove they are the same) and clearly beats prompting with examples (+0.18) and steering (+0.24).
2. **Facts: 16 of 17 passages, up from 12 in the first run.** Preference tuning added 5 passages on top of
   fine-tuning (+0.29 [0.12, 0.53]), and the final model is no different from simply returning the plain input
   (−0.06 [−0.18, 0.00]) while sounding much more like me (+0.23).
3. **Keeping the best epoch helped twice.** Validation loss was lowest after epoch 1 and rose after that while
   training loss fell to 0.45: more epochs only memorised. The epoch-1 model kept facts in 11 of 17 passages
   (first run 9 of 17). Its drafts in preference tuning also failed the checks more often (66% vs 39%). The likely
   reason: the over-trained model of the first run had memorised the training passages, so its practice drafts
   were near-copies that rarely failed. Realistic mistakes gave preference tuning more to learn from.
4. **The price is more copying.** The final model copies 75% of its input (first run 62%; my own rewrites 65%).
   It has partly learned that staying close to the input is safe. Its style fell slightly (0.57 → 0.53 after
   preference tuning), but that is within noise (−0.05 [−0.11, 0.03]).
5. **The one remaining fact failure is the base model's habit.** "1.5 years later" became "one year later".
   Fine-tuning, the final model and steering all made the same change, so it comes from Qwen2.5 itself, not from
   the training.
6. **Fewer plural slips.** Possible plural → singular slips: 34 after fine-tuning and 26 after preference tuning
   (first run 55 and 68; 0 in my writing and the plain inputs).
7. **Sentence building is still not learned.** Words per sentence: me 26.1, plain 22.5, final model 23.9.
   Dashes per sentence: me 0.11, final model 0.05.

### Fact failures, one by one

| Passage | After fine-tuning | After preference tuning |
|---|---|---|
| Document A, passage 1 | added "GPA" | ✓ |
| Document A, passage 5 | dropped "in the UK" | ✓ |
| Document A, passage 6 | added a year that isn't in the input ("around 2000") | ✓ |
| Document A, passage 7 | "1.5 years" → "one year" | "1.5 years" → "one year" |
| Document A, passage 8 | added "GPA" | ✓ |
| Document B, passage 1 | dropped an acronym ("AC") | ✓ |

## First run

| System | Sounds like me | Same meaning | Kept all facts | Copied input |
|---|---|---|---|---|
| Untrained, just asked | 0.22 | 0.76 | 5 of 17 | 0.52 |
| Untrained, with examples | 0.33 | 0.69 | 5 of 17 | 0.47 |
| Steering | 0.28 | 0.91 | 15 of 17 | 0.89 |
| After step 2 (fine-tuning, 3 epochs) | 0.56 | 0.87 | 9 of 17 | 0.53 |
| After step 3 (final model) | 0.56 | 0.92 | 12 of 17 | 0.62 |

The final model's 5 failures were all real: two wrong numbers ("15% of variance" became "r = 0.15"; "1.5 years"
became "one year"), one dropped detail ("in the UK"), one labelling error (two hypotheses both called "H2") and
one added sentence (ethics approval).

The untrained rewrites of the first run were reused in the second run and scored again, which is why their
facts results are the same. Their style scores differ slightly because style checker B was retrained on the
larger set of usable pairs.

## Checking the facts check by hand

After step 1 generated the 347 plain versions, the facts check rejected 61 pairs. Every one was reviewed by
hand against the original passage. 19 were **false alarms**, where the fact was really still there:

| Cause of the false alarm | Example | Pairs |
|---|---|---|
| A hyphenated term counted as a whole | "PAM-proximal" → "next to the PAM"; "CAR-T" → "CAR T"; "qPCR-like" → "similar to qPCR" | 7 |
| "%" written as a word or carried across a range | "4 percent" → "4%"; "16.7–72.7%" → "16.7% to 72.7%" | 6 |
| List, footnote or ¶ numbers left over from PDF extraction | "…the matrix. 6 The data…" | 4 |
| A number written as a word | "seventy" → "70" | 1 |
| A capitalised word read as an acronym | "Biomedical" → "BioMedical" | 1 |

Each cause became a rule in `paraphraser/facts.py`, with a test in `tests/test_checks.py`. The new rules
clear all 19 and flag no new pair; all 5 real failures of the first run's final model are still caught. Usable
pairs: train 254 → 267 of 298, validation 23 → 27 of 32. The second run trained on these.

The 42 pairs still rejected are real changes (e.g. "POCT" → "POC", the citation year "2022" → "22", a dropped
"[2]") or cases the rules can't decide safely (an acronym spelled out in full, numbers garbled in the source
PDF). Step 1 lists every rejected pair in `facts_to_review.csv`; a pair you mark as a false alarm in
`facts_hand_labels.csv` counts as passing the facts check from then on.

## Example output

One neutral paragraph, not from the author's writing, rewritten by three systems (one run on a Colab CPU, greedy
decoding). It illustrates the behaviour; it is not part of the evaluation.

**Plain input**

> Antimicrobial resistance (AMR) happens when bacteria change so that the medicines used to treat them stop
> working. In 2019, about 1.27 million deaths were directly caused by drug-resistant bacterial infections
> (Murray et al., 2022). Many hospitals now use antimicrobial stewardship programs to reduce the use of
> antibiotics that are not needed. These programs can also lower costs, but they need trained staff and good
> laboratory data.

**Untrained Qwen2.5-1.5B (zero-shot)**: facts check failed, lost "AMR"; word overlap with the input 0.19

> Infections caused by resistant bacteria have become a major threat globally. According to Murray et al.
> (2022), approximately 1.27 million people died from these infections in 2019 alone. To combat this issue,
> many healthcare facilities implement antimicrobial stewardship programs. These initiatives aim to minimize
> unnecessary antibiotic usage while ensuring patients receive appropriate treatment. While such programs help
> control costs, their success depends on well-trained personnel and accurate laboratory data.

**Fine-tuned (SFT)**: facts check passed; word overlap 0.30

> Antimicrobial resistance (AMR) is a phenomenon where bacteria evolve such that the drugs we use to cure them
> become ineffective. According to Murray et al. (2022), there were 1.27 million people who died from
> drug-resistant bacterial infection in 2019 alone. Now, many hospitals have implemented antimicrobial stewardship
> programs to decrease unnecessary antibiotic usage. This approach reduces healthcare expenses while requiring
> well-trained personnel and robust laboratory information systems.

**Final model (SFT + DPO)**: facts check passed; word overlap 0.48

> Antimicrobial resistance (AMR) is a phenomenon where bacteria evolve such that the drugs used for treatment
> no longer work. In 2019, approximately 1.27 million people died from drug-resistant bacterial infection
> (Murray et al., 2022). Now, many hospitals have implemented antimicrobial stewardship programs to decrease
> unnecessary antibiotic usage. This program can also reduce cost, but it requires trained personnel and good
> laboratory data.

**A passed facts check is not proof of the same meaning.** It compares numbers, citations and acronyms only. Here:

- Every system weakened "deaths were directly caused by" to "people died from".
- The untrained model dropped the definition of AMR and added a claim ("while ensuring patients receive appropriate
  treatment").
- SFT dropped "about", turned "can also lower costs" into "reduces healthcare expenses", and changed "laboratory
  data" to "laboratory information systems".
- Both trained models wrote "infection" for "infections". The final model stays closer to the input than SFT, but also
  wrote "this program" for "these programs".

Read every rewrite against its source before using it.

## Limitations

- **Small test:** 17 passages from 2 documents, mostly one genre, so intervals are wide.
- **The checks miss some meaning changes.** In one final-model output, two sentences were merged so that a
  research aim was presented as an example of program outcomes, and an institution's name appeared twice in a
  row. All facts were still there and meaning scored 0.90, so both checks passed it. Outputs still need a
  human read.
- **The facts check sees changed digits, not changed meaning:** "15%" → "r = 0.15" is caught only because the
  digits differ.
- **The test inputs are not perfect plain versions.** In 6 of the 17 test passages the 7B model's plain version
  already dropped or added a fact compared with my original (for example two correlation values dropped, or
  reference years added). The systems are scored against the plain input they were given, which matches real
  use.
- **The steering baseline may be under-tuned.** It chose the largest strength it was offered (0.1), and its
  reward was still rising (−0.07, 0.13, 0.22 for 0.02, 0.05, 0.1). Larger strengths are worth trying.
- **Style checker B is right 72% of the time on unseen passages.** The blind human test (12 pairs in
  `human_test_sheet.csv`) has not been done yet.
