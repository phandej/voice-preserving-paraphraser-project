# Voice-preserving paraphraser

Rewrite a plain draft in **your own writing style** without changing its facts.

A small open model (Qwen2.5-1.5B) learns one author's style from about 250 examples made from their own
writing. The examples are made by running the process backwards: a larger model rewrites each of the author's
passages in plain English, and the small model learns to turn the plain version back into the original.
Checks on facts (numbers, citations, acronyms) and meaning are built into every step. Everything runs on a free
Google Colab T4 GPU.

```
my passage ──► Qwen2.5-7B "make it plain" ──► plain version ──► Qwen2.5-1.5B + LoRA ──► my passage
                                                 (input)            (trained)          (answer)
```

## Results

On 17 passages from 2 documents the model never saw (second run; details and the first run in
[docs/RESULTS.md](docs/RESULTS.md)):

| System | Sounds like me | Same meaning | Kept all facts | Copied input |
|---|---|---|---|---|
| My own writing (reference) | 0.54 | — | — | 0.65 |
| Untrained model, given examples | 0.34 | 0.69 | 5 of 17 | 0.47 |
| Steering (no training) | 0.29 | 0.92 | 14 of 17 | 0.89 |
| Fine-tuned | 0.57 | 0.88 | 11 of 17 | 0.60 |
| **Fine-tuned + preference-tuned** | **0.53** | **0.92** | **16 of 17** | **0.75** |

- **Style reaches the author's own level** (−0.01 [−0.11, 0.09]), and clearly beats prompting (+0.18 [0.01, 0.34]) and steering (+0.24 [0.14, 0.34]).
- **Preference tuning with fact checks made it more careful**: facts kept went from 11 to 16 of 17 (+0.29 [0.12, 0.53]), at the cost of copying more of the input.
- **Not ready to use unchecked**: one rewrite still turns "1.5 years" into "one year", some merged sentences change what is claimed, and plural nouns sometimes become singular.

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

## How it works

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m paraphraser.step1_make_pairs` | A 7B model writes plain versions of your passages; a pair is kept only if facts and meaning are unchanged and it is really reworded |
| 2 | `python -m paraphraser.step2_finetune` | Fine-tuning (SFT): plain in, your text out; keeps the best epoch |
| 3 | `python -m paraphraser.step3_preference` | Preference tuning (DPO): drafts that change a fact score −1, the rest are ranked by style |
| 4 | `python -m paraphraser.step4_steering` | A baseline with no training, for comparison |
| 5 | `python -m paraphraser.step5_evaluate` | The final test on held-out documents |
| – | `python -m paraphraser.clean_subset` | Step 5 results on the test passages whose plain input passes the training-pair checks (CPU only) |
| – | `python -m paraphraser.analyze` | Charts and findings (CPU only) |
| – | `python -m paraphraser.rewrite --text "..."` | Rewrite your own draft |

Each step saves its results in `runs/main/` and skips work already done. Settings are in `config.json`; change
one for a single run with `--set`, e.g. `--set finetune.epochs=1`. More in [docs/METHOD.md](docs/METHOD.md).

### The facts check was checked by hand

After step 1, all 61 pairs the facts check rejected were reviewed by hand. 19 were false alarms (for example
"4 percent" vs "4%", or "CAR-T" vs "CAR T"); each cause became a rule in `paraphraser/facts.py` with a test.
Step 1 lists every rejected pair in `facts_to_review.csv` so you can do the same review, and a pair you mark as
a false alarm in `facts_hand_labels.csv` counts as passing. See [docs/RESULTS.md](docs/RESULTS.md#checking-the-facts-check-by-hand).

## Run it

**On Google Colab (recommended).** Open a notebook in Colab with a T4 GPU. Its first cell clones this repository
into `MyDrive/voice-paraphraser` (set your GitHub username in that cell), and the rest call the commands above.
Your data goes in `MyDrive/voice-paraphraser/data/`.

- [`notebooks/voice_paraphraser_colab.ipynb`](notebooks/voice_paraphraser_colab.ipynb): the whole pipeline, steps 1–5 and the analysis.
- [`notebooks/step5_evaluate_colab.ipynb`](notebooks/step5_evaluate_colab.ipynb): only the final test and the clean-passage results, for a run that is already trained.

**On your own machine** (a GPU with 16 GB or more):

```bash
pip install -r requirements.txt
python -m pytest -q
python -m paraphraser.step1_make_pairs
```

## Your data

Your writing never goes into the repository: `data/*.jsonl`, `raw_text/`, `runs/` and
`prepare_data/sources.json` are all in `.gitignore`.

- [data/README.md](data/README.md) describes the data format.
- `prepare_data/extract.py` pulls the text out of your PDF and Word files.
- `prepare_data/clean.py` turns that text into de-identified passages. Copy `prepare_data/sources.example.json`
  to `prepare_data/sources.json` and list your documents, plus the names and ID patterns to remove.

## Project layout

```
config.json                 all settings
paraphraser/
  config.py data.py         settings, file reading and writing
  prompts.py text.py        prompts and small text helpers
  facts.py                  the facts check (numbers, citations, acronyms)
  meaning.py                the meaning check (sentence-level entailment)
  style.py                  the two style checkers
  stats.py                  bootstrap 95% intervals
  models.py systems.py      loading models, generating, training helpers
  step1_make_pairs.py … step5_evaluate.py
  clean_subset.py           step 5 results on the clean test passages
  analyze.py rewrite.py
tests/test_checks.py        tests that need no GPU
notebooks/                  Colab notebooks that call the commands above
prepare_data/               turning your documents into data/
docs/                       method and results
```

## Main references

Krishna et al. (2020), STRAP; Hu et al. (2022), LoRA; Rafailov et al. (2023), DPO; Laban et al. (2022), SummaC;
Qwen Team (2024), Qwen2.5. Full list in [docs/METHOD.md](docs/METHOD.md#references).
