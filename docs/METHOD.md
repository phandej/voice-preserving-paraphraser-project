# How it works

## The idea

There is no dataset of "plain text paired with my version of it", so it is made by running the process
backwards: a larger model removes my style from each of my passages, and a small model learns to put it back.
This is the inverse-paraphrasing idea of STRAP (Krishna et al., 2020).

```
my passage ──► Qwen2.5-7B "make it plain" ──► plain version ──► Qwen2.5-1.5B + LoRA ──► my passage
                                                 (input)            (trained)          (answer)
```

## The parts

| Part | What it is | What it does |
|---|---|---|
| Learner | Qwen2.5-1.5B-Instruct | Learns my style through two small LoRA add-ons (rank 16, ≈1.2% of the weights); the model itself never changes |
| Neutraliser | Qwen2.5-7B-Instruct, 4-bit | Writes the plain versions (step 1 only) |
| Facts check | Rules (`facts.py`) | Every number, citation and acronym kept, none added |
| Meaning check | DeBERTa-v3 NLI cross-encoder (`meaning.py`) | Two-way, sentence-level entailment, 0–1 |
| Style checker A | Character n-gram classifier (`style.py`) | How much a text sounds like me; the reward in step 3 |
| Style checker B | Word n-grams + writing habits (`style.py`) | The same question, used only in the final test |

Two different style checkers are used so the model is never graded by the checker it was trained to please.

## The steps

| Step | File | What happens | Time on a free T4 |
|---|---|---|---|
| 1 | `step1_make_pairs.py` | The neutraliser writes plain versions (two per training passage). A pair is kept only if it keeps every fact, keeps the meaning (score ≥ 0.70) and is really reworded (overlap ≤ 0.90) | 45–70 min |
| 2 | `step2_finetune.py` | Fine-tuning (SFT): plain version in, my passage out. The loss counts only the answer. The best epoch on the validation passages is kept | ≈10–30 min |
| 3 | `step3_preference.py` | Preference tuning (DPO): 4 drafts per passage are scored (−1 if a fact or the meaning changes, else style checker A), then a second add-on learns to prefer the better draft of each pair; my real text is also used as a winner | ≈75 min |
| 4 | `step4_steering.py` | Baseline with no training: add a "style direction" to the untrained model's hidden states | ≈10 min |
| 5 | `step5_evaluate.py` | Every system rewrites the 17 test passages; style (checker B), meaning and facts are scored, with 95% bootstrap intervals | ≈30 min |
| – | `analyze.py` | Charts, fact failures, writing habits, training curves, examples (CPU only) | seconds |

The DPO loss is `−log σ(β · margin) + 0.1 × NLL(better text)`, where the margin is how much more the new
model prefers the better text than the step-2 model does (β = 0.1). The step-2 model is the reference simply by
switching the new add-on off, so no second copy of the model is needed in GPU memory.

## Why the checks are hard gates

In technical writing, one changed number or citation is a serious error however good the style is. So a
rewrite that fails the facts or meaning check is rejected when the training pairs are made, scores −1 as a
preference-tuning reward, and is counted as a failure in the final test.

## References

- Krishna, K., Wieting, J., & Iyyer, M. (2020). Reformulating unsupervised style transfer as paraphrase generation. *EMNLP 2020*.
- Qwen Team. (2024). Qwen2.5 technical report. *arXiv:2412.15115*.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS 36*.
- Rafailov, R., et al. (2023). Direct preference optimization: Your language model is secretly a reward model. *NeurIPS 36*.
- Pang, R. Y., et al. (2024). Iterative reasoning preference optimization. *NeurIPS 37*.
- He, P., Gao, J., & Chen, W. (2023). DeBERTaV3. *ICLR 2023*.
- Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. *TACL 10*.
- Stamatatos, E. (2009). A survey of modern authorship attribution methods. *JASIST 60*(3).
- Turner, A. M., et al. (2023). Activation addition: Steering language models without optimization. *arXiv:2308.10248*.
- Rimsky, N., et al. (2024). Steering Llama 2 via contrastive activation addition. *ACL 2024*.
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
