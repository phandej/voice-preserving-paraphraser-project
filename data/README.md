# Data

Your writing goes here as three JSON-lines files: `train.jsonl`, `val.jsonl` and `test.jsonl`.
They are not in the repository (see `.gitignore`): they contain your own text.

`prepare_data/clean.py` makes them from your documents. To build them another way, give each line these fields:

```json
{"id": "Essay_A-001", "doc": "Essay_A", "category": "essay", "split": "train", "text": "One passage of 40-260 words ..."}
```

| Field | Meaning |
|---|---|
| `id` | Unique passage id |
| `doc` | Which document it comes from (an anonymous label) |
| `category` | Any label, e.g. essay or research_proposal |
| `split` | `train`, `val` or `test`. Test passages should come from whole documents never used for training |
| `text` | The passage: 40–260 words of your own writing, names and ID numbers removed |

The first run used 182 passages (25,621 words): 149 train, 16 validation, 17 test from 2 held-out documents.
