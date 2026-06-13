# Base Model

## Purpose

Measure the frozen `google/gemma-3-1b-it` model before LoRA/GRPO updates. This
is the sanity baseline for all improvement claims.

## Config

- Policy: base model only, no LoRA checkpoint restore.
- Data: GSM8K held-out test split, 64 examples.
- Decoding: greedy.
- Seed/order: `SHUFFLE_SEED=42`.

## Result

| Metric | Value |
| --- | --- |
| Correct | 30/64 |
| Accuracy | 46.88% |
| Format accuracy | 1.56% |

## Reproduce

```bash
cd tpu-2026-main/scripts
python evaluate.py --preset greedy --source kaggle --no-restore --out ../../experiments/base_model/eval_results/base
```
