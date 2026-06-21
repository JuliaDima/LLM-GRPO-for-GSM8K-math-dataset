# Analysis Evidence

This directory separates report claims from plotting code and external dashboards.

| Artifact | Role |
| --- | --- |
| `report_run_summary.csv` | Full-test endpoints, seeds, configurations, and W&B IDs used in the report |
| `wandb_csvs/` | Committed reward/KL/length histories exported from W&B |
| `make_report_figures.py` | Deterministically generates `report/controlled_comparison.png` |
| `fetch_wandb.py` | Refreshes scalar histories through the W&B API |
| `bootstrap_ci.py` | Computes prompt-bootstrap CIs when per-prompt evaluation CSVs are available |
| `degenerate_groups.py` | Measures equal-reward groups from exported min/max reward histories |

## Reproduce the Report Figure

```bash
python analysis/make_report_figures.py
```

The trajectory x-axis is `_step * K`, i.e. sampled completions, so K=2/4/8
runs are compared at the same rollout budget rather than at the same optimizer
step. The diagnostic uses the mean of the final three logged train-KL values,
not a cherry-picked minimum or maximum.

## Refresh Histories

After setting `WANDB_API_KEY`, run:

```bash
python analysis/fetch_wandb.py --project juliadima23-none/tunix \
  --run grpo_k4=grpo-k4 \
  --run grpo_k8=grpo-k8 \
  --run rloo_k8_normalized=rloo-k8-normalized \
  --run grpo_k8_beta_004=grpo-k8-beta-004 \
  --run grpo_k8_beta_012=grpo-k8-beta-012
```

Additional seed/LR display-name mappings follow the same `local=display-name`
format. The committed CSVs are the report's reproducible snapshot; refreshing
W&B later must not silently alter submitted figures.

## Uncertainty

The report uses four independent training seeds for the selected configuration
(mean and sample SD), satisfying the coursework uncertainty requirement without
pretending that prompt-level Bernoulli uncertainty captures training variance.
Future evaluations should retain `evaluate.py --out` per-prompt CSVs, after
which `python analysis/bootstrap_ci.py` provides complementary prompt-bootstrap
intervals.
