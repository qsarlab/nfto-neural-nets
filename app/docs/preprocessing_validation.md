# Preprocessing sensitivity analysis (exploratory)

> **Status: exploratory sensitivity analysis. Not the production configuration.**
>
> This document records how the segmentation output responds to the choice of
> intensity conversion, measured on the AFC and AFD test sets. It is kept for the
> record and for anyone repeating the experiment on their own data.
>
> The validated production configuration is `legacy_8bit`, and the results that
> justify it are in the **Model performance** section of
> [`../README.md`](../README.md). Nothing in this document changes that default.

---

## What was measured

The analysis used the **AFC and AFD test sets together**: 100 slices with
hand-drawn masks, 50 from each charge state, in the repository's top-level
[`data/`](../../data/) folder. Pooled this way, the `legacy_8bit` row matches the
per-set AFC and AFD results in the README (mean IoU 0.866 = average of 87.50 % and
85.70 %; worst 0.763 = the AFD minimum). The default, `legacy_8bit`, is the
conversion the weights were trained with (see the model contract in
`batseg/config.py`).

Every slice was scored against every intensity-conversion mode at the default
threshold of 0.50, holding the weights fixed — 400 forward passes in total.
Reproduce the table with

```bash
python scripts/validate.py --data-root ../data --stacks afc afd --limit 50
```

(re-run on 26 October 2026: identical to three decimals). Without arguments the
script scores the 20-pair demonstration subset in
[`../sample_data/`](../sample_data/), which shows the same qualitative ordering
but different values; do not quote those as validation results.

## Results

| Intensity conversion | Dice | Mean IoU | Median IoU | Worst IoU |
| --- | --- | --- | --- | --- |
| **Legacy 8-bit** (production default) | 0.927 | 0.866 | 0.867 | **0.763** |
| Full-range min–max | **0.936** | **0.882** | **0.915** | 0.635 |
| Percentile window (0.1–99.9) | 0.927 | 0.867 | 0.895 | 0.605 |
| CLAHE | 0.847 | 0.736 | 0.746 | 0.545 |

Paired comparison, min–max against the legacy conversion:

| Statistic | Value |
| --- | --- |
| Mean IoU difference | +0.0157 |
| Median IoU difference | +0.0424 |
| Wins | 68 / 100 slices |
| Sign test | *p* = 4.1 × 10⁻⁴ (significant) |
| Wilcoxon signed-rank | *p* = 2.3 × 10⁻² (significant) |
| Paired *t*-test | *p* = 0.097 (**not** significant) |
| Worst regression | −0.2305 IoU |
| Best gain | +0.1653 IoU |

Per charge state:

| Charge state | Legacy 8-bit | Min–max | Δ |
| --- | --- | --- | --- |
| Charge 4.5 V | 0.8750 | 0.8843 | +0.0093 |
| Discharge 1.6 V | 0.8570 | 0.8791 | +0.0222 |

## Interpretation

The fixed-weights comparison provides evidence about sensitivity to input
conversion on this particular dataset, but it is not sufficient on its own to
replace the model-matched legacy preprocessing as the production default.
Min–max showed a small improvement in mean and median IoU on the 100-slice
comparison, but poorer worst-case robustness and has not been validated broadly
enough as the default pipeline.

Specifically:

- The **mean** IoU difference is only +0.016 and the paired *t*-test does not
  reach significance. Min–max wins on two thirds of slices — usually, not
  overwhelmingly.
- Min–max is the **least robust** mode in the tail. A single extreme voxel
  rescales the whole slice; on a few slices that costs up to 0.23 IoU, and its
  worst case (0.635) sits well below the legacy conversion's (0.763). The
  source-intensity histogram panel on the Segmentation tab exists to make that
  visible.
- **CLAHE is decisively worse on this data** (−0.13 IoU, better on 2 slices out
  of 100). It is kept only for stacks whose contrast genuinely varies across the
  field.
- A separate training run using 16-bit-aware preprocessing did not improve on
  the current weights and slightly reduced the evaluation metrics.

## Correction to an earlier figure

An interim result reported during this work claimed min–max was worth **+0.089
IoU** over the legacy behaviour. That figure came from an **8-slice subsample**
and did not survive the full 100-slice run: the real mean effect is +0.016 IoU,
and it is not significant by a paired *t*-test.

The reason is worth keeping. On this data the between-slice variance is
comparable to the between-mode variance, so small samples are not informative —
a 4-slice subsample ranked the legacy conversion **first**. If you repeat this
measurement on your own data, use the whole stack.

The full correction history, including why the default was returned to
`legacy_8bit`, is in [`../CHANGES.txt`](../CHANGES.txt), sections 3.7 and 7.
