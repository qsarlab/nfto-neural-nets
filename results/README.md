# Results

Outputs behind every table and figure in the manuscript. The **origin** column
says whether a file comes from the original experiments or was regenerated
from this repository on 26 October 2026, because the original scripts printed
those numbers to the console instead of saving them. How closely the re-run
matches the manuscript is shown in the top-level [README](../README.md#reproduction-check).

Per-slice IoU is computed on the original, unpadded slice: |P ∩ R| / |P ∪ R|
for predicted mask P and reference mask R. In the summaries, values are in
percent.

## `unet/`: U-Net with EfficientNet-B0 encoder

| File | Manuscript | Origin | Produced by |
| --- | --- | --- | --- |
| `learning_curve.csv` | Figure 4 | original run, 17–18 July 2026 | `unet/train_learning_curve.py` |
| `fig4_learning_curve.png` | Figure 4 | original run | `unet/plot_learning_curve.py` |
| `summary.csv` | Table 2 | re-run | `unet/evaluate.py` |
| `{validation,afc,afd}_per_image_iou.csv` | Table 2 | re-run | `unet/evaluate.py` |
| `fig5_validation_best3.png` | Figure 5 | original run, 18 Sept 2026 | `unet/evaluate.py` |
| `fig6_validation_worst3.png` | Figure 6 | original run | `unet/evaluate.py` |
| `{afc,afd}_{best3,worst3}.png` | not in the manuscript | original run | `unet/evaluate.py` |

`learning_curve.csv` has one row per number of training slices *n*: the model
`EfficientNetB0_UNet_<n>_imgs` scored on the 244 validation slices. Unlike
Table 2, the metrics are **pooled over all pixels** of the reflect-padded
512 × 512 slices, so the mirrored border is included:
IoU = TP / (TP + FP + FN), Dice_F1 = 2TP / (2TP + FP + FN),
Precision = TP / (TP + FP), Recall = TP / (TP + FN),
Accuracy = (TP + TN) / all pixels.

`summary.csv` is the re-run. It differs from Table 2 in two values that sit on a
rounding boundary: AFC minimum 76.66 (published 76.65) and AFD median 85.28
(published 85.27).

## `sam2/`: zero-shot SAM 2.1 Hiera-Large

| File | Manuscript | Origin | Produced by |
| --- | --- | --- | --- |
| `param_sweep.csv` | Section 2.5 | original run, 16 Sept 2026 | `sam2_baseline/param_sweep.py` |
| `summary.csv` | Table 1 | re-run, identical to the manuscript | `sam2_baseline/evaluate.py` |
| `{validation,afc,afd}_per_image_iou.csv` | Table 1 | re-run | `sam2_baseline/evaluate.py` |
| `fig2_validation_best3.png` | Figure 2 | original run, 18 Sept 2026; re-run is byte-identical | `sam2_baseline/evaluate.py` |
| `fig3_validation_worst3.png` | Figure 3 | original run; re-run is byte-identical | `sam2_baseline/evaluate.py` |
| `{afc,afd}_{best3,worst3}.png` | not in the manuscript | original run; re-run is byte-identical | `sam2_baseline/evaluate.py` |

`param_sweep.csv` lists all 36 configurations scored on the validation set,
best mean IoU first. The `iou_*` columns are per-slice IoU statistics in percent;
`avg_masks_per_image` is the number of masks SAM proposed before the 20–15 000 px
area filter. The top row (64 / 0.5 / 0.80 / 50) is the configuration used for
Table 1; `min_mask_region_area` 50 and 100 give identical IoU statistics for
every other combination of parameters.

## Figure layout

Each best/worst figure has three rows (slices) and five columns: input slice
(title: file name and IoU), reference mask, predicted mask, reference overlay
(green) and prediction overlay (red).

## License

[CC BY 4.0](../LICENSE-DATA).
