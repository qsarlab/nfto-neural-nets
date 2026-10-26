"""Full-factorial grid search over SAM2AutomaticMaskGenerator parameters (manuscript Section 2.5).

36 configurations (points_per_side x pred_iou_thresh x stability_score_thresh x
min_mask_region_area), each scored by per-image IoU on the 244-slice validation
set. Results are written after every configuration, sorted by mean IoU.

Original script: ``sam_param_sweep.py``. Runtime ~3.3 h on an RTX 4090.

Example:
    python sam2_baseline/param_sweep.py --out results/sam2/param_sweep.csv
"""
import argparse
import itertools
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import (DATA_DIR, DEFAULT_CHECKPOINT, build_model, eval_set_pairs, get_filtered_sam_mask,
                    iou_score, load_pair, mask_generator)

PARAM_GRID = {
    'points_per_side': [32, 64],
    'pred_iou_thresh': [0.5, 0.7, 0.86],
    'stability_score_thresh': [0.80, 0.90, 0.95],
    'min_mask_region_area': [50, 100],
}


def evaluate_combo(generator, image_pairs):
    """Runs the mask generator over every image pair; returns per-image IoU, mask counts and timings."""
    ious, mask_counts, times = [], [], []

    for img_path, mask_path, _ in image_pairs:
        img_rgb, gt_mask_2d = load_pair(img_path, mask_path)

        start = time.time()
        pred_mask_2d, n_raw_masks = get_filtered_sam_mask(generator, img_rgb)
        times.append(time.time() - start)

        ious.append(iou_score(gt_mask_2d, pred_mask_2d))
        mask_counts.append(n_raw_masks)

    return ious, mask_counts, times


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--out', default='param_sweep.csv')
    args = parser.parse_args()

    model = build_model(args.checkpoint)
    image_pairs = eval_set_pairs('validation', args.data_dir)
    print(f"Evaluating against {len(image_pairs)} validation images.\n")

    param_names = list(PARAM_GRID.keys())
    combos = list(itertools.product(*[PARAM_GRID[name] for name in param_names]))
    print(f"Total parameter combinations to test: {len(combos)}\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results = []

    for combo_idx, combo_values in enumerate(combos):
        params = dict(zip(param_names, combo_values))
        print(f"[{combo_idx + 1}/{len(combos)}] Testing params: {params}")

        generator = mask_generator(model, **params)

        combo_start = time.time()
        ious, mask_counts, times = evaluate_combo(generator, tqdm(image_pairs, desc="Scoring", leave=False))
        combo_elapsed = time.time() - combo_start

        row = {
            **params,
            'num_images': len(ious),
            'iou_max': np.max(ious) * 100,
            'iou_median': np.median(ious) * 100,
            'iou_mean': np.mean(ious) * 100,
            'iou_min': np.min(ious) * 100,
            'iou_std': np.std(ious) * 100,
            'avg_masks_per_image': np.mean(mask_counts),
            'avg_time_per_image_sec': np.mean(times),
            'total_combo_time_sec': combo_elapsed,
        }
        results.append(row)

        print(f"   -> mean IoU: {row['iou_mean']:.2f}%  median: {row['iou_median']:.2f}%  "
              f"max: {row['iou_max']:.2f}%  min: {row['iou_min']:.2f}%  "
              f"time/img: {row['avg_time_per_image_sec']:.2f}s\n")

        # Save results incrementally so progress survives an interruption
        results_df = pd.DataFrame(results).sort_values('iou_mean', ascending=False)
        results_df.to_csv(args.out, index=False, float_format='%.4f')

    print(f"Sweep complete: {len(results)} combinations evaluated. Results in '{args.out}', best first.")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
