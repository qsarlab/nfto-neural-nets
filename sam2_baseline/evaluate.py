"""Zero-shot SAM 2.1 evaluation with the selected configuration (manuscript Table 1, Figures 2-3).

Writes
  <out-dir>/<set>_per_image_iou.csv   file name and IoU of every slice
  <out-dir>/summary.csv               max / median / mean / min IoU per set
  <out-dir>/<set>_best3.png           the three highest-IoU slices
  <out-dir>/<set>_worst3.png          the three lowest-IoU slices

Original script: ``sam_evaluation.py``. Runtime ~15 min for all three sets on an RTX 4090.

Example:
    python sam2_baseline/evaluate.py --out-dir results/sam2
"""
import argparse
import csv
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from common import (BEST_PARAMS, DATA_DIR, DEFAULT_CHECKPOINT, EVAL_SETS, build_model, eval_set_pairs,
                    get_filtered_sam_mask, iou_score, load_pair, mask_generator)

SET_LABELS = {'validation': 'Validation set', 'afc': 'AFC test set', 'afd': 'AFD test set'}


def visualize_and_save_trio(selected_results, category_label, output_filename, title_color):
    """Generates a 5-column, 3-row report displaying full masks and translucent overlays."""
    plt.figure(figsize=(24, 15))

    for i, result in enumerate(selected_results):
        img_rgb, gt_mask_solid, pred_mask_solid = result['img'], result['gt'], result['pred']

        green_overlay = np.zeros_like(img_rgb)
        green_overlay[:, :, 1] = gt_mask_solid * 255
        gt_overlay_img = cv2.addWeighted(img_rgb, 0.6, green_overlay, 0.4, 0)

        red_overlay = np.zeros_like(img_rgb)
        red_overlay[:, :, 0] = pred_mask_solid * 255
        pred_overlay_img = cv2.addWeighted(img_rgb, 0.6, red_overlay, 0.4, 0)

        panels = [
            (img_rgb, None, f"#{i+1} {category_label}: {result['filename']}\nIoU: {result['iou']*100:.2f}%"),
            (gt_mask_solid, 'gray', "Reference Masks"),
            (pred_mask_solid, 'gray', "SAM Predicted Masks"),
            (gt_overlay_img, None, "Reference Overlay (Green)"),
            (pred_overlay_img, None, "SAM Overlay (Red)"),
        ]
        for j, (panel, cmap, title) in enumerate(panels):
            plt.subplot(3, 5, i * 5 + j + 1)
            if j == 0:
                plt.title(title, fontsize=14, fontweight='bold', color=title_color)
            else:
                plt.title(title, fontsize=14)
            plt.imshow(panel, cmap=cmap)
            plt.axis('off')

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[*] Saved {output_filename}")


def evaluate_set(generator, set_name, data_dir, out_dir, figures=True):
    image_results = []
    for img_path, mask_path, img_name in tqdm(eval_set_pairs(set_name, data_dir), desc=f"Scoring {set_name}"):
        img_rgb, gt_mask_2d = load_pair(img_path, mask_path)
        pred_mask_2d, _ = get_filtered_sam_mask(generator, img_rgb)
        image_results.append({'filename': img_name, 'iou': iou_score(gt_mask_2d, pred_mask_2d),
                              'img': img_rgb, 'gt': gt_mask_2d, 'pred': pred_mask_2d})

    with open(os.path.join(out_dir, f'{set_name}_per_image_iou.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'iou'])
        for r in image_results:
            writer.writerow([r['filename'], f"{r['iou']:.6f}"])

    image_results.sort(key=lambda x: x['iou'])
    ious = np.array([r['iou'] for r in image_results])
    summary = {
        'dataset': set_name,
        'total_evaluated': len(ious),
        'max_iou_pct': round(np.max(ious) * 100, 2),
        'median_iou_pct': round(np.median(ious) * 100, 2),
        'mean_iou_pct': round(np.mean(ious) * 100, 2),
        'min_iou_pct': round(np.min(ious) * 100, 2),
    }
    print(f"\n{SET_LABELS[set_name]}: n={summary['total_evaluated']}  max {summary['max_iou_pct']:.2f}%  "
          f"median {summary['median_iou_pct']:.2f}%  mean {summary['mean_iou_pct']:.2f}%  min {summary['min_iou_pct']:.2f}%")

    if figures:
        visualize_and_save_trio(image_results[:3], "Worst", os.path.join(out_dir, f'{set_name}_worst3.png'), "darkred")
        visualize_and_save_trio(image_results[-3:][::-1], "Best", os.path.join(out_dir, f'{set_name}_best3.png'), "darkgreen")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--sets', nargs='+', default=list(EVAL_SETS), choices=EVAL_SETS)
    parser.add_argument('--out-dir', default='runs/sam2_eval')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    generator = mask_generator(build_model(args.checkpoint), **BEST_PARAMS)
    print(f"Mask generator parameters: {BEST_PARAMS}")

    summaries = [evaluate_set(generator, s, args.data_dir, args.out_dir, not args.no_figures) for s in args.sets]

    with open(os.path.join(args.out_dir, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
