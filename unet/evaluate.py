"""Per-image evaluation of a trained U-Net (manuscript Table 2, Figures 5-6).

For each evaluation set the slices are reflect-padded to 512x512, predicted,
cropped back to their original size, and scored with per-image IoU. Writes
  <out-dir>/<set>_per_image_iou.csv   file name and IoU of every slice
  <out-dir>/summary.csv               max / median / mean / min IoU per set
  <out-dir>/<set>_best3.png           the three highest-IoU slices
  <out-dir>/<set>_worst3.png          the three lowest-IoU slices

Original script: ``eval_new.py``.

Example:
    python unet/evaluate.py --model models/best_battery_unet_1.keras --out-dir results/unet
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

from common import (DATA_DIR, EVAL_SETS, MODELS_DIR, TARGET_SIZE, eval_set_dirs, load_mask, load_rgb,
                    load_unet, preprocess_input, val_pad)

SET_LABELS = {'validation': 'Validation set', 'afc': 'AFC test set', 'afd': 'AFD test set'}


# ==========================================
# 1. PREDICTION AND SCORING
# ==========================================
def predict_cropped(model, img, true_mask_raw):
    """Pad for inference, predict, then strip the mirrored padding again.

    Returns (image, reference mask, predicted mask), all at the original slice size.
    """
    orig_h, orig_w = true_mask_raw.shape[:2]

    padded = val_pad(image=img, mask=true_mask_raw)
    img_padded, true_mask_padded = padded['image'], padded['mask']

    input_tensor = np.expand_dims(preprocess_input(img_padded), axis=0)
    prediction = model.predict(input_tensor, verbose=0)[0]

    gt_mask_padded = (true_mask_padded > 127).astype(np.uint8)
    pred_mask_padded = (np.squeeze(prediction) > 0.5).astype(np.uint8)

    # --- STRIP THE MIRRORED BORDERS BEFORE MATH ---
    pad_top = max(0, (TARGET_SIZE - orig_h) // 2)
    pad_bottom = max(0, TARGET_SIZE - orig_h - pad_top)
    pad_left = max(0, (TARGET_SIZE - orig_w) // 2)
    pad_right = max(0, TARGET_SIZE - orig_w - pad_left)
    crop = (slice(pad_top, TARGET_SIZE - pad_bottom), slice(pad_left, TARGET_SIZE - pad_right))

    return img_padded[crop], gt_mask_padded[crop], pred_mask_padded[crop]


def iou_score(gt_mask_2d, pred_mask_2d):
    intersection = np.sum((gt_mask_2d == 1) & (pred_mask_2d == 1))
    union = np.sum((gt_mask_2d == 1) | (pred_mask_2d == 1))
    if union == 0:
        return 1.0 if np.sum(pred_mask_2d) == 0 else 0.0
    return intersection / union


# ==========================================
# 2. DIAGNOSTIC FIGURE
# ==========================================
def visualize_and_save_trio(selected_results, category_label, output_filename, title_color):
    """Generates a 5-column, 3-row report for 3 selected images and saves to PNG."""
    plt.figure(figsize=(24, 15))

    for i, result in enumerate(selected_results):
        img_cropped, gt_mask_2d, pred_mask_2d = result['img'], result['gt'], result['pred']

        # Translucent green (reference) and red (prediction) overlays
        green_overlay = np.zeros_like(img_cropped)
        green_overlay[:, :, 1] = gt_mask_2d * 255
        gt_overlay_img = cv2.addWeighted(img_cropped, 0.6, green_overlay, 0.4, 0)

        red_overlay = np.zeros_like(img_cropped)
        red_overlay[:, :, 0] = pred_mask_2d * 255
        pred_overlay_img = cv2.addWeighted(img_cropped, 0.6, red_overlay, 0.4, 0)

        panels = [
            (img_cropped, None, f"#{i+1} {category_label}: {result['filename']}\nIoU: {result['iou']*100:.2f}%"),
            (gt_mask_2d, 'gray', "Reference Mask"),
            (pred_mask_2d, 'gray', "Predicted Mask"),
            (gt_overlay_img, None, "Reference Overlay (Green)"),
            (pred_overlay_img, None, "Predicted Overlay (Red)"),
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


# ==========================================
# 3. EVALUATION
# ==========================================
def evaluate_set(model, set_name, data_dir, out_dir, figures=True):
    images_dir, masks_dir, image_files = eval_set_dirs(set_name, data_dir)

    image_results = []
    for img_name in tqdm(image_files, desc=f"Scoring {set_name}"):
        img = load_rgb(os.path.join(images_dir, img_name))
        true_mask_raw = load_mask(os.path.join(masks_dir, img_name))
        img_c, gt, pred = predict_cropped(model, img, true_mask_raw)
        image_results.append({'filename': img_name, 'iou': iou_score(gt, pred), 'img': img_c, 'gt': gt, 'pred': pred})

    with open(os.path.join(out_dir, f'{set_name}_per_image_iou.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'iou'])
        for r in image_results:
            writer.writerow([r['filename'], f"{r['iou']:.6f}"])

    # Sort from lowest to highest IoU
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
    parser.add_argument('--model', default=str(MODELS_DIR / 'best_battery_unet_1.keras'))
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--sets', nargs='+', default=list(EVAL_SETS), choices=EVAL_SETS)
    parser.add_argument('--out-dir', default='runs/unet_eval')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading model: {args.model}")
    model = load_unet(args.model)

    summaries = [evaluate_set(model, s, args.data_dir, args.out_dir, not args.no_figures) for s in args.sets]

    with open(os.path.join(args.out_dir, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
