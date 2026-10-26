"""Shared setup for the zero-shot SAM 2.1 baseline.

Reproduces the behaviour of the original scripts (``sam_param_sweep.py`` and
``sam_evaluation.py``): SAM 2.1 Hiera-Large with bfloat16 autocast, automatic
mask generation, and an area filter that merges every mask of 20-15000 px into
one binary active-material mask.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "sam2.1_hiera_large.pt"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

EVAL_SETS = ("validation", "afc", "afd")

# Filtering thresholds: keep masks whose area is within [MIN, MAX] pixels
MIN_PARTICLE_SIZE = 20
MAX_PARTICLE_SIZE = 15000

# Configuration selected by the grid search (param_sweep.py) on the validation set
BEST_PARAMS = {
    'points_per_side': 64,
    'pred_iou_thresh': 0.5,
    'stability_score_thresh': 0.80,
    'min_mask_region_area': 50,
}


def build_model(checkpoint_path=DEFAULT_CHECKPOINT):
    from sam2.build_sam import build_sam2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Mixed precision as in the published run
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    print("Loading SAM 2.1 Large model...")
    return build_sam2(MODEL_CONFIG, str(checkpoint_path), device=device)


def mask_generator(model, **params):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    return SAM2AutomaticMaskGenerator(model=model, **params)


def get_filtered_sam_mask(generator, image_rgb):
    """Generates all masks via SAM and merges those within the area limits into one binary array.

    Returns the merged mask and the number of raw masks SAM produced.
    """
    raw_masks = generator.generate(image_rgb)

    merged_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    for ann in raw_masks:
        if MIN_PARTICLE_SIZE <= ann['area'] <= MAX_PARTICLE_SIZE:
            merged_mask = np.logical_or(merged_mask, ann['segmentation']).astype(np.uint8)

    return merged_mask, len(raw_masks)


def eval_set_pairs(set_name, data_dir=DATA_DIR):
    """Return [(image_path, mask_path, file_name)] for a named evaluation set."""
    data_dir = Path(data_dir)
    if set_name == "validation":
        files = (data_dir / "splits" / "validation.txt").read_text().split()
        images_dir, masks_dir = data_dir / "primary" / "images", data_dir / "primary" / "masks"
    elif set_name in ("afc", "afd"):
        images_dir, masks_dir = data_dir / set_name / "images", data_dir / set_name / "masks"
        files = sorted(f for f in os.listdir(images_dir) if f.endswith(('.tif', '.png', '.jpg')))
    else:
        raise ValueError(f"Unknown evaluation set '{set_name}'. Choose from {EVAL_SETS}.")
    return [(images_dir / f, masks_dir / f, f) for f in sorted(files) if (masks_dir / f).exists()]


def load_pair(img_path, mask_path):
    """8-bit RGB image (16-bit slices narrowed by cv2.IMREAD_COLOR) and binarised reference mask."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gt_mask_2d = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    return img_rgb, gt_mask_2d


def iou_score(gt_mask_2d, pred_mask_2d):
    intersection = np.sum((gt_mask_2d == 1) & (pred_mask_2d == 1))
    union = np.sum((gt_mask_2d == 1) | (pred_mask_2d == 1))
    if union == 0:
        return 1.0 if np.sum(pred_mask_2d) == 0 else 0.0
    return intersection / union
