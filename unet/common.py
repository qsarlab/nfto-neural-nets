"""Shared data handling for the U-Net scripts.

Everything here reproduces the behaviour of the original experiment scripts
(``master_bater.py`` and ``eval_new.py``): the slice ordering, the train/validation
split, the percentile-based selection of training slices, the reflect padding
and the ImageNet-style input preprocessing of ``segmentation_models``.
"""
import os
# Force segmentation_models to use tf.keras before importing anything else
os.environ["SM_FRAMEWORK"] = "tf.keras"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import re
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models as sm

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

#: Named evaluation sets. "validation" is the second half of the primary stack.
EVAL_SETS = ("validation", "afc", "afd")

IMAGE_EXTENSIONS = (".tif", ".png", ".jpg")
TARGET_SIZE = 512

# Same ImageNet mean/std scaling the EfficientNet-B0 encoder was trained with
preprocess_input = sm.get_preprocessing("efficientnetb0")

# Reflect-pad 488x512 (and 496x512) slices to 512x512 without rescaling
val_pad = A.Compose([
    A.PadIfNeeded(min_height=TARGET_SIZE, min_width=TARGET_SIZE, border_mode=cv2.BORDER_REFLECT)
])


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split("([0-9]+)", s)]


def primary_split(data_dir=DATA_DIR):
    """Split the primary stack in slice order: first half = training pool, second half = validation.

    Returns two lists of file names. A slice is used only if both image and mask exist.
    """
    pages_dir = Path(data_dir) / "primary" / "images"
    masks_dir = Path(data_dir) / "primary" / "masks"
    all_files = sorted([f for f in os.listdir(pages_dir) if (pages_dir / f).is_file()], key=natural_sort_key)
    valid_pairs = [f for f in all_files if (masks_dir / f).exists()]

    midpoint = len(valid_pairs) // 2
    return valid_pairs[:midpoint], valid_pairs[midpoint:]


def select_training_slices(num_samples, train_pool_files):
    """Percentile-based, evenly spaced selection of ``num_samples`` slices from the training pool.

    Dividing by (num_samples + 1) avoids locking onto the first and last index,
    e.g. n=1 picks the 50th percentile, n=2 the 33rd and 67th.
    """
    total_available = len(train_pool_files)
    if total_available < num_samples:
        raise ValueError(f"Not enough valid pairs in the training pool ({total_available}) for {num_samples} samples.")

    indices = [int(round((i + 1) * total_available / (num_samples + 1))) for i in range(num_samples)]
    # Safety clamp to ensure we never accidentally look for an index out of bounds
    indices = [min(idx, total_available - 1) for idx in indices]
    return [train_pool_files[i] for i in indices]


def eval_set_dirs(set_name, data_dir=DATA_DIR):
    """Return (images_dir, masks_dir, file_names) for a named evaluation set.

    File names are in plain lexicographic order, as in the original evaluation scripts.
    """
    data_dir = Path(data_dir)
    if set_name == "validation":
        _, files = primary_split(data_dir)
        return data_dir / "primary" / "images", data_dir / "primary" / "masks", sorted(files)
    if set_name in ("afc", "afd"):
        images_dir, masks_dir = data_dir / set_name / "images", data_dir / set_name / "masks"
        files = sorted(f for f in os.listdir(images_dir) if f.endswith(IMAGE_EXTENSIONS))
        return images_dir, masks_dir, [f for f in files if (masks_dir / f).exists()]
    raise ValueError(f"Unknown evaluation set '{set_name}'. Choose from {EVAL_SETS}.")


def load_rgb(img_path):
    """Load a slice as 8-bit RGB.

    ``cv2.IMREAD_COLOR`` narrows 16-bit PNGs to 8 bit by a right shift (v >> 8);
    this is the conversion the published weights were trained and evaluated with.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load image: {img_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask: {mask_path}")
    return mask


def load_unet(model_path):
    """Load a saved U-Net. Importing segmentation_models registers its custom objects."""
    from tensorflow.keras.models import load_model
    return load_model(str(model_path), compile=False)
