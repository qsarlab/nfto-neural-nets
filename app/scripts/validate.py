"""Score each intensity-conversion mode against the shipped reference masks.

Uses the demonstration subset in ``sample_data/`` -- 10 image/mask pairs per
charge state -- and reports Dice and IoU per mode.

    python scripts/validate.py                 # every mode, all 20 pairs
    python scripts/validate.py --limit 4       # fewer slices per stack
    python scripts/validate.py --tta           # add a flip-averaged run

    # the full AFC + AFD test sets (100 slices) from the repository's data/ folder,
    # as used for docs/preprocessing_validation.md
    python scripts/validate.py --data-root ../data --stacks afc afd --limit 50

Note that ``sample_data/`` is a 20-pair demonstration subset, not the 100-slice
set used for the sensitivity analysis in docs/preprocessing_validation.md. The
numbers printed for it will therefore differ from the ones recorded there; run on
``../data`` as above to reproduce them.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from batseg import config, imaging, inference  # noqa: E402

DATA_ROOT = config.PROJECT_ROOT / "sample_data"
IMAGE_DIR = "images"
MASK_DIR = "masks"


def find_pairs(
    data_root: Path, stacks: list[str] | None, limit: int, stride: int
) -> list[tuple[Path, Path]]:
    """Collect (image, reference mask) pairs across every stack (or the named ones)."""
    pairs: list[tuple[Path, Path]] = []
    if stacks:
        stack_dirs = [data_root / name for name in stacks]
    else:
        stack_dirs = sorted(p for p in data_root.iterdir() if (p / IMAGE_DIR).is_dir())
    for stack in stack_dirs:
        images = sorted((stack / IMAGE_DIR).glob("*.png"))[::stride][:limit]
        for image_path in images:
            mask_path = stack / MASK_DIR / image_path.name
            if mask_path.exists():
                pairs.append((image_path, mask_path))
    return pairs


def dice_iou(prediction: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    predicted, truth = prediction > 0, reference > 0
    intersection = int((predicted & truth).sum())
    total = int(predicted.sum() + truth.sum())
    union = int((predicted | truth).sum())
    return (
        2 * intersection / total if total else 1.0,
        intersection / union if union else 1.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=10, help="slices per stack (default: 10, i.e. all)")
    parser.add_argument("--stride", type=int, default=1, help="take every Nth slice (default: 1)")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--tta", action="store_true", help="also score flip-averaged inference")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="folder of stacks, each with images/ and masks/ (default: sample_data/)")
    parser.add_argument("--stacks", nargs="+", help="stack folder names to use (default: all)")
    args = parser.parse_args()

    if not args.data_root.exists():
        print(f"Reference data not found at {args.data_root}", file=sys.stderr)
        return 1

    pairs = find_pairs(args.data_root, args.stacks, args.limit, args.stride)
    if not pairs:
        print("No image/mask pairs found.", file=sys.stderr)
        return 1

    print(f"Loading model … ", end="", flush=True)
    model = inference.load_segmenter()
    devices = inference.describe_devices()
    print(f"done ({devices['accelerator']}, TensorFlow {devices['tensorflow']})")
    print(f"Scoring {len(pairs)} slices at threshold {args.threshold:.2f}\n")

    runs = [(mode, False) for mode in config.NORMALISATION_MODES]
    if args.tta:
        runs.append((config.DEFAULT_NORMALISATION, True))

    print(f"{'normalisation':<28} {'Dice':>16} {'IoU':>8} {'median':>8} {'worst':>8}")
    print("-" * 72)

    for mode, tta in runs:
        dice_scores, iou_scores = [], []
        for image_path, mask_path in pairs:
            image = imaging.load(image_path.read_bytes(), image_path.name, mode=mode)
            probability = inference.predict_probability(model, image.rgb, tta=tta)
            reference = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            dice, iou = dice_iou(inference.binarise(probability, args.threshold), reference)
            dice_scores.append(dice)
            iou_scores.append(iou)

        label = f"{mode}{' + TTA' if tta else ''}"
        print(
            f"{label:<28} {np.mean(dice_scores):>8.3f} ± {np.std(dice_scores):<5.3f} "
            f"{np.mean(iou_scores):>8.3f} {np.median(iou_scores):>8.3f} {np.min(iou_scores):>8.3f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
