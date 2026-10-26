"""Re-score saved learning-curve models on the validation set without retraining.

Reads ``best_battery_unet_<n>.keras`` for every n found in ``--models-dir`` and
writes the same CSV as ``train_learning_curve.py`` (pixel-pooled metrics on the
padded 512x512 validation slices). With the 50 published models this
regenerates ``results/unet/learning_curve.csv`` (manuscript Figure 4).

Example:
    python unet/evaluate_learning_curve.py --models-dir /path/to/learning_curve_models \
        --out results_check/learning_curve.csv
"""
import argparse
import gc
import os
import re

import tensorflow as tf

from common import DATA_DIR, load_unet
from train_learning_curve import append_result, evaluate_pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models-dir', required=True)
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--out', default='learning_curve.csv')
    args = parser.parse_args()

    models = {}
    for f in os.listdir(args.models_dir):
        match = re.fullmatch(r'best_battery_unet_(\d+)\.keras', f)
        if match:
            models[int(match.group(1))] = os.path.join(args.models_dir, f)
    if not models:
        raise SystemExit(f"No best_battery_unet_<n>.keras files in {args.models_dir}")

    if os.path.exists(args.out):
        os.remove(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for n in sorted(models):
        print(f"[*] n = {n}: {models[n]}")
        append_result(args.out, n, evaluate_pooled(load_unet(models[n]), args.data_dir))
        tf.keras.backend.clear_session()
        gc.collect()


if __name__ == "__main__":
    main()
