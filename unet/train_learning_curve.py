"""Exploratory learning curve: train one U-Net per number of annotated slices (n = 1..50).

Reproduces manuscript Section 2.6-2.7 / Figure 4. For every n the script
  1. selects n slices from the training pool (first 244 slices of the primary
     stack) with the percentile-based formula,
  2. trains a U-Net (EfficientNet-B0 encoder, no pretrained weights) from scratch,
  3. scores it on the 244-slice validation set and appends a row to the CSV.

The training and evaluation logic is the one used for the published run
(original script: ``master_bater.py``). Notes on that logic:
  * EarlyStopping and ModelCheckpoint monitor the *training* IoU (``iou_score``);
    no validation data is passed to ``model.fit``.
  * The validation metrics here are pooled over all pixels of the reflect-padded
    512x512 images. Per-image IoU on the unpadded slices (Table 2) comes from
    ``evaluate.py``.
  * No random seed was set for the published run. Pass ``--seed`` to make a new
    run repeatable; without it, results vary from run to run.

One model takes ~38 min on an RTX 4090; the full n = 1..50 loop ~31 h.

Example:
    python unet/train_learning_curve.py --n-min 1 --n-max 50 --out-dir runs/learning_curve
"""
import os
# Force segmentation_models to use tf.keras before importing anything else
os.environ["SM_FRAMEWORK"] = "tf.keras"

import argparse
import csv
import gc
import random

import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm

import tensorflow as tf
import segmentation_models as sm
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import Sequence

from common import (DATA_DIR, TARGET_SIZE, eval_set_dirs, load_unet, preprocess_input,
                    primary_split, select_training_slices, val_pad)

# ==========================================
# 1. TRAINING HYPERPARAMETERS (as published)
# ==========================================
BATCH_SIZE = 16
EPOCHS = 25
STEPS_PER_EPOCH = 625
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5

CSV_HEADER = ['Model_Name', 'Test_Images', 'IoU', 'Dice_F1', 'Precision', 'Recall', 'Accuracy']

# ==========================================
# 2. AUGMENTATIONS & GENERATOR
# ==========================================
train_transform = A.Compose([
    A.PadIfNeeded(min_height=TARGET_SIZE, min_width=TARGET_SIZE, border_mode=cv2.BORDER_REFLECT),
    A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-45, 45), p=0.8),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussNoise(p=0.3)
])


class BatteryDataGenerator(Sequence):
    """Draws ``batch_size`` random (with replacement) augmented pairs per step from a fixed file list."""

    def __init__(self, image_paths, mask_paths, batch_size, steps_per_epoch, augmentations, **kwargs):
        super().__init__(**kwargs)
        self.image_files = list(image_paths)
        self.mask_files = list(mask_paths)
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.augmentations = augmentations

    def __len__(self):
        return self.steps_per_epoch

    def __getitem__(self, index):
        batch_indices = np.random.choice(len(self.image_files), self.batch_size)
        batch_x, batch_y = [], []

        for i in batch_indices:
            img_path = self.image_files[i]
            mask_path = self.mask_files[i]

            # Grayscale slices: B = G = R, so the BGR channel order is irrelevant here
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                raise ValueError(f"Failed to load file. Check paths:\nImg: {img_path}\nMask: {mask_path}")

            if img.shape[:2] != mask.shape:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

            augmented = self.augmentations(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']

            img = preprocess_input(img)
            mask = (mask > 127).astype(np.float32)
            mask = np.expand_dims(mask, axis=-1)

            batch_x.append(img)
            batch_y.append(mask)

        return np.array(batch_x), np.array(batch_y)


# ==========================================
# 3. PIPELINE FUNCTIONS
# ==========================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_unet(num_samples, selected_files, data_dir, out_dir, epochs, steps_per_epoch):
    """Trains the U-Net on the selected slices and saves the best (by training IoU) weights."""
    model_path = os.path.join(out_dir, f'best_battery_unet_{num_samples}.keras')
    images_dir = os.path.join(data_dir, 'primary', 'images')
    masks_dir = os.path.join(data_dir, 'primary', 'masks')

    train_gen = BatteryDataGenerator(
        [os.path.join(images_dir, f) for f in selected_files],
        [os.path.join(masks_dir, f) for f in selected_files],
        BATCH_SIZE, steps_per_epoch, train_transform,
    )

    model = sm.Unet(backbone_name='efficientnetb0', encoder_weights=None, classes=1, activation='sigmoid')
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss=sm.losses.binary_crossentropy,
                  metrics=[sm.metrics.iou_score])

    checkpoint = ModelCheckpoint(model_path, monitor='iou_score', save_best_only=True, mode='max', verbose=0)
    early_stop = EarlyStopping(monitor='iou_score', patience=EARLY_STOPPING_PATIENCE, mode='max', verbose=0)

    print(f"[*] Training model for {num_samples} samples...")
    model.fit(train_gen, epochs=epochs, steps_per_epoch=steps_per_epoch, callbacks=[checkpoint, early_stop], verbose=1)

    return model_path


def evaluate_pooled(model, data_dir=DATA_DIR):
    """Pixel-pooled IoU, Dice, precision, recall and accuracy on the padded 512x512 validation slices."""
    images_dir, masks_dir, image_files = eval_set_dirs('validation', data_dir)

    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0

    for img_name in tqdm(image_files, desc="Evaluating"):
        # Load images in their original 488x512 resolution (NO RESIZING)
        img = cv2.imread(os.path.join(images_dir, img_name), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        true_mask = cv2.imread(os.path.join(masks_dir, img_name), cv2.IMREAD_GRAYSCALE)

        # Apply padding to make them exactly 512x512 (metrics include the padded border)
        padded = val_pad(image=img, mask=true_mask)
        img = padded['image']
        true_mask = padded['mask']

        y_true = (true_mask > 127).astype(np.uint8)

        input_tensor = np.expand_dims(preprocess_input(img), axis=0)
        prediction = model.predict(input_tensor, verbose=0)[0]
        y_pred = (np.squeeze(prediction) > 0.5).astype(np.uint8)

        total_tp += np.sum((y_true == 1) & (y_pred == 1))
        total_tn += np.sum((y_true == 0) & (y_pred == 0))
        total_fp += np.sum((y_true == 0) & (y_pred == 1))
        total_fn += np.sum((y_true == 1) & (y_pred == 0))

    epsilon = 1e-6
    return {
        'Test_Images': len(image_files),
        'IoU': total_tp / (total_tp + total_fp + total_fn + epsilon),
        'Dice_F1': (2 * total_tp) / ((2 * total_tp) + total_fp + total_fn + epsilon),
        'Precision': total_tp / (total_tp + total_fp + epsilon),
        'Recall': total_tp / (total_tp + total_fn + epsilon),
        'Accuracy': (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn + epsilon),
    }


def append_result(csv_path, num_samples, metrics):
    model_name = f'EfficientNetB0_UNet_{num_samples}_imgs'
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode='a', newline='') as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerow([model_name, metrics['Test_Images']] +
                        [round(float(metrics[k]), 4) for k in CSV_HEADER[2:]])
    print(f"[*] Results saved for {model_name}. IoU: {metrics['IoU'] * 100:.2f}%")


# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=str(DATA_DIR))
    parser.add_argument('--out-dir', default='runs/learning_curve', help='where models and the CSV are written')
    parser.add_argument('--n-min', type=int, default=1)
    parser.add_argument('--n-max', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--steps-per-epoch', type=int, default=STEPS_PER_EPOCH)
    parser.add_argument('--seed', type=int, default=None, help='not set in the published run')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, 'learning_curve.csv')

    train_pool, validation = primary_split(args.data_dir)
    print(f"[*] Training pool: {len(train_pool)} slices ({train_pool[0]}..{train_pool[-1]})")
    print(f"[*] Validation set: {len(validation)} slices ({validation[0]}..{validation[-1]})")

    for n in range(args.n_min, args.n_max + 1):
        print("\n" + "=" * 50)
        print(f"STARTING PIPELINE FOR {n} SAMPLES")
        print("=" * 50)

        try:
            if args.seed is not None:
                set_seed(args.seed + n)

            selected = select_training_slices(n, train_pool)
            print(f"[*] Training slices: {', '.join(selected)}")

            model_path = train_unet(n, selected, args.data_dir, args.out_dir, args.epochs, args.steps_per_epoch)

            print(f"[*] Evaluating {model_path}...")
            append_result(csv_path, n, evaluate_pooled(load_unet(model_path), args.data_dir))

        except Exception as e:
            print(f"[ERROR] Pipeline failed at {n} samples: {e}")

        finally:
            # Clean up memory to prevent Out-Of-Memory (OOM) crashes across 50 loops
            tf.keras.backend.clear_session()
            gc.collect()


if __name__ == "__main__":
    main()
