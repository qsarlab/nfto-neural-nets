"""Plot validation metrics against the number of training slices (manuscript Figure 4).

Original script: ``graphs.py``.

Example:
    python unet/plot_learning_curve.py --csv results/unet/learning_curve.csv --out learning_curve.png
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def extract_samples(name):
    """'EfficientNetB0_UNet_24_imgs' -> 24"""
    match = re.search(r'_(\d+)_imgs', str(name))
    return int(match.group(1)) if match else 0


def plot_metrics(csv_path, output_image):
    df = pd.read_csv(csv_path)
    df['Num_Samples'] = df['Model_Name'].apply(extract_samples)
    df = df[df['Num_Samples'] > 0].sort_values('Num_Samples')

    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(14, 8))

    metrics = ['IoU', 'Dice_F1', 'Precision', 'Recall', 'Accuracy']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D', 'v']

    for metric, color, marker in zip(metrics, colors, markers):
        plt.plot(df['Num_Samples'], df[metric], label=metric, color=color, marker=marker,
                 markersize=6, linewidth=2.5, alpha=0.85)

    plt.title('U-Net Segmentation Performance vs. Training Sample Size', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Number of Training Samples', fontsize=14, labelpad=15)
    plt.ylabel('Score (0.0 to 1.0)', fontsize=14, labelpad=15)
    plt.ylim(0.0, 1.05)
    plt.xlim(max(0, df['Num_Samples'].min() - 1), df['Num_Samples'].max() + 1)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title='Evaluation Metrics', title_fontsize='13', fontsize='12', loc='lower right', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"[*] Saved {output_image}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', default=str(RESULTS_DIR / 'unet' / 'learning_curve.csv'))
    parser.add_argument('--out', default='learning_curve.png')
    args = parser.parse_args()
    plot_metrics(args.csv, args.out)
