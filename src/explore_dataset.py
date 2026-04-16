"""
Dataset Exploration & Visualization for CADI-AI.
Generates EDA plots and statistics saved to results/exploration/.

Usage:
    python src/explore_dataset.py
"""

import os
import sys
import logging
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "results" / "exploration"

CLASS_NAMES = ["abiotic", "insect", "disease"]
CLASS_COLORS = {"abiotic": "#e74c3c", "insect": "#2ecc71", "disease": "#3498db"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_yolo_label(label_path: Path) -> list[dict]:
    """Parse a YOLO label file. Returns list of {cls, cx, cy, w, h}."""
    annotations = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                annotations.append({
                    "cls": int(parts[0]),
                    "cx": float(parts[1]),
                    "cy": float(parts[2]),
                    "w": float(parts[3]),
                    "h": float(parts[4]),
                })
    return annotations


def collect_split_stats(split: str) -> pd.DataFrame:
    """Collect all annotation stats for a split."""
    label_dir = DATA_DIR / split / "labels"
    if not label_dir.exists():
        return pd.DataFrame()

    records = []
    for lbl in sorted(label_dir.glob("*.txt")):
        anns = parse_yolo_label(lbl)
        img_stem = lbl.stem
        for a in anns:
            records.append({
                "split": split,
                "image": img_stem,
                "class_id": a["cls"],
                "class_name": CLASS_NAMES[a["cls"]] if a["cls"] < len(CLASS_NAMES) else f"cls_{a['cls']}",
                "cx": a["cx"],
                "cy": a["cy"],
                "w": a["w"],
                "h": a["h"],
                "area": a["w"] * a["h"],
                "aspect_ratio": a["w"] / max(a["h"], 1e-6),
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    """Bar chart of class distribution per split."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, split in enumerate(["train", "val", "test"]):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        counts = sub["class_name"].value_counts()
        colors = [CLASS_COLORS.get(c, "#95a5a6") for c in counts.index]
        axes[idx].bar(counts.index, counts.values, color=colors, edgecolor="black")
        axes[idx].set_title(f"{split.upper()} — Instance Distribution", fontsize=13)
        axes[idx].set_ylabel("Count")
        for i, v in enumerate(counts.values):
            axes[idx].text(i, v + 50, str(v), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close()
    logger.info("  -> class_distribution.png")


def plot_bbox_size_distribution(df: pd.DataFrame, output_dir: Path):
    """Histogram of bounding-box area (normalised) per class."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for cls_name, color in CLASS_COLORS.items():
        sub = df[df["class_name"] == cls_name]["area"]
        if sub.empty:
            continue
        ax.hist(sub, bins=50, alpha=0.6, label=cls_name, color=color, edgecolor="black")
    ax.set_xlabel("Normalised BBox Area (w × h)")
    ax.set_ylabel("Frequency")
    ax.set_title("Bounding-Box Area Distribution by Class")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bbox_area_distribution.png", dpi=150)
    plt.close()
    logger.info("  -> bbox_area_distribution.png")


def plot_aspect_ratio_distribution(df: pd.DataFrame, output_dir: Path):
    """Histogram of bbox aspect ratios per class."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for cls_name, color in CLASS_COLORS.items():
        sub = df[df["class_name"] == cls_name]["aspect_ratio"]
        if sub.empty:
            continue
        ax.hist(sub, bins=50, alpha=0.6, label=cls_name, color=color, edgecolor="black")
    ax.set_xlabel("Aspect Ratio (w / h)")
    ax.set_ylabel("Frequency")
    ax.set_title("Bounding-Box Aspect Ratio Distribution by Class")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bbox_aspect_ratio.png", dpi=150)
    plt.close()
    logger.info("  -> bbox_aspect_ratio.png")


def plot_bbox_centers_heatmap(df: pd.DataFrame, output_dir: Path):
    """Heatmap of bbox center locations."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, cls_name in enumerate(CLASS_NAMES):
        sub = df[df["class_name"] == cls_name]
        if sub.empty:
            continue
        axes[idx].hexbin(sub["cx"], sub["cy"], gridsize=30, cmap="YlOrRd", mincnt=1)
        axes[idx].set_xlim(0, 1)
        axes[idx].set_ylim(1, 0)  # invert y for image coordinates
        axes[idx].set_title(f"{cls_name} — BBox Centers")
        axes[idx].set_xlabel("cx")
        axes[idx].set_ylabel("cy")
        axes[idx].set_aspect("equal")
    plt.tight_layout()
    plt.savefig(output_dir / "bbox_centers_heatmap.png", dpi=150)
    plt.close()
    logger.info("  -> bbox_centers_heatmap.png")


def plot_images_per_split(df: pd.DataFrame, output_dir: Path):
    """Bar chart showing number of images per split."""
    split_counts = {}
    for split in ["train", "val", "test"]:
        img_dir = DATA_DIR / split / "images"
        if img_dir.exists():
            split_counts[split] = len(list(img_dir.glob("*")))
        else:
            split_counts[split] = 0

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    bars = ax.bar(split_counts.keys(), split_counts.values(), color=colors, edgecolor="black")
    ax.set_title("Number of Images per Split", fontsize=14)
    ax.set_ylabel("Image Count")
    for bar, v in zip(bars, split_counts.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 20, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "images_per_split.png", dpi=150)
    plt.close()
    logger.info("  -> images_per_split.png")


def plot_annotations_per_image(df: pd.DataFrame, output_dir: Path):
    """Histogram of number of annotations per image."""
    ann_per_img = df.groupby(["split", "image"]).size().reset_index(name="count")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(ann_per_img["count"], bins=40, color="#9b59b6", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Annotations per Image")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Annotations per Image")
    ax.axvline(ann_per_img["count"].mean(), color="red", linestyle="--", label=f"Mean: {ann_per_img['count'].mean():.1f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "annotations_per_image.png", dpi=150)
    plt.close()
    logger.info("  -> annotations_per_image.png")


def plot_sample_images(output_dir: Path, n_samples: int = 8):
    """Draw sample images with bounding boxes overlaid."""
    img_dir = DATA_DIR / "train" / "images"
    lbl_dir = DATA_DIR / "train" / "labels"
    if not img_dir.exists():
        return

    images = sorted(img_dir.glob("*.jpg"))[:n_samples]
    if not images:
        images = sorted(img_dir.glob("*.jpeg"))[:n_samples]
    if not images:
        images = sorted(img_dir.glob("*.png"))[:n_samples]

    n = len(images)
    if n == 0:
        return

    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    box_colors = {0: (231, 76, 60), 1: (46, 204, 113), 2: (52, 152, 219)}

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            anns = parse_yolo_label(lbl_path)
            for a in anns:
                x1 = int((a["cx"] - a["w"] / 2) * w)
                y1 = int((a["cy"] - a["h"] / 2) * h)
                x2 = int((a["cx"] + a["w"] / 2) * w)
                y2 = int((a["cy"] + a["h"] / 2) * h)
                color = box_colors.get(a["cls"], (200, 200, 200))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                label = CLASS_NAMES[a["cls"]] if a["cls"] < len(CLASS_NAMES) else str(a["cls"])
                cv2.putText(img, label, (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        axes[idx].imshow(img)
        axes[idx].set_title(img_path.name, fontsize=9)
        axes[idx].axis("off")

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "sample_images.png", dpi=150)
    plt.close()
    logger.info("  -> sample_images.png")


def save_summary_stats(df: pd.DataFrame, output_dir: Path):
    """Save numeric summary to a text file."""
    summary_path = output_dir / "dataset_summary.txt"
    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  CADI-AI Dataset Exploration Summary\n")
        f.write("=" * 60 + "\n\n")

        # Images per split
        f.write("Images per split:\n")
        for split in ["train", "val", "test"]:
            img_dir = DATA_DIR / split / "images"
            n = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
            f.write(f"  {split:>5s}: {n}\n")

        # Total instances per class
        f.write("\nAnnotation instances per class (all splits):\n")
        cls_counts = df["class_name"].value_counts()
        for cls_name in CLASS_NAMES:
            f.write(f"  {cls_name:>10s}: {cls_counts.get(cls_name, 0)}\n")
        f.write(f"  {'TOTAL':>10s}: {len(df)}\n")

        # Per-split class breakdown
        f.write("\nPer-split class breakdown:\n")
        for split in ["train", "val", "test"]:
            sub = df[df["split"] == split]
            f.write(f"\n  {split.upper()}:\n")
            for cls_name in CLASS_NAMES:
                f.write(f"    {cls_name:>10s}: {len(sub[sub['class_name'] == cls_name])}\n")

        # BBox statistics
        f.write("\nBounding-box statistics (normalised):\n")
        for stat_name, col in [("Area", "area"), ("Width", "w"), ("Height", "h"), ("Aspect Ratio", "aspect_ratio")]:
            f.write(f"\n  {stat_name}:\n")
            f.write(f"    Mean: {df[col].mean():.4f}\n")
            f.write(f"    Std:  {df[col].std():.4f}\n")
            f.write(f"    Min:  {df[col].min():.4f}\n")
            f.write(f"    Max:  {df[col].max():.4f}\n")

        # Annotations per image
        ann_per_img = df.groupby(["split", "image"]).size()
        f.write(f"\nAnnotations per image:\n")
        f.write(f"  Mean: {ann_per_img.mean():.2f}\n")
        f.write(f"  Std:  {ann_per_img.std():.2f}\n")
        f.write(f"  Min:  {ann_per_img.min()}\n")
        f.write(f"  Max:  {ann_per_img.max()}\n")

        # Class imbalance ratio
        if len(cls_counts) > 0:
            f.write(f"\nClass imbalance ratio (max / min): "
                    f"{cls_counts.max() / max(cls_counts.min(), 1):.2f}x\n")

    logger.info(f"  -> dataset_summary.txt")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Collecting annotation statistics ...")
    dfs = []
    for split in ["train", "val", "test"]:
        df = collect_split_stats(split)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    if df.empty:
        logger.error("No annotations found! Make sure the dataset is downloaded first.")
        sys.exit(1)

    logger.info(f"Total annotations: {len(df):,}")
    logger.info("Generating plots ...")

    plot_class_distribution(df, OUTPUT_DIR)
    plot_bbox_size_distribution(df, OUTPUT_DIR)
    plot_aspect_ratio_distribution(df, OUTPUT_DIR)
    plot_bbox_centers_heatmap(df, OUTPUT_DIR)
    plot_images_per_split(df, OUTPUT_DIR)
    plot_annotations_per_image(df, OUTPUT_DIR)
    plot_sample_images(OUTPUT_DIR)
    save_summary_stats(df, OUTPUT_DIR)

    logger.info(f"All exploration outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
