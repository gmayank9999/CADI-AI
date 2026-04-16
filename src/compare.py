"""
Compare Baseline YOLOv8s vs CropGuard-YOLO.

Generates a comparison table and visual charts from evaluation metrics.

Usage:
    python src/compare.py
"""

import sys
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
COMPARISON_DIR = RESULTS_DIR / "comparison"
CLASS_NAMES = ["abiotic", "insect", "disease"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_metrics(model_type: str, split: str = "test") -> dict | None:
    """Load metrics JSON for a model type."""
    path = RESULTS_DIR / model_type / f"metrics_{split}.json"
    if not path.exists():
        logger.warning(f"Metrics file not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def build_comparison_table(baseline: dict, modified: dict) -> pd.DataFrame:
    """Build a detailed comparison DataFrame."""
    rows = []

    # Overall metrics
    overall_metrics = [
        ("mAP@0.5", "mAP50"),
        ("mAP@0.5:0.95", "mAP50_95"),
        ("Mean Precision", "mean_precision"),
        ("Mean Recall", "mean_recall"),
        ("Mean Average Recall (mAR)", "mAR"),
        ("Mean F1-Score", "mean_f1"),
    ]

    for display_name, key in overall_metrics:
        b_val = baseline.get(key, 0)
        m_val = modified.get(key, 0)
        diff = m_val - b_val
        pct = (diff / b_val * 100) if b_val != 0 else 0
        rows.append({
            "Metric": display_name,
            "Baseline (YOLOv8s)": f"{b_val:.4f}",
            "CropGuard-YOLO": f"{m_val:.4f}",
            "Difference": f"{diff:+.4f}",
            "Change (%)": f"{pct:+.2f}%",
        })

    # Per-class metrics
    for cls_name in CLASS_NAMES:
        b_cls = baseline.get("per_class", {}).get(cls_name, {})
        m_cls = modified.get("per_class", {}).get(cls_name, {})

        for metric_display, metric_key in [
            (f"{cls_name} — AP@0.5", "AP50"),
            (f"{cls_name} — Precision", "precision"),
            (f"{cls_name} — Recall", "recall"),
            (f"{cls_name} — F1", "f1"),
        ]:
            b_val = b_cls.get(metric_key, 0)
            m_val = m_cls.get(metric_key, 0)
            diff = m_val - b_val
            pct = (diff / b_val * 100) if b_val != 0 else 0
            rows.append({
                "Metric": metric_display,
                "Baseline (YOLOv8s)": f"{b_val:.4f}",
                "CropGuard-YOLO": f"{m_val:.4f}",
                "Difference": f"{diff:+.4f}",
                "Change (%)": f"{pct:+.2f}%",
            })

    return pd.DataFrame(rows)


def plot_overall_comparison(baseline: dict, modified: dict, output_dir: Path):
    """Grouped bar chart of overall metrics."""
    metrics_display = {
        "mAP@0.5": "mAP50",
        "mAP@0.5:0.95": "mAP50_95",
        "Precision": "mean_precision",
        "Recall": "mean_recall",
        "mAR": "mAR",
        "F1": "mean_f1",
    }

    labels = list(metrics_display.keys())
    b_vals = [baseline.get(k, 0) for k in metrics_display.values()]
    m_vals = [modified.get(k, 0) for k in metrics_display.values()]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width / 2, b_vals, width, label="Baseline (YOLOv8s)",
                   color="#3498db", edgecolor="black")
    bars2 = ax.bar(x + width / 2, m_vals, width, label="CropGuard-YOLO",
                   color="#e74c3c", edgecolor="black")

    ax.set_ylabel("Score")
    ax.set_title("Overall Metrics Comparison: Baseline vs CropGuard-YOLO")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.0)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}",
                    ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / "overall_comparison.png", dpi=150)
    plt.close()
    logger.info("  -> overall_comparison.png")


def plot_per_class_comparison(baseline: dict, modified: dict, output_dir: Path):
    """Per-class F1 comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(CLASS_NAMES))
    width = 0.35

    b_f1 = [baseline.get("per_class", {}).get(c, {}).get("f1", 0) for c in CLASS_NAMES]
    m_f1 = [modified.get("per_class", {}).get(c, {}).get("f1", 0) for c in CLASS_NAMES]

    bars1 = ax.bar(x - width / 2, b_f1, width, label="Baseline (YOLOv8s)",
                   color="#3498db", edgecolor="black")
    bars2 = ax.bar(x + width / 2, m_f1, width, label="CropGuard-YOLO",
                   color="#e74c3c", edgecolor="black")

    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.legend()
    ax.set_ylim(0, 1.0)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}",
                    ha="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "per_class_f1_comparison.png", dpi=150)
    plt.close()
    logger.info("  -> per_class_f1_comparison.png")


def plot_radar_chart(baseline: dict, modified: dict, output_dir: Path):
    """Radar chart comparing overall metrics."""
    categories = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "mAR", "F1"]
    keys = ["mAP50", "mAP50_95", "mean_precision", "mean_recall", "mAR", "mean_f1"]

    b_vals = [baseline.get(k, 0) for k in keys]
    m_vals = [modified.get(k, 0) for k in keys]

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    b_vals += b_vals[:1]
    m_vals += m_vals[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, b_vals, alpha=0.25, color="#3498db", label="Baseline (YOLOv8s)")
    ax.plot(angles, b_vals, "o-", color="#3498db", linewidth=2)
    ax.fill(angles, m_vals, alpha=0.25, color="#e74c3c", label="CropGuard-YOLO")
    ax.plot(angles, m_vals, "o-", color="#e74c3c", linewidth=2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_title("Metrics Radar: Baseline vs CropGuard-YOLO", y=1.08, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    plt.savefig(output_dir / "radar_comparison.png", dpi=150)
    plt.close()
    logger.info("  -> radar_comparison.png")


def main():
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    baseline = load_metrics("baseline")
    modified = load_metrics("modified")

    if baseline is None or modified is None:
        logger.error("Need both baseline and modified metrics. Run evaluate.py for each model first.")
        sys.exit(1)

    logger.info("Building comparison table ...")
    table = build_comparison_table(baseline, modified)

    # Save to CSV
    csv_path = COMPARISON_DIR / "comparison_table.csv"
    table.to_csv(csv_path, index=False)
    logger.info(f"  -> {csv_path}")

    # Save to formatted text
    txt_path = COMPARISON_DIR / "comparison_table.txt"
    with open(txt_path, "w") as f:
        f.write("=" * 90 + "\n")
        f.write("  Baseline YOLOv8s vs CropGuard-YOLO — Detailed Comparison\n")
        f.write("=" * 90 + "\n\n")
        f.write(table.to_string(index=False))
        f.write("\n")
    logger.info(f"  -> {txt_path}")

    # Print to console
    print("\n" + "=" * 90)
    print("  COMPARISON: Baseline YOLOv8s vs CropGuard-YOLO")
    print("=" * 90)
    print(table.to_string(index=False))
    print()

    # Generate plots
    logger.info("Generating comparison plots ...")
    plot_overall_comparison(baseline, modified, COMPARISON_DIR)
    plot_per_class_comparison(baseline, modified, COMPARISON_DIR)
    plot_radar_chart(baseline, modified, COMPARISON_DIR)

    logger.info(f"All comparison outputs saved to {COMPARISON_DIR}")


if __name__ == "__main__":
    main()
