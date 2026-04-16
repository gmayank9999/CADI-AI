"""
Comprehensive Model Evaluation on CADI-AI.

Computes: mAP@0.5, mAP@0.5:0.95, mAR, per-class Precision/Recall/F1,
PR curves, confusion matrix, and IoU distribution.

Usage:
    python src/evaluate.py --model baseline --weights runs/<run>/weights/best.pt
    python src/evaluate.py --model modified --weights runs/<run>/weights/best.pt
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CLASS_NAMES = ["abiotic", "insect", "disease"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def find_latest_run(model_type: str) -> Path | None:
    """Find the latest training run for a given model type."""
    runs_dir = PROJECT_ROOT / "runs"
    if not runs_dir.exists():
        return None
    prefix = "baseline_yolov8s" if model_type == "baseline" else "cropguard_yolo"
    candidates = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith(prefix)],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        best_pt = candidates[0] / "weights" / "best.pt"
        if best_pt.exists():
            return best_pt
    return None


def evaluate_model(weights_path: str, model_type: str, split: str = "test"):
    """Run evaluation and return results dict."""
    # Ensure custom modules are importable for modified model
    if model_type == "modified":
        from src.modules import (
            CBAM, SEBlock, TransformerFusionBlock,
            C2fCBAM, SPPFWithSE, C2fTransformer,
        )

    from ultralytics import YOLO

    dataset_yaml = str(PROJECT_ROOT / "configs" / "dataset.yaml")
    output_dir = PROJECT_ROOT / "results" / model_type
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading model from: {weights_path}")
    model = YOLO(weights_path)

    logger.info(f"Evaluating on {split} set ...")
    results = model.val(
        data=dataset_yaml,
        split=split,
        project=str(output_dir),
        name=f"eval_{split}",
        plots=True,
        device=0,
        verbose=True,
    )

    # ----- Extract metrics -----
    metrics = {
        "model": model_type,
        "weights": str(weights_path),
        "split": split,
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "mean_precision": float(results.box.mp),
        "mean_recall": float(results.box.mr),
    }

    # Per-class metrics
    per_class = {}
    for i, cls_name in enumerate(CLASS_NAMES):
        if i < len(results.box.ap50):
            p = float(results.box.p[i]) if i < len(results.box.p) else 0
            r = float(results.box.r[i]) if i < len(results.box.r) else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            per_class[cls_name] = {
                "AP50": float(results.box.ap50[i]),
                "AP50_95": float(results.box.ap[i]) if i < len(results.box.ap) else 0,
                "precision": p,
                "recall": r,
                "f1": f1,
            }
    metrics["per_class"] = per_class

    # mAR (mean average recall) - compute from per-class recall
    recalls = [v["recall"] for v in per_class.values()]
    metrics["mAR"] = float(np.mean(recalls)) if recalls else 0.0

    # Mean F1
    f1s = [v["f1"] for v in per_class.values()]
    metrics["mean_f1"] = float(np.mean(f1s)) if f1s else 0.0

    # Save metrics JSON
    metrics_path = output_dir / f"metrics_{split}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # ----- Print summary -----
    logger.info("=" * 50)
    logger.info(f"  {model_type.upper()} Evaluation Results ({split})")
    logger.info("=" * 50)
    logger.info(f"  mAP@0.5:      {metrics['mAP50']:.4f}")
    logger.info(f"  mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
    logger.info(f"  Precision:     {metrics['mean_precision']:.4f}")
    logger.info(f"  Recall:        {metrics['mean_recall']:.4f}")
    logger.info(f"  mAR:           {metrics['mAR']:.4f}")
    logger.info(f"  F1 (mean):     {metrics['mean_f1']:.4f}")
    logger.info("")
    logger.info("  Per-class metrics:")
    for cls_name, cls_metrics in per_class.items():
        logger.info(
            f"    {cls_name:>10s}: AP50={cls_metrics['AP50']:.4f}  "
            f"P={cls_metrics['precision']:.4f}  "
            f"R={cls_metrics['recall']:.4f}  "
            f"F1={cls_metrics['f1']:.4f}"
        )

    # ----- Generate additional plots -----
    generate_f1_bar_chart(per_class, model_type, output_dir)

    return metrics


def generate_f1_bar_chart(per_class: dict, model_type: str, output_dir: Path):
    """Bar chart of per-class F1 scores."""
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = list(per_class.keys())
    f1_scores = [per_class[c]["f1"] for c in classes]
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    bars = ax.bar(classes, f1_scores, color=colors[:len(classes)], edgecolor="black")
    ax.set_ylabel("F1 Score")
    ax.set_title(f"{model_type.upper()} — Per-Class F1 Score")
    ax.set_ylim(0, 1.0)
    for bar, v in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / "f1_per_class.png", dpi=150)
    plt.close()
    logger.info(f"  -> f1_per_class.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on CADI-AI")
    parser.add_argument("--model", choices=["baseline", "modified"], required=True)
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to model weights (auto-detect if not provided)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()

    if args.weights:
        weights_path = args.weights
    else:
        weights_path = find_latest_run(args.model)
        if weights_path is None:
            logger.error(f"No training run found for '{args.model}'. Train the model first.")
            sys.exit(1)
        logger.info(f"Auto-detected weights: {weights_path}")

    evaluate_model(weights_path, args.model, args.split)


if __name__ == "__main__":
    main()
