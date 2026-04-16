"""
Train Baseline YOLOv8s on CADI-AI dataset.

Usage:
    python src/train_baseline.py [--epochs 100] [--batch 32] [--imgsz 640]
"""

import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TeeStream:
    """Duplicate writes to both the original stream and a log file."""
    def __init__(self, original, log_file):
        self.original = original
        self.log_file = log_file

    def write(self, data):
        self.original.write(data)
        self.original.flush()
        if data.strip():  # only log non-empty lines
            self.log_file.write(data)
            self.log_file.flush()

    def flush(self):
        self.original.flush()
        self.log_file.flush()

    def fileno(self):
        return self.original.fileno()

    def isatty(self):
        return False


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train baseline YOLOv8s on CADI-AI")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=int, default=0, help="GPU device id")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    args = parser.parse_args()

    from ultralytics import YOLO

    dataset_yaml = str(PROJECT_ROOT / "configs" / "dataset.yaml")
    run_name = f"baseline_yolov8s_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Ensure log dir
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"{run_name}.log"

    # Add file handler for Python logging
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)

    # Redirect ALL stdout/stderr to log file (captures Ultralytics tqdm/rich output)
    log_file_handle = open(log_path, "a", encoding="utf-8")
    sys.stdout = TeeStream(sys.__stdout__, log_file_handle)
    sys.stderr = TeeStream(sys.__stderr__, log_file_handle)

    logger.info("=" * 60)
    logger.info("  Baseline YOLOv8s Training on CADI-AI")
    logger.info("=" * 60)
    logger.info(f"Epochs:    {args.epochs}")
    logger.info(f"Batch:     {args.batch}")
    logger.info(f"Image sz:  {args.imgsz}")
    logger.info(f"Device:    cuda:{args.device}")
    logger.info(f"Run name:  {run_name}")

    # Load pretrained YOLOv8s
    model = YOLO("yolov8s.pt")
    logger.info("YOLOv8s pretrained model loaded.")

    # Train
    results = model.train(
        data=dataset_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        save=True,
        save_period=10,         # checkpoint every 10 epochs
        project=str(PROJECT_ROOT / "runs"),
        name=run_name,
        pretrained=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        plots=True,
        device=args.device,
        workers=args.workers,
        seed=42,
        verbose=True,
    )

    logger.info("Baseline training complete!")
    logger.info(f"Results saved to: runs/{run_name}")

    # Validate on test set
    logger.info("Running test-set evaluation ...")
    test_results = model.val(
        data=dataset_yaml,
        split="test",
        project=str(PROJECT_ROOT / "runs"),
        name=f"{run_name}_test",
        plots=True,
        device=args.device,
    )

    logger.info("Test evaluation complete!")
    logger.info(f"  mAP50:     {test_results.box.map50:.4f}")
    logger.info(f"  mAP50-95:  {test_results.box.map:.4f}")

    # Restore stdout/stderr
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file_handle.close()


if __name__ == "__main__":
    main()
