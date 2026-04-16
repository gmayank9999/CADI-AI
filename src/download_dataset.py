"""
Download and prepare the CADI-AI dataset.
Supports download from HuggingFace (default, no API key) or Kaggle.

Usage:
    python src/download_dataset.py --source huggingface
    python src/download_dataset.py --source kaggle
"""

import os
import sys
import shutil
import logging
import argparse
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIGS_DIR = PROJECT_ROOT / "configs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "logs" / "download.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_huggingface(raw_dir: Path) -> Path:
    """Download CADI-AI from HuggingFace Hub."""
    from huggingface_hub import snapshot_download

    logger.info("Downloading from HuggingFace (KaraAgroAI/CADI-AI) ...")
    snapshot_download(
        repo_id="KaraAgroAI/CADI-AI",
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    logger.info(f"Download complete -> {raw_dir}")
    return raw_dir


def download_kaggle(raw_dir: Path) -> Path:
    """Download CADI-AI from Kaggle."""
    try:
        import kagglehub

        logger.info("Downloading from Kaggle via kagglehub ...")
        path = kagglehub.dataset_download("karaagroaiprojects/cadi-ai")
        # kagglehub caches to its own dir; copy to our raw_dir
        shutil.copytree(path, raw_dir, dirs_exist_ok=True)
    except ImportError:
        import subprocess

        logger.info("kagglehub not available, falling back to kaggle CLI ...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", "karaagroaiprojects/cadi-ai",
                "-p", str(raw_dir), "--unzip",
            ],
            check=True,
        )
    logger.info(f"Download complete -> {raw_dir}")
    return raw_dir


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def _find_source_dir(raw_dir: Path, split: str, data_type: str) -> Path | None:
    """Search common directory layouts for the given split/data_type."""
    candidates = [
        raw_dir / split / split / data_type,      # Kaggle: train/train/images
        raw_dir / split / data_type,               # HF:     train/images
        raw_dir / "Data" / split / split / data_type,
        raw_dir / "Data" / split / data_type,
    ]
    for c in candidates:
        if c.exists() and any(c.iterdir()):
            return c

    # Glob fallback
    for pattern in [f"{split}/*/{data_type}", f"{split}/{data_type}"]:
        matches = sorted(raw_dir.glob(pattern))
        if matches and matches[0].is_dir():
            return matches[0]
    return None


def _extract_zips(raw_dir: Path) -> None:
    """Extract any zip files found in raw_dir/Data/."""
    import zipfile

    data_subdir = raw_dir / "Data"
    if not data_subdir.exists():
        return
    for zf_path in data_subdir.glob("*.zip"):
        split_name = zf_path.stem  # train, val, test
        extract_to = data_subdir / split_name
        if extract_to.exists() and any(extract_to.iterdir()):
            logger.info(f"  {split_name}.zip already extracted, skipping")
            continue
        logger.info(f"  Extracting {zf_path.name} -> {extract_to}")
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zf_path, "r") as zf:
            zf.extractall(extract_to)
        logger.info(f"  {split_name}.zip extracted")


def prepare_dataset(raw_dir: Path) -> None:
    """Restructure raw download into a clean YOLO directory layout."""
    logger.info("Preparing dataset structure ...")

    # Extract zips first (HuggingFace downloads come as zip files)
    _extract_zips(raw_dir)

    for split in ("train", "val", "test"):
        for dt in ("images", "labels"):
            (DATA_DIR / split / dt).mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        for dt in ("images", "labels"):
            src = _find_source_dir(raw_dir, split, dt)
            if src is None:
                logger.warning(f"  Could not locate {split}/{dt} — skipping")
                continue
            dst = DATA_DIR / split / dt
            count = 0
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
                    count += 1
            logger.info(f"  {split}/{dt}: copied {count} files")

    # Summary
    logger.info("--- Dataset summary ---")
    for split in ("train", "val", "test"):
        n_img = len(list((DATA_DIR / split / "images").glob("*")))
        n_lbl = len(list((DATA_DIR / split / "labels").glob("*")))
        logger.info(f"  {split:>5s}: {n_img} images, {n_lbl} labels")


def create_dataset_yaml() -> Path:
    """Write configs/dataset.yaml with absolute path to data directory."""
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = CONFIGS_DIR / "dataset.yaml"

    config = {
        "path": str(DATA_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 3,
        "names": ["abiotic", "insect", "disease"],
    }

    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Dataset YAML written to {yaml_path}")
    return yaml_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download & prepare CADI-AI dataset")
    parser.add_argument(
        "--source",
        choices=["huggingface", "kaggle"],
        default="huggingface",
        help="Download source (default: huggingface)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download, only restructure existing raw data",
    )
    args = parser.parse_args()

    # Ensure log directory exists
    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

    raw_dir = DATA_DIR / "raw"

    if not args.skip_download:
        if raw_dir.exists() and any(raw_dir.iterdir()):
            logger.info("Raw data already exists. Use --skip-download to skip re-download.")
        if args.source == "huggingface":
            download_huggingface(raw_dir)
        else:
            download_kaggle(raw_dir)

    prepare_dataset(raw_dir)
    create_dataset_yaml()
    logger.info("Dataset preparation complete!")


if __name__ == "__main__":
    main()
