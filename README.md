# CropGuard-YOLO: Enhanced Object Detection for Cashew Disease Identification

**Deep Learning Course (CSE4007) — Assignment 2025-26**

## Project Overview

This project implements a **modified YOLO-based object detection architecture** (CropGuard-YOLO) for cashew crop disease identification using the CADI-AI dataset. The modified architecture introduces attention mechanisms, transformer fusion blocks, and enhanced multi-scale feature processing to improve upon baseline YOLOv8.

## Dataset: CADI-AI

- **Source**: [KaraAgro AI Foundation](https://www.kaggle.com/datasets/karaagroaiprojects/cadi-ai)
- **Images**: 4,736 high-resolution drone images (1600×1300 px)
- **Classes**: 3 — `abiotic` (13,960 instances), `disease` (7,032), `insect` (1,618)
- **Format**: YOLO (class_id, center_x, center_y, width, height — normalized)
- **Splits**: Train (3,788) | Validation (710) | Test (238)

## Architecture: CropGuard-YOLO

### Key Modifications over YOLOv8s:

1. **CBAM Attention in Backbone** (P3, P4, P5 stages)
   - Convolutional Block Attention Module for channel + spatial attention
   - Helps the model focus on disease-affected regions

2. **SE-Enhanced SPPF**
   - Squeeze-and-Excitation block after Spatial Pyramid Pooling
   - Better channel-wise feature recalibration at the bottleneck

3. **Transformer Fusion in Detection Head**
   - Efficient multi-head self-attention with spatial reduction
   - Captures long-range dependencies critical for varying-scale disease patterns

4. **Focal Loss for Class Imbalance**
   - `fl_gamma=2.0` to handle severe class imbalance (insect class is 8.6x underrepresented vs abiotic)

### Architecture Diagram

```
Input Image (640×640)
        │
┌───────┴───────┐
│   BACKBONE    │
│  CSPDarknet   │
│  + CBAM @P3   │
│  + CBAM @P4   │
│  + CBAM @P5   │
│  + SE-SPPF    │
└───────┬───────┘
        │
┌───────┴───────┐
│     NECK      │
│  PANet + TFB  │
│  (Transformer │
│   Fusion      │
│   Blocks)     │
└───────┬───────┘
        │
┌───────┴───────┐
│  DETECT HEAD  │
│  Multi-scale  │
│  P3/P4/P5     │
└───────────────┘
```

## Project Structure

```
DL_Assignment/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   └── dataset.yaml          # YOLO dataset configuration
├── src/
│   ├── __init__.py
│   ├── modules.py            # Custom NN modules (CBAM, SE, Transformer)
│   ├── download_dataset.py   # Dataset download & preparation
│   ├── explore_dataset.py    # Dataset EDA & visualization
│   ├── train_baseline.py     # Baseline YOLOv8s training
│   ├── train_modified.py     # CropGuard-YOLO training
│   ├── evaluate.py           # Model evaluation (mAP, mAR, PR, F1, IoU)
│   └── compare.py            # Baseline vs Modified comparison
├── results/                  # Tracked evaluation outputs & plots
│   ├── exploration/
│   ├── baseline/
│   ├── modified/
│   └── comparison/
├── data/                     # Dataset (gitignored)
├── runs/                     # Training runs (gitignored)
└── logs/                     # Training logs (gitignored)
```

## Quick Start

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python src/download_dataset.py --source huggingface
```

### 3. Explore Dataset
```bash
python src/explore_dataset.py
```

### 4. Train Baseline (YOLOv8s)
```bash
python src/train_baseline.py
```

### 5. Train Modified Model (CropGuard-YOLO)
```bash
python src/train_modified.py
```

### 6. Evaluate & Compare
```bash
python src/evaluate.py --model baseline
python src/evaluate.py --model modified
python src/compare.py
```

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| mAP@0.5 | Mean Average Precision at IoU=0.5 |
| mAP@0.5:0.95 | Mean Average Precision across IoU thresholds |
| mAR | Mean Average Recall |
| Precision | Per-class precision |
| Recall | Per-class recall |
| F1-Score | Per-class F1 score |
| PR Curve | Precision-Recall curve per class |
| IoU | Intersection over Union distribution |

## Hardware

- **GPU**: NVIDIA RTX A6000 (48 GB VRAM)
- **CUDA**: 12.8

## License

This project is for academic purposes (CSE4007 assignment).
