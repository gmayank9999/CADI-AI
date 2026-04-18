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

4. **Increased Classification Loss Weight**
   - `cls=1.0` (2x default) to handle severe class imbalance (insect class is 8.6x underrepresented vs abiotic)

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

## Results

### Overall Comparison (Test Set)

| Metric | Baseline (YOLOv8s) | CropGuard-YOLO | Change |
|---|---|---|---|
| mAP@0.5 | 0.5337 | 0.5603 | **+5.0%** |
| mAP@0.5:0.95 | 0.2125 | 0.2269 | **+6.8%** |
| Precision | 0.5807 | 0.6332 | **+9.0%** |
| Recall | 0.5271 | 0.5584 | **+5.9%** |
| F1-Score | 0.5524 | 0.5914 | **+7.1%** |

### Per-Class F1 Scores (Test Set)

| Class | Baseline | CropGuard-YOLO | Change |
|---|---|---|---|
| abiotic | 0.6050 | 0.6729 | **+11.2%** |
| insect | 0.5317 | 0.5254 | -1.2% |
| disease | 0.5206 | 0.5760 | **+10.7%** |

### Training Details

| | Baseline | CropGuard-YOLO |
|---|---|---|
| Parameters | 11.1M | 14.5M |
| GFLOPs | 28.4 | 34.3 |
| Epochs Trained | 72/100 | 75/100 |
| Best Val mAP50 | 0.5751 (ep 69) | 0.5725 (ep 55) |
| Early Stopped | Yes (patience=20) | Yes (patience=20) |

### Key Findings

- CropGuard-YOLO improves **overall mAP50 by +5%** and **F1 by +7.1%** over vanilla YOLOv8s
- Largest gains on **abiotic** (+11.2% F1) and **disease** (+10.7% F1) classes
- CBAM attention helps the model focus on disease-affected regions in drone imagery
- Transformer fusion captures long-range spatial dependencies across detection scales
- Slight trade-off on the minority **insect** class (-1.2% F1), likely due to its small representation (1,618 vs 13,960 instances)

## Hardware

- **GPU**: NVIDIA RTX A6000 (48 GB VRAM)
- **CUDA**: 12.8
- **Python**: 3.13.11 | **PyTorch**: 2.7.1+cu118 | **Ultralytics**: 8.4.38

## License

This project is for academic purposes (CSE4007 Deep Learning Assignment 2025-26).
