# CropGuard-YOLO: Enhanced Object Detection for Cashew Disease Identification

**Deep Learning (CSE4007) — Assignment Report**
**Student**: Mayank Gupta
**Date**: April 2026

---

## 1. Introduction

This report presents **CropGuard-YOLO**, a modified YOLOv8s architecture designed for cashew crop disease identification using the CADI-AI dataset. The dataset consists of 4,736 high-resolution drone images annotated with bounding boxes for three disease/stress categories: **abiotic** (environmental stress), **insect** (pest damage), and **disease** (pathological infections).

### Motivation

Agricultural pest and disease detection from drone imagery is challenging due to:
- **Class imbalance**: 8.63× difference between the most frequent (abiotic: 13,960 instances) and rarest (insect: 1,618 instances) classes
- **Variable object scales**: Disease symptoms present across wide scale ranges in high-resolution imagery
- **Visual similarity**: Different disease categories share visual features, making discrimination difficult

---

## 2. Dataset Analysis

### 2.1 Dataset Overview

| Property | Value |
|---|---|
| Source | CADI-AI (KaraAgro AI Foundation) |
| Total Images | 4,736 |
| Resolution | 1600 × 1300 px (drone imagery) |
| Format | YOLO (normalized bounding boxes) |
| Train / Val / Test | 3,788 / 710 / 238 |

### 2.2 Class Distribution

| Class | Instances | Proportion |
|---|---|---|
| abiotic | 13,960 | 61.7% |
| disease | 7,032 | 31.1% |
| insect | 1,618 | 7.2% |

The class imbalance ratio (max/min) is **8.63×**, with the insect class being severely underrepresented. This motivated our use of a higher classification loss weight (cls=1.0 vs the default 0.5).

### 2.3 Exploratory Data Analysis

Seven EDA visualizations were generated (see `results/exploration/`):
1. **Class frequency bar chart** — reveals imbalance
2. **Bounding box center scatter plots** — spatial distribution of annotations
3. **Box size distributions** — scale variation per class
4. **Images-per-class histogram** — annotation density
5. **Aspect ratio distributions** — box shape characteristics
6. **Box area distributions** — fine vs coarse-grained objects
7. **Annotation heatmap** — spatial density of objects in images

---

## 3. Methodology

### 3.1 Baseline: YOLOv8s

We use YOLOv8s (small) as our baseline detector with pretrained COCO weights. The architecture consists of a CSPDarknet backbone, PANet neck with multi-scale feature fusion, and a decoupled detection head operating at P3/P4/P5 scales.

| Property | Value |
|---|---|
| Parameters | 11.1M |
| GFLOPs | 28.4 |
| Optimizer | SGD (lr=0.01, momentum=0.937) |
| Image Size | 640 × 640 |
| Batch Size | 32 |
| Augmentation | Mosaic, flip, HSV, erasing, scale |

### 3.2 CropGuard-YOLO: Modified Architecture

CropGuard-YOLO extends YOLOv8s with three structural modifications:

#### 3.2.1 CBAM Attention in Backbone (P3, P4, P5)

**Convolutional Block Attention Module (CBAM)** is applied after C2f blocks at the P3, P4, and P5 feature scales in the backbone. CBAM consists of:
- **Channel Attention**: Squeeze via global average + max pooling → shared MLP → sigmoid gating
- **Spatial Attention**: Channel-wise max + avg pooling → 7×7 conv → sigmoid gating

This enables the backbone to selectively attend to disease-related channels and spatial regions.

#### 3.2.2 SE-Enhanced SPPF

A **Squeeze-and-Excitation (SE)** block is added after the Spatial Pyramid Pooling - Fast (SPPF) module at the backbone bottleneck. SE performs global average pooling → dimensionality reduction → expansion → sigmoid channel gating, providing adaptive channel recalibration at the network's deepest representation.

#### 3.2.3 Transformer Fusion in Detection Head

All four C2f blocks in the detection head (layers 12, 15, 18, 21) are augmented with **Efficient Multi-Head Self-Attention** with spatial reduction:
- Spatial reduction via strided convolution (sr_ratio=2 for channels≤256, sr_ratio=1 for 512ch)
- 4-head self-attention with residual connection
- Feed-forward network with GELU activation and BatchNorm

This captures long-range spatial dependencies across the detection head's multi-scale features.

#### 3.2.4 Increased Classification Loss Weight

The classification loss weight is set to `cls=1.0` (2× the default 0.5) to improve learning on minority classes given the 8.63× class imbalance.

### 3.3 Model Summary

| Property | Baseline (YOLOv8s) | CropGuard-YOLO |
|---|---|---|
| Parameters | 11,136,761 | 14,504,479 |
| Trainable Parameters | 11,136,745 | 14,504,463 |
| GFLOPs | 28.4 | 34.3 |
| Additional Modules | — | 3× CBAM, 1× SE, 4× TransformerFusion |

### 3.4 Training Configuration

Both models were trained with identical hyperparameters (except cls weight):

| Hyperparameter | Baseline | CropGuard-YOLO |
|---|---|---|
| Epochs | 100 (early stop) | 100 (early stop) |
| Patience | 20 | 20 |
| Batch Size | 32 | 32 |
| Image Size | 640 | 640 |
| Optimizer | SGD | SGD |
| Learning Rate | 0.01 → 0.0001 | 0.01 → 0.0001 |
| Weight Decay | 0.0005 | 0.0005 |
| Warmup Epochs | 3 | 3 |
| Box Loss Weight | 7.5 | 7.5 |
| Cls Loss Weight | 0.5 | **1.0** |
| DFL Loss Weight | 1.5 | 1.5 |
| Seed | 42 | 42 |

### 3.5 Implementation Details

- **Callback-based modification**: Ultralytics rebuilds the model from YAML during `model.train()`, so CropGuard modifications are applied via an `on_pretrain_routine_end` callback that wraps model layers in-place after the trainer initializes.
- **Post-modification setup**: After wrapping layers, the optimizer is rebuilt to include new parameters, the LR scheduler is reconfigured, and the EMA (Exponential Moving Average) model is reinitialized with updated state dict keys.
- **Device handling**: New attention/transformer modules are explicitly moved to the model's device to avoid CPU/GPU tensor mismatches during AMP training.

---

## 4. Results

### 4.1 Training Curves

| | Baseline | CropGuard-YOLO |
|---|---|---|
| Epochs Trained | 72/100 | 75/100 |
| Best Epoch | 69 | 55 |
| Best Val mAP50 | 0.5751 | 0.5725 |
| Training Time | ~2.2 hours | ~3.3 hours |

Both models early-stopped (patience=20), indicating convergence. CropGuard-YOLO converged faster (best at epoch 55 vs 69).

### 4.2 Test Set Results

#### Overall Metrics

| Metric | Baseline (YOLOv8s) | CropGuard-YOLO | Δ | Change |
|---|---|---|---|---|
| **mAP@0.5** | 0.5337 | 0.5603 | +0.0267 | **+5.0%** |
| **mAP@0.5:0.95** | 0.2125 | 0.2269 | +0.0144 | **+6.8%** |
| **Precision** | 0.5807 | 0.6332 | +0.0525 | **+9.0%** |
| **Recall** | 0.5271 | 0.5584 | +0.0313 | **+5.9%** |
| **F1-Score** | 0.5524 | 0.5914 | +0.0390 | **+7.1%** |

CropGuard-YOLO outperforms the baseline across all aggregate metrics.

#### Per-Class Results

| Class | Metric | Baseline | CropGuard-YOLO | Change |
|---|---|---|---|---|
| **abiotic** | AP@0.5 | 0.6038 | 0.6624 | **+9.7%** |
| | Precision | 0.6505 | 0.7744 | **+19.1%** |
| | Recall | 0.5655 | 0.5949 | +5.2% |
| | F1 | 0.6050 | 0.6729 | **+11.2%** |
| **insect** | AP@0.5 | 0.5072 | 0.4961 | -2.2% |
| | Precision | 0.5460 | 0.5526 | +1.2% |
| | Recall | 0.5181 | 0.5007 | -3.4% |
| | F1 | 0.5317 | 0.5254 | -1.2% |
| **disease** | AP@0.5 | 0.4900 | 0.5226 | **+6.6%** |
| | Precision | 0.5457 | 0.5727 | +4.9% |
| | Recall | 0.4977 | 0.5794 | **+16.4%** |
| | F1 | 0.5206 | 0.5760 | **+10.7%** |

### 4.3 Inference Speed

| | Baseline | CropGuard-YOLO |
|---|---|---|
| Inference (ms/img) | 6.5 | 19.7 |
| Postprocess (ms/img) | 3.9 | 4.2 |

CropGuard-YOLO is ~3× slower at inference due to the additional attention and transformer modules. This is an acceptable trade-off for improved accuracy in an agricultural monitoring context where real-time speed is not critical.

---

## 5. Analysis & Discussion

### 5.1 Where CropGuard-YOLO Excels

- **Abiotic stress detection** (+11.2% F1): The CBAM attention mechanism in the backbone helps the model focus on diffuse environmental stress patterns that are spread across large leaf areas. The +19.1% precision gain indicates far fewer false positives.
- **Disease detection** (+10.7% F1): The transformer fusion blocks in the detection head help capture long-range spatial relationships between disease symptoms. The +16.4% recall improvement suggests the model finds more disease instances.

### 5.2 Where CropGuard-YOLO Struggles

- **Insect detection** (-1.2% F1): The insect class has only 1,618 instances (7.2% of all annotations). Despite the increased cls loss weight, this class sees a minor regression. The attention mechanisms may amplify features for majority classes at the expense of the minority.

### 5.3 Architectural Contribution Analysis

| Modification | Primary Benefit | Evidence |
|---|---|---|
| CBAM (backbone) | Spatial focus on affected regions | +19.1% precision on abiotic |
| SE-SPPF (bottleneck) | Channel recalibration | Improved feature quality at deepest level |
| Transformer (head) | Long-range dependencies | +16.4% disease recall (captures scattered symptoms) |
| cls=1.0 | Minority class handling | Insect recall trades off slightly for disease gains |

### 5.4 Limitations

1. The insect minority class shows slight regression — future work could explore class-specific loss weighting or oversampling
2. Inference speed is 3× slower — knowledge distillation or pruning could address this
3. Single dataset evaluation — generalization to other crop types is untested

---

## 6. Reproducibility

### Checkpoints

All checkpoints are saved in `runs/` (10-epoch intervals + best + last):
- Baseline: `runs/baseline_yolov8s_20260416_192753/weights/`
- CropGuard-YOLO: `runs/cropguard_yolo_20260417_131445/weights/`

### Logging

Full training logs (every epoch's metrics, losses, learning rates) are saved in `logs/`:
- `logs/baseline_yolov8s_20260416_192753.log`
- `logs/cropguard_yolo_20260417_131445.log`

### Git History

The project maintains a comprehensive git history with meaningful commits tracking every stage from setup through training to evaluation.

---

## 7. Conclusion

CropGuard-YOLO demonstrates that integrating attention mechanisms (CBAM, SE) and transformer self-attention into the YOLOv8s architecture yields consistent improvements for agricultural disease detection:

- **+5.0%** mAP@0.5 and **+7.1%** F1-score over vanilla YOLOv8s
- Strong gains on abiotic (+11.2%) and disease (+10.7%) F1 scores
- 14.5M parameters (30% more than baseline 11.1M) with 34.3 GFLOPs (21% more)

The modifications are lightweight, preserve pretrained backbone weights, and can be applied to any YOLOv8 variant via the callback-based integration approach.

---

## References

1. Jocher, G. et al. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics
2. Woo, S. et al. (2018). CBAM: Convolutional Block Attention Module. ECCV.
3. Hu, J. et al. (2018). Squeeze-and-Excitation Networks. CVPR.
4. Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.
5. KaraAgro AI Foundation. CADI-AI Dataset. https://huggingface.co/datasets/KaraAgroAI/CADI-AI
