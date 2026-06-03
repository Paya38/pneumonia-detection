# 🫁 Chest X-Ray Pneumonia Detection with CNN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch"/>
  <img src="https://img.shields.io/badge/Dataset-PneumoniaMNIST-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Task-Binary%20Classification-orange?style=for-the-badge"/>
</p>

A deep learning pipeline for detecting **pneumonia** from chest X-ray images using Convolutional Neural Networks (CNN). Built on the [PneumoniaMNIST](https://medmnist.com/) dataset with a focus on generalization — addressing class imbalance, overfitting, and medical-grade evaluation.

---

## 📌 Project Overview

| | |
|---|---|
| **Task** | Binary classification: Normal vs. Pneumonia |
| **Dataset** | PneumoniaMNIST (28×28 grayscale chest X-rays) |
| **Train / Val / Test** | 3,882 / 524 / 624 images |
| **Class Distribution** | Imbalanced — ~90% Pneumonia, ~10% Normal |
| **Framework** | PyTorch |
| **Evaluation** | Accuracy, ROC-AUC, Confusion Matrix |

---

## 🧠 Model Architecture

The main model (`PneumoniaCNN`) uses a 3-block convolutional architecture designed to balance accuracy and generalization:

```
Input (1×28×28)
    │
    ▼
[Block 1]  Conv2d(1→32) → BN → ReLU → Conv2d(32→32) → BN → ReLU → MaxPool → Dropout2d(0.10)
    │
    ▼
[Block 2]  Conv2d(32→64) → BN → ReLU → Conv2d(64→64) → BN → ReLU → MaxPool → Dropout2d(0.15)
    │
    ▼
[Block 3]  Conv2d(64→128) → BN → ReLU → MaxPool → Dropout2d(0.20)
    │
    ▼
Global Average Pooling  (128×3×3 → 128×1×1)
    │
    ▼
FC(128→64) → BN → ReLU → Dropout(0.5) → FC(64→2)
    │
    ▼
Output (2 classes)
```

### Three Architectures Compared

| Architecture | Layers | Params | Notes |
|---|---|---|---|
| **Lightweight** | 2 Conv blocks + GAP | ~15K | Fast, resource-efficient |
| **Standard** *(main)* | 3 Conv blocks + GAP | ~90K | Best accuracy/param tradeoff |
| **Deep** | 4 Conv blocks + GAP | ~200K | Most powerful, needs more data |

---

## 🛡️ Anti-Overfitting Techniques

The original model suffered from severe overfitting (Train Acc → 100%, large Train/Val gap). The following techniques were applied to fix it:

| Technique | Purpose |
|---|---|
| **Data Augmentation** | Random flip, rotation, translation on training images |
| **Spatial Dropout2d** | Drops entire feature map channels → prevents co-adaptation |
| **Global Average Pooling** | Replaces large FC layers → 10× fewer parameters |
| **Early Stopping** | Stops training when `val_loss` stops improving (patience=7) |
| **ReduceLROnPlateau** | Halves LR when validation plateaus |
| **Weight Decay (L2)** | `1e-3` regularization in Adam optimizer |
| **Class Weights in Loss** | Compensates for 90/10 class imbalance |

---

## 📊 Results

| Metric | Validation | Test |
|---|---|---|
| **Accuracy** | 95.04% | 88.62% |
| **ROC-AUC** | 99.40% | 96.35% |

> Full metrics, ROC curves, confusion matrices, and misclassified sample visualizations are available in the notebook.

---

## 🗂️ Project Structure

```
📦 pneumonia-detection/
 ┣ 📓 pneumonia_cnn.ipynb     ← Main notebook (all steps + outputs)
 ┣ 📂 pneumonia_mnist.npz     ← Dataset file (place here before running)
 ┗ 📄 README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Paya38/pneumonia-detection.git
cd pneumonia-detection
```

### 2. Install dependencies
```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

### 3. Add the dataset
Place `pneumonia_mnist.npz` in the project root directory.

### 4. Run the notebook
```bash
jupyter notebook pneumonia_cnn.ipynb
```

---

## ⚙️ Hyperparameters

All hyperparameters are defined in a single cell for easy tuning:

```python
BATCH_SIZE      = 64
LEARNING_RATE   = 3e-4
NUM_EPOCHS      = 30
WEIGHT_DECAY    = 1e-3
DROPOUT_RATE    = 0.5
PATIENCE        = 7       # Early Stopping
USE_AUGMENTATION = True
```

---

## 📋 Notebook Structure

| # | Section | Description |
|---|---|---|
| 1 | **Data Loading** | Load `.npz`, convert to tensors, Z-score normalization |
| 2 | **Data Analysis** | Sample visualization, class distribution, texture analysis |
| 3 | **CNN Design** | Architecture with anti-overfitting components |
| 4 | **Training** | Adam + LR Scheduler + Early Stopping |
| 5 | **Evaluation** | Accuracy, ROC-AUC, Classification Report |
| 6 | **Performance Analysis** | Loss curves, confusion matrix, misclassified samples |
| 7 | **BatchNorm Study** *(bonus)* | BN vs. No-BN comparison with report |
| 8 | **Architecture Comparison** *(bonus)* | Lightweight vs. Standard vs. Deep |

---

## 💡 Key Findings

- **Low resolution (28×28) does NOT significantly hurt accuracy** — CNN features capture texture patterns (opacity, consolidation) even at small scales
- **Global Average Pooling** was the single most effective change against overfitting — reducing the FC layer from 1,152 to 128 inputs
- **Spatial Dropout2d** outperforms standard Dropout in convolutional layers for medical imaging tasks
- **Class weighting** in the loss function is essential given the 90/10 imbalance

---

## 📚 References

- [MedMNIST v2 — Yang et al., 2023](https://medmnist.com/)
- [Batch Normalization — Ioffe & Szegedy, 2015](https://arxiv.org/abs/1502.03167)
- [Network In Network (GAP) — Lin et al., 2013](https://arxiv.org/abs/1312.4400)

---

<p align="center">Made with ❤️ for medical AI research</p>
