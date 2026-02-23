# Semantic-Aware Image Downscaling (SAD): Test-Time Optimization for Edge Vision

**Status:** Phase II - Domain Adaptation (VisDrone)
**Target Venue:** CVPR 2026 / ICCV 2026

---

## 📖 Project Overview

Visual data in edge environments is often downscaled to save bandwidth, but standard methods (Bicubic, JPEG, WebP) are "Task-Agnostic," destroying semantic boundaries critical for AI. We propose **Semantic-Aware Downscaling (SAD)**.

By distilling the "universal visual features" of **DINOv2-Large** into a lightweight **Swin-Transformer Student** equipped with a **Mixture-of-Experts (MoE)** bottleneck, we generate a 96x96 pixel grid optimized for machine readability rather than human smoothness.

---

## 📂 Repository Structure

```text
├── src/
│   ├── dataset.py            # Custom PyTorch DataLoaders for VisDrone/COCO
│   ├── loss.py               # DINOv2 Feature Distillation & Edge Loss functions
│   ├── model.py              # Swin-Transformer Student Architecture
│   └── model2.py             # Mixture-of-Experts (MoE) routing bottleneck
├── compare_results.py        # Script for PSNR/SSIM baseline comparisons
├── evaluation_metric.py      # Core metrics (mIoU, Top-1 Accuracy)
├── kaggle.py                 # Automated VisDrone dataset downloader
├── sanity_check.py           # Quick environment and tensor shape verification
├── test_visualization.py     # Generates side-by-side Bicubic vs. SLA visual proofs
├── train.py                  # Main training loop (Knowledge Distillation)
└── requirements.txt          # Python dependencies
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites

- **OS:** Linux or Windows (WSL2 highly recommended)
- **Python:** 3.8 to 3.10
- **Hardware:** CUDA-enabled GPU (Required for DINOv2-Large teacher)

### 2. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```

### 3. Set Up Virtual Environment

```bash
python -m venv venv

# On Windows (PowerShell):
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 📊 Data Preparation (VisDrone)

Because this model requires complex aerial edge-data, we train on the **VisDrone 2019 Dataset**. The data folder is ignored by git due to size, so you must download it locally.

1. Ensure you have your Kaggle credentials configured (`kaggle.json` or environment variables).
2. Run the included downloader script:

```bash
python kaggle.py
```

3. Move the downloaded images into the `data/` directory so the structure looks like this:

```text
data/
└── visdrone/
    ├── VisDrone2019-DET-train/
    └── VisDrone2019-DET-val/
```

---

## 🚀 Usage

### Training the SLA Student

To begin distilling the DINOv2-Large teacher into the Swin-Student, run the training loop. Make sure your `IMG_DIR` path inside `train.py` points to your downloaded VisDrone dataset.

```bash
python train.py
```

> **Note:** Checkpoints will be saved automatically as `sla_student_model.pth`.

### Evaluating & Visualizing Results

To run the "Vision Trifecta" evaluation (Segmentation mIoU, Classification Match, and Human PSNR) and generate a side-by-side visual comparison against the Bicubic baseline:

```bash
python test_visualization.py
```

Outputs will be saved as `result_sla_multitask.jpg` in your root directory.