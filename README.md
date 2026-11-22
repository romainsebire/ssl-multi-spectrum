# Beyond Visible Spectrum: AI for Agriculture 2026 (Task 2)

> **Self-Supervised Learning for Crop Disease Classification from Sentinel-2 Satellite Imagery**

[![Competition](https://img.shields.io/badge/ICPR%202026-AgVision-blue)](https://han-research.gitlab.io/Agvision/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Task%202-20BEFF)](https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2026p2/overview)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Checkpoints-yellow)](https://huggingface.co/Samreth/ssl-checkpoints)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)](https://pytorch.org/)
[![Slides](https://img.shields.io/badge/Slides-PDF-B31B1B)](academic_project_presentation.pdf)

---

## Overview

This repository contains our solution for **Task 2** of the [Beyond Visible Spectrum: AI for Agriculture](https://han-research.gitlab.io/Agvision/) competition at **ICPR 2026**. The challenge focuses on leveraging Self-Supervised Learning (SSL) to boost crop disease classification from multi-spectral Sentinel-2 satellite imagery under severely limited labeled data (only 720 training samples across 4 classes).

We explored **two complementary SSL approaches**:

| Approach | SSL Method | Backbone | Kaggle Score |
|---|---|---|---:|
| **Approach A**: SimCLR + MAE (ViT-Small) | Contrastive Learning & Masked Autoencoders | ResNet-18 / ViT-Small | 62.5% |
| **Approach B**: SatMAE Continual Pretraining | Masked Autoencoders (domain-adapted) | ViT-Large (SatMAE) | **87.5%** |

**Best private leaderboard score: 87.5%** · Public leaderboard (full evaluation set): 75%

* **Project Presentation**: For a detailed academic overview of the project, see [academic_project_presentation.pdf](academic_project_presentation.pdf).

---

## Method

### Problem Setting

* **Input**: 10-band Sentinel-2 multi-spectral imagery (96x96 pixels per sample)
* **Task**: 4-class crop disease classification (Aphid, Blast, RPH, Rust)
* **Constraint**: Only 900 labeled samples (720 train / 180 val), severe class imbalance
* **Unlabeled data**: 127,727 Sentinel-2A satellite acquisitions across 24,964 locations (~124 GB)

#### Sample Imagery

| RGB | Near-Infrared (NIR) |
| :---: | :---: |
| ![Sample 1 RGB](sample_images/5bf370118f3043f1bbeafbb91bd78f32_RGB.png) | ![Sample 1 NIR](sample_images/5bf370118f3043f1bbeafbb91bd78f32_NIR.png) |
| ![Sample 2 RGB](sample_images/b6eeb2bfd281476883fc273b61133e60_RGB.png) | ![Sample 2 NIR](sample_images/b6eeb2bfd281476883fc273b61133e60_NIR.png) |

*Figure 1: Side-by-side comparison of RGB and Near-Infrared (NIR) bands for two sample satellite acquisitions in the agricultural dataset. NIR band visualization helps reveal vegetation density and health features.*

### Approach A: SimCLR + MAE with ViT-Small

A from-scratch SSL pipeline processing all 12 Sentinel-2 bands:

1. **SimCLR Pretraining**: Contrastive learning on the full unlabeled dataset (166k images) with a ResNet-18 backbone adapted for 12-channel input. Custom augmentations include random resized crops, flips, rotations, and Gaussian noise injection.
2. **MAE Pretraining**: A lightweight Masked Autoencoder with a ViT-Small encoder (384-dim, 12 layers), trained to reconstruct 75%-masked patches using Z-score normalization per band.
3. **Supervised Fine-Tuning**: Both the SimCLR (ResNet) and MAE (ViT) encoders are fine-tuned for classification with early stopping. Test-Time Augmentation (TTA) with 4 geometric transforms improves robustness.
4. **Ensemble**: Weighted soft voting between ViT (65%) and ResNet (35%) predictions.

### Approach B: SatMAE Continual Pretraining (ViT-Large)

A domain-adaptation approach building on the state-of-the-art SatMAE model:

1. **Starting Point**: [SatMAE ViT-Large](https://github.com/sustainlab-group/SatMAE) pretrained on fMoW-Sentinel for 199 epochs (329M parameters). The model processes spectral bands in groups:

   | Group | Bands | Description |
   |---|---|---|
   | Group 0 | B2, B3, B4, B8 | Visible + NIR |
   | Group 1 | B5, B6, B7, B8A | Red Edge + Narrow NIR |
   | Group 2 | B11, B12 | SWIR |

2. **Continual SSL Pretraining**: 80 epochs of MAE pretraining on the agricultural S2A dataset with:
   * **Partial freezing**: encoder blocks 0 to 5 frozen, blocks 6 to 23 trainable + full decoder
   * **Layer-wise Learning Rate Decay (LLRD)**: lower layers receive a smaller learning rate to prevent catastrophic forgetting
   * **Gradient clipping** and **cosine annealing** schedule with warmup
   * **SentinelNormalize**: per-band clipping to ±2σ, matching original SatMAE preprocessing
3. **Supervised Fine-Tuning**: Linear classifier head on the frozen encoder CLS token, with the last 4 blocks unfrozen. Uses **Focal Loss** with class-specific alpha weights to handle imbalance, and AdamW with cosine annealing.
4. **Inference**: TTA with horizontal flip, vertical flip, and double flip, averaging softmax probabilities.

### Data Preprocessing

Band statistics computed on the S2A agricultural dataset:

| Band | Mean | Std |
|---|---:|---:|
| B2 | 1451.57 | 2155.95 |
| B3 | 1714.90 | 2041.80 |
| B4 | 1955.16 | 2098.95 |
| B5 | 2295.86 | 2068.67 |
| B6 | 2822.04 | 1882.61 |
| B7 | 3054.89 | 1830.56 |
| B8 | 3181.44 | 1878.31 |
| B8A | 3217.62 | 1745.67 |
| B11 | 2697.60 | 1225.58 |
| B12 | 2123.05 | 1120.58 |

---

## Repository Structure

```text
ssl-multi-spectrum/
├── README.md
├── academic_project_presentation.pdf  # Academic project presentation slides (PDF)
├── best_model_submission.csv          # Final Kaggle submission (87.5%)
├── notebooks/
│   └── satmae_ssl_pipeline.ipynb      # Approach B: full SatMAE pipeline (Colab)
├── sample_images/                     # Sample satellite images (RGB vs NIR grid)
├── src/
│   ├── data/
│   │   ├── compute_band_stats.py      # Compute per-band mean/std from S2A data
│   │   ├── labeled_dataset.py         # Labeled Sentinel-2 dataset class
│   │   └── inspect_data.py            # Quick RGB preview of satellite samples
│   ├── models/
│   │   ├── simclr.py                  # SimCLR model + NT-Xent loss
│   │   └── mae_vit.py                 # MAE ViT-Small + ViT classifier
│   ├── training/
│   │   ├── train_ssl_simclr.py        # SimCLR self-supervised pretraining
│   │   ├── train_ssl_mae.py           # MAE self-supervised pretraining
│   │   ├── train_classifier_resnet.py # ResNet fine-tuning (from SimCLR)
│   │   └── train_classifier_vit.py    # ViT fine-tuning (from MAE)
│   └── inference/
│       ├── predict_resnet.py          # ResNet inference
│       ├── predict_vit.py             # ViT inference with TTA
│       └── ensemble.py                # Weighted soft voting ensemble
└── scripts/
    └── download_s2a.sh                # Download the 124 GB S2A dataset
```

---

## Reproducing Results

### Prerequisites

```text
Python >= 3.9
PyTorch >= 2.0
timm >= 0.3.2
rasterio
numpy
tqdm
scikit-learn
huggingface_hub
```

```bash
git clone https://github.com/romainsebire/ssl-multi-spectrum.git
cd ssl-multi-spectrum
```

### Approach A: SimCLR + MAE (Docker, NVIDIA T4)

**Hardware**: NVIDIA T4 GPU (16 GB VRAM), 1 TB storage (Docker container)

```bash
# 1. Download the unlabeled S2A dataset (~124 GB), extracted to data/s2a/
bash scripts/download_s2a.sh

# 2. Download the labeled Kaggle dataset and extract it:
#    https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2026p2/data
#    Place the extracted folders so the structure is:
#    data/labeled/ICPR02/kaggle/{Aphid,Blast,RPH,Rust,evaluation}/

# 3. SimCLR self-supervised pretraining (5 epochs, ~166k images)
python -m src.training.train_ssl_simclr

# 4. MAE self-supervised pretraining (10 epochs)
python -m src.training.train_ssl_mae

# 5. Fine-tune classifiers
python -m src.training.train_classifier_resnet
python -m src.training.train_classifier_vit

# 6. Generate predictions
python -m src.inference.predict_vit
python -m src.inference.ensemble
```

### Approach B: SatMAE Continual Pretraining (Google Colab, NVIDIA A100)

**Hardware**: NVIDIA A100 GPU via Google Colab

1. Open [notebooks/satmae_ssl_pipeline.ipynb](notebooks/satmae_ssl_pipeline.ipynb) in Google Colab.
2. Upload the S2A dataset and pretrained SatMAE checkpoint to Google Drive.
3. Run all cells sequentially. The notebook handles:
   * Cloning the [SatMAE repository](https://github.com/sustainlab-group/SatMAE)
   * Continual SSL pretraining (80 epochs with freezing strategy)
   * Fine-tuning with Focal Loss
   * TTA inference and submission generation

### Using Pretrained Checkpoints

The best SSL checkpoint and fine-tuned classifier are available on HuggingFace:

```python
from huggingface_hub import hf_hub_download

# SSL checkpoint (SatMAE continual pretraining, epoch 79)
ssl_ckpt = hf_hub_download(repo_id="Samreth/ssl-checkpoints", filename="ssl_ckpt_ep0079.pth")

# Fine-tuned classifier (best model)
classifier_ckpt = hf_hub_download(repo_id="Samreth/ssl-checkpoints", filename="best_model.pth")
```

---

## Results

### Approach A: SimCLR + MAE (ViT-Small)

| Model | Val Accuracy | Kaggle Score |
|---|---:|---:|
| SimCLR + ResNet-18 | 73.9% | 56.25% |
| MAE + ViT-Small | 82.2% | 62.5% |
| Ensemble (soft voting) | N/A | 62.5% |

**Observations**: The MAE/ViT pipeline clearly outperformed SimCLR/ResNet. The hard-vote ensemble brought no extra gain because ViT and ResNet disagreed on only 6 samples, and ViT was correct on all of them. Soft voting confirmed the same behavior.

### Approach B: SatMAE (ViT-Large)

| Stage | Details |
|---|---|
| SSL Pretraining | 80 epochs, final loss: 0.18 |
| Fine-Tuning | 25 epochs, best val F1: ~87% |
| **Kaggle (private)** | **87.5%** |
| Kaggle (public) | 75.0% |

**Key factors**: Starting from a strong pretrained SatMAE checkpoint (199 epochs on fMoW-Sentinel), domain-specific continual pretraining with a careful freezing strategy, Focal Loss for class imbalance, and spectral-group patch embeddings that exploit the physical structure of multi-spectral bands.

---

## References

* **SatMAE**: Cong, Y., et al. *SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery*. NeurIPS 2022. [arXiv:2207.08051](https://arxiv.org/abs/2207.08051) · [GitHub](https://github.com/sustainlab-group/SatMAE)
* **SimCLR**: Chen, T., et al. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020.
* **MAE**: He, K., et al. *Masked Autoencoders Are Scalable Vision Learners*. CVPR 2022.
* **Competition**: [Beyond Visible Spectrum: AI for Agriculture 2026 (ICPR 2026)](https://han-research.gitlab.io/Agvision/)

---

## Authors

**Romain Sebire**, **Kungsamreth Sok** & **Setthika Sun** (Advanced Deep Learning, IMT Mines Alès, 2026)

---

## License

This project was developed for the ICPR 2026 AgVision competition. The SatMAE pretrained weights are provided under their [original license](https://github.com/sustainlab-group/SatMAE).
