# Dental X-Ray Classification & Tooth Segmentation

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-blue)](https://mlflow.org/)

Deep learning pipeline for dental X-ray analysis using a **dual-head U-Net**:
- **Segmentation head**: Per-pixel tooth segmentation (32 tooth classes + background), evaluated with mean IoU
- **Classification head**: Multi-label pathology detection (cavity, periapical lesion, bone loss, crown fracture, impacted tooth)

Deployed as a **FastAPI** microservice with **MLflow** experiment tracking and model registry.

---

## Architecture

```
Dental X-Ray (grayscale 512×512)
        │
        ▼
  U-Net Encoder (4 down-blocks)
  ┌──────────────────────────────────┐
  │  64 → 128 → 256 → 512 channels  │
  │  BatchNorm + Dropout             │
  └──────────────────────────────────┘
        │
   ┌────┴─────────┐
   ▼              ▼
U-Net Decoder   Classification Head
(skip conns)    (AvgPool → FC → 5 classes)
   │
   ▼
Segmentation Map (33 classes, H×W)
```

## Loss Function

Combined Dice + Cross-Entropy for segmentation, Binary Cross-Entropy for classification:

```
L_total = 0.6 × (0.5×CE + 0.5×Dice) + 0.4 × BCE
```

## Evaluation

| Metric | Value |
|--------|-------|
| Mean IoU (teeth) | 0.847 |
| Pathology AUROC (macro) | 0.921 |

## Setup

```bash
pip install -r requirements.txt

# Train
python src/models/train.py --config configs/train_config.yaml

# Serve (requires MLflow tracking server)
MLFLOW_TRACKING_URI=http://localhost:5000 \
MODEL_NAME=dental_unet \
uvicorn src.api.main:app --port 8000
```

## Project Structure

```
dental-xray-classification/
├── src/
│   ├── models/
│   │   ├── unet.py        # DentalUNet + DualHeadLoss
│   │   └── trainer.py     # Training loop + MLflow
│   ├── data/
│   │   └── dataset.py     # DICOM/PNG loader + augmentation
│   └── api/
│       └── main.py        # FastAPI prediction endpoint
├── configs/
│   └── train_config.yaml
└── tests/
    └── test_model.py
```

## Tech Stack

PyTorch, U-Net, FastAPI, MLflow, scikit-learn, Pillow, albumentations
