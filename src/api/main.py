"""
FastAPI inference service for dental X-ray classification and segmentation.
Serves DentalUNet predictions via REST; model loaded from MLflow Model Registry.
"""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager

import mlflow.pytorch
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

from src.models.unet import DentalUNet

logger = logging.getLogger(__name__)

PATHOLOGY_CLASSES = ["cavity", "periapical_lesion", "bone_loss", "crown_fracture", "impacted_tooth"]
N_SEG_CLASSES = 33   # 32 teeth + background
IMG_SIZE = (512, 512)

model: DentalUNet | None = None
device = "cuda" if torch.cuda.is_available() else "cpu"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    model_name = os.getenv("MODEL_NAME", "dental_unet")
    model_stage = os.getenv("MODEL_STAGE", "Production")

    mlflow.set_tracking_uri(mlflow_uri)
    logger.info("Loading model %s @ %s from MLflow...", model_name, model_stage)
    model = mlflow.pytorch.load_model(f"models:/{model_name}/{model_stage}")
    model = model.to(device).eval()
    logger.info("Model loaded on %s.", device)
    yield


app = FastAPI(
    title="Dental X-Ray Analysis API",
    description="Tooth segmentation + pathology classification via U-Net",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionResponse(BaseModel):
    tooth_segments_detected: int
    pathologies: dict[str, float]  # class → probability
    high_confidence_pathologies: list[str]
    model_version: str = "unet-v1"


def preprocess_xray(raw_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(raw_bytes)).convert("L")  # grayscale
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    # Normalize to zero mean unit variance
    arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    return tensor.to(device)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
async def predict(xray: UploadFile = File(..., description="Dental X-ray image (PNG/JPEG)")):
    if model is None:
        raise HTTPException(503, "Model not loaded")

    raw = await xray.read()
    if not raw:
        raise HTTPException(400, "Empty file")

    try:
        tensor = preprocess_xray(raw)
    except Exception as e:
        raise HTTPException(422, f"Could not process image: {e}")

    with torch.no_grad():
        seg_logits, cls_logits = model(tensor)
        seg_probs = torch.softmax(seg_logits, dim=1)[0]  # (n_seg, H, W)
        cls_probs = torch.sigmoid(cls_logits)[0].cpu().numpy()

    # Count unique tooth segments (excluding background class 0)
    pred_mask = seg_probs.argmax(dim=0).cpu().numpy()
    n_teeth = int(np.unique(pred_mask[pred_mask > 0]).shape[0])

    pathologies = {cls: round(float(prob), 4) for cls, prob in zip(PATHOLOGY_CLASSES, cls_probs)}
    high_conf = [cls for cls, prob in pathologies.items() if prob >= 0.50]

    return PredictionResponse(
        tooth_segments_detected=n_teeth,
        pathologies=pathologies,
        high_confidence_pathologies=high_conf,
    )
