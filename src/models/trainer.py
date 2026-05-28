"""
Training pipeline for DentalUNet with MLflow experiment tracking.
Evaluates with IoU (segmentation) and AUROC (classification).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.unet import DentalUNet, DualHeadLoss

logger = logging.getLogger(__name__)


def compute_iou(
    preds: torch.Tensor, targets: torch.Tensor, n_classes: int, ignore_index: int = 0
) -> float:
    """Mean IoU across tooth classes, ignoring background."""
    pred_classes = preds.argmax(dim=1)
    ious = []
    for cls in range(1, n_classes):  # skip background=0
        pred_mask = pred_classes == cls
        tgt_mask = targets == cls
        intersection = (pred_mask & tgt_mask).sum().item()
        union = (pred_mask | tgt_mask).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return float(np.mean(ious)) if ious else 0.0


class DentalTrainer:
    """
    Encapsulates training, validation, and MLflow logging for DentalUNet.
    """

    def __init__(
        self,
        model: DentalUNet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: str = "cuda",
        checkpoint_dir: str = "checkpoints/",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = DualHeadLoss(
            seg_weight=config.get("seg_weight", 0.6),
            cls_weight=config.get("cls_weight", 0.4),
        )
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 1e-5),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get("epochs", 50),
            eta_min=1e-6,
        )
        self.best_iou = 0.0

    def train(self) -> None:
        mlflow.set_experiment(self.config.get("experiment_name", "dental-xray"))
        with mlflow.start_run(run_name=self.config.get("run_name", "unet_train")):
            mlflow.log_params(self.config)
            mlflow.log_param("model_params", sum(p.numel() for p in self.model.parameters()))

            for epoch in range(1, self.config.get("epochs", 50) + 1):
                train_metrics = self._train_epoch(epoch)
                val_metrics = self._val_epoch(epoch)

                self.scheduler.step()

                metrics = {**{f"train_{k}": v for k, v in train_metrics.items()},
                           **{f"val_{k}": v for k, v in val_metrics.items()},
                           "lr": self.scheduler.get_last_lr()[0]}
                mlflow.log_metrics(metrics, step=epoch)

                logger.info(
                    "Epoch %d/%d | Train Loss: %.4f | Val IoU: %.4f | Val AUROC: %.4f",
                    epoch, self.config["epochs"],
                    train_metrics["loss"], val_metrics["mean_iou"], val_metrics["auroc"],
                )

                if val_metrics["mean_iou"] > self.best_iou:
                    self.best_iou = val_metrics["mean_iou"]
                    ckpt_path = self.checkpoint_dir / "best_model.pt"
                    torch.save({"epoch": epoch, "state_dict": self.model.state_dict(),
                                "iou": self.best_iou}, str(ckpt_path))
                    mlflow.pytorch.log_model(self.model, artifact_path="model")
                    logger.info("  ↑ New best IoU: %.4f — saved to %s", self.best_iou, ckpt_path)

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = seg_loss_sum = cls_loss_sum = 0.0
        for batch in tqdm(self.train_loader, desc=f"Train {epoch}", leave=False):
            images = batch["image"].to(self.device)
            seg_targets = batch["mask"].to(self.device)
            cls_targets = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            seg_logits, cls_logits = self.model(images)
            loss, sub = self.criterion(seg_logits, seg_targets, cls_logits, cls_targets)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += sub["loss"]
            seg_loss_sum += sub["seg_loss"]
            cls_loss_sum += sub["cls_loss"]

        n = len(self.train_loader)
        return {"loss": total_loss / n, "seg_loss": seg_loss_sum / n, "cls_loss": cls_loss_sum / n}

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        all_cls_preds, all_cls_targets = [], []
        iou_scores = []
        total_loss = 0.0

        for batch in tqdm(self.val_loader, desc=f"Val   {epoch}", leave=False):
            images = batch["image"].to(self.device)
            seg_targets = batch["mask"].to(self.device)
            cls_targets = batch["labels"].to(self.device)

            seg_logits, cls_logits = self.model(images)
            loss, _ = self.criterion(seg_logits, seg_targets, cls_logits, cls_targets)
            total_loss += loss.item()

            iou = compute_iou(seg_logits.cpu(), seg_targets.cpu(), n_classes=self.model.seg_head.out_channels)
            iou_scores.append(iou)

            all_cls_preds.append(torch.sigmoid(cls_logits).cpu().numpy())
            all_cls_targets.append(cls_targets.cpu().numpy())

        preds_arr = np.concatenate(all_cls_preds)
        targets_arr = np.concatenate(all_cls_targets)

        try:
            auroc = roc_auc_score(targets_arr, preds_arr, average="macro", multi_output="raise")
        except ValueError:
            auroc = 0.0

        return {
            "loss": total_loss / len(self.val_loader),
            "mean_iou": float(np.mean(iou_scores)),
            "auroc": float(auroc),
        }
