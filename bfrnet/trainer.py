"""Custom model and trainer; adapted from the supplied server script."""
from __future__ import annotations

import math

import random

from copy import copy

from typing import Any

import numpy as np

import torch

import torch.nn as nn

from ultralytics.data import build_dataloader, build_yolo_dataset

from ultralytics.engine.trainer import BaseTrainer

from ultralytics.models import yolo

from ultralytics.nn.tasks import DetectionModel

from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK

from ultralytics.utils.loss import FeatureReconstructionLoss

from ultralytics.utils.patches import override_configs

from ultralytics.utils.plotting import plot_images, plot_labels

from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

from .schedule import far_weight

def update_far_weight(trainer):
    """Module-level callback compatible with trainer checkpoint serialization."""
    trainer._update_fr_weight(trainer.epoch)


class DetectionBFSAFRNeckModel(DetectionModel):
    """
    Detection Model with BFSA (Backbone) + FR (Neck).

    Architecture:
    - BFSA: In Backbone P3, P4 layers
    - FR: In Neck feature fusion layers
    - FAR provides an auxiliary training constraint
    """

    def loss(self, batch, preds=None):
        """Add the scalar auxiliary loss once; do not hide reconstruction errors."""
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        fr_dict = None
        if self.training:
            if not (isinstance(preds, tuple) and len(preds) == 2 and isinstance(preds[1], dict)):
                raise RuntimeError("Training requires DetectFR detection outputs and FAR features")
            det_preds, fr_dict = preds
        else:
            det_preds = preds[1] if isinstance(preds, tuple) else preds
        det_loss, items = self.criterion(det_preds, batch)
        total_loss = det_loss.sum()
        fr_item = items.new_zeros(())
        if self.training:
            if not hasattr(self, "fr_criterion") or not hasattr(self, "fr_weight"):
                raise RuntimeError("FAR loss/weight must be initialized by the custom trainer")
            fr_loss, _ = self.fr_criterion(fr_dict["reconstructed"], fr_dict["target"])
            total_loss = total_loss + self.fr_weight * fr_loss
            fr_item = fr_loss.detach()
        return total_loss, torch.cat((items, fr_item.reshape(1)))


class DetectionBFSAFRNeckTrainer(BaseTrainer):
    """Detection trainer with BFSA (Backbone) + FR (Neck)."""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        gs = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle:
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=self.args.workers if mode == "train" else self.args.workers * 2,
            shuffle=shuffle,
            rank=rank,
            drop_last=self.args.compile and mode == "train",
        )

    def preprocess_batch(self, batch: dict) -> dict:
        """Preprocesses a batch of images by scaling and converting to float."""
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type == "cuda")

        batch["img"] = batch["img"].float() / 255

        if self.args.multi_scale:
            imgs = batch["img"]
            sz = (
                random.randrange(int(self.args.imgsz * 0.5), int(self.args.imgsz * 1.5 + self.stride))
                // self.stride
                * self.stride
            )
            sf = sz / max(imgs.shape[2:])
            if sf != 1:
                ns = [math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]]
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs

        return batch

    def set_model_attributes(self):
        """Set model attributes including nc, names, and attach FR loss criterion."""
        self.model.nc = self.data["nc"]
        self.model.names = self.data["names"]
        self.model.args = self.args

        if not hasattr(self.model, "fr_criterion"):
            l1_weight = getattr(self.args, 'fr_l1_weight', 1.0)
            cosine_weight = getattr(self.args, 'fr_cosine_weight', 0.3)
            fr_weight = getattr(self.args, 'fr_weight', 0.5)

            self.model.fr_criterion = FeatureReconstructionLoss(
                l1_weight=l1_weight,
                cosine_weight=cosine_weight
            )

            self.model.fr_weight_base = fr_weight
            self.model.fr_weight = fr_weight * 0.1  # 初始权重 10%

            LOGGER.info("=" * 70)
            LOGGER.info("✅ BFSA (Backbone) + FR (Neck) initialized")
            LOGGER.info("=" * 70)
            LOGGER.info(f"📊 创新点 1: BFSA (Backbone P3, P4)")
            LOGGER.info(f"   - 语义 + 空间 + 边界特征建模")
            LOGGER.info(f"📊 创新点 2: FR (Neck 特征增强)")
            LOGGER.info(f"   - 位置: Neck 特征融合后")
            LOGGER.info(f"   - 功能: P5 → P3 特征重建")
            LOGGER.info(f"   - L1 weight: {l1_weight}")
            LOGGER.info(f"   - Cosine weight: {cosine_weight}")
            LOGGER.info(f"   - FR base weight: {fr_weight}")
            LOGGER.info(f"   - FR initial weight: {fr_weight * 0.1} (10%)")
            LOGGER.info("=" * 70)

        if not hasattr(self.model, "criterion"):
            self.model.criterion = self.model.init_criterion()

    def _update_fr_weight(self, epoch):
        """Update FAR on every epoch using the fixed planned training horizon."""
        model = unwrap_model(self.model)
        model.fr_weight = far_weight(epoch, self.args.epochs, model.fr_weight_base)
        LOGGER.info(f"FAR epoch={epoch}: lambda_FR={model.fr_weight:.6f}")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", update_far_weight)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DetectionBFSAFRNeckModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "fr_loss"
        return yolo.detect.DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def label_loss_items(self, loss_items=None, prefix="train"):
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(x), 5) for x in loss_items]
            return dict(zip(keys, loss_items))
        else:
            return keys

    def progress_string(self):
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def plot_training_samples(self, batch: dict[str, Any], ni: int) -> None:
        plot_images(
            labels=batch,
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )

    def plot_training_labels(self):
        boxes = np.concatenate([lb["bboxes"] for lb in self.train_loader.dataset.labels], 0)
        cls = np.concatenate([lb["cls"] for lb in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)

    def auto_batch(self):
        with override_configs(self.args, overrides={"cache": False}) as self.args:
            train_dataset = self.build_dataset(self.data["train"], mode="train", batch=16)
        max_num_obj = max(len(label["cls"]) for label in train_dataset.labels) * 4
        del train_dataset
        return super().auto_batch(max_num_obj)
