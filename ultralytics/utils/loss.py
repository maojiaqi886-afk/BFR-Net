# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.metrics import OKS_SIGMA
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast

from .metrics import bbox_iou, probiou
from .tal import bbox2dist


class VarifocalLoss(nn.Module):
    """
    Varifocal loss by Zhang et al.

    Implements the Varifocal Loss function for addressing class imbalance in object detection by focusing on
    hard-to-classify examples and balancing positive/negative samples.

    Attributes:
        gamma (float): The focusing parameter that controls how much the loss focuses on hard-to-classify examples.
        alpha (float): The balancing factor used to address class imbalance.

    References:
        https://arxiv.org/abs/2008.13367
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        """Initialize the VarifocalLoss class with focusing and balancing parameters."""
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_score: torch.Tensor, gt_score: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Compute varifocal loss between predictions and ground truth."""
        weight = self.alpha * pred_score.sigmoid().pow(self.gamma) * (1 - label) + gt_score * label
        with autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)
                .sum()
            )
        return loss


class FocalLoss(nn.Module):
    """
    Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5).

    Implements the Focal Loss function for addressing class imbalance by down-weighting easy examples and focusing
    on hard negatives during training.

    Attributes:
        gamma (float): The focusing parameter that controls how much the loss focuses on hard-to-classify examples.
        alpha (torch.Tensor): The balancing factor used to address class imbalance.
    """

    def __init__(self, gamma: float = 1.5, alpha: float = 0.25):
        """Initialize FocalLoss class with focusing and balancing parameters."""
        super().__init__()
        self.gamma = gamma
        self.alpha = torch.tensor(alpha)

    def forward(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """Calculate focal loss with modulating factors for class imbalance."""
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = pred.sigmoid()  # prob from logits
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= modulating_factor
        if (self.alpha > 0).any():
            self.alpha = self.alpha.to(device=pred.device, dtype=pred.dtype)
            alpha_factor = label * self.alpha + (1 - label) * (1 - self.alpha)
            loss *= alpha_factor
        return loss.mean(1).sum()


class DFLoss(nn.Module):
    """Criterion class for computing Distribution Focal Loss (DFL)."""

    def __init__(self, reg_max: int = 16) -> None:
        """Initialize the DFL module with regularization maximum."""
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return sum of left and right DFL losses from https://ieeexplore.ieee.org/document/9792391."""
        target = target.clamp_(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """Criterion class for computing training losses for bounding boxes."""

    def __init__(
        self,
        reg_max: int = 16,
        iou_type: str = "ciou",
        wiou_alpha: float = 1.9,
        wiou_delta: float = 3.0,
        wiou_momentum: float = 0.999,
    ):
        """Initialize the BboxLoss module with regularization maximum and IoU-loss settings."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.iou_type = iou_type.lower()
        self.wiou_alpha = wiou_alpha
        self.wiou_delta = wiou_delta
        self.wiou_momentum = wiou_momentum
        self.register_buffer("wiou_iou_mean", torch.tensor(1.0))

    def _wiou_v3_loss(self, pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        """WIoU v3 loss for xyxy boxes."""
        iou = bbox_iou(pred_bboxes, target_bboxes, xywh=False, CIoU=False)

        px1, py1, px2, py2 = pred_bboxes.chunk(4, -1)
        tx1, ty1, tx2, ty2 = target_bboxes.chunk(4, -1)

        pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
        tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
        distance = (pcx - tcx).pow(2) + (pcy - tcy).pow(2)

        wg = px2.maximum(tx2) - px1.minimum(tx1)
        hg = py2.maximum(ty2) - py1.minimum(ty1)
        r_wiou = torch.exp(distance / ((wg.pow(2) + hg.pow(2)).detach() + eps))

        l_wiou_v1 = r_wiou * (1.0 - iou)

        with torch.no_grad():
            batch_iou_mean = iou.detach().mean()
            self.wiou_iou_mean.mul_(self.wiou_momentum).add_((1.0 - self.wiou_momentum) * batch_iou_mean)

        beta = (1.0 - iou).detach() / (self.wiou_iou_mean + eps)
        denom = torch.abs(self.wiou_delta * (self.wiou_alpha**beta - self.wiou_delta)) + eps
        gamma = torch.clamp(beta / denom, min=0.0, max=10.0)

        return gamma * l_wiou_v1

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses for bounding boxes."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        if self.iou_type == "wiou_v3":
            wiou_v3 = self._wiou_v3_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
            loss_iou = (wiou_v3 * weight).sum() / target_scores_sum
        else:
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses for rotated bounding boxes."""

    def __init__(self, reg_max: int):
        """Initialize the RotatedBboxLoss module with regularization maximum and DFL settings."""
        super().__init__(reg_max)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses for rotated bounding boxes."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KeypointLoss(nn.Module):
    """Criterion class for computing keypoint losses."""

    def __init__(self, sigmas: torch.Tensor) -> None:
        """Initialize the KeypointLoss class with keypoint sigmas."""
        super().__init__()
        self.sigmas = sigmas

    def forward(
        self, pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, kpt_mask: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """Calculate keypoint loss factor and Euclidean distance loss for keypoints."""
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
        # e = d / (2 * (area * self.sigmas) ** 2 + 1e-9)  # from formula
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)  # from cocoeval
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """Criterion class for computing training losses for YOLOv8 object detection."""

    def __init__(self, model, tal_topk: int = 10):  # model must be de-paralleled
        """Initialize v8DetectionLoss with model parameters and task-aligned assignment settings."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)
        iou_type = getattr(h, "iou_type", "ciou")
        wiou_alpha = getattr(h, "wiou_alpha", 1.9)
        wiou_delta = getattr(h, "wiou_delta", 3.0)
        wiou_momentum = getattr(h, "wiou_momentum", 0.999)
        self.bbox_loss = BboxLoss(
            m.reg_max,
            iou_type=iou_type,
            wiou_alpha=wiou_alpha,
            wiou_delta=wiou_delta,
            wiou_momentum=wiou_momentum,
        ).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess targets by converting to tensor format and scaling coordinates."""
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        # dfl_conf = pred_distri.view(batch_size, -1, 4, self.reg_max).detach().softmax(-1)
        # dfl_conf = (dfl_conf.amax(-1).mean(-1) + dfl_conf.amax(-1).amin(-1)) / 2

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            # pred_scores.detach().sigmoid() * 0.8 + dfl_conf.unsqueeze(-1) * 0.2,
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss * batch_size, loss.detach()  # loss(box, cls, dfl)


class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses for YOLOv8 segmentation."""

    def __init__(self, model):  # model must be de-paralleled
        """Initialize the v8SegmentationLoss class with model parameters and mask overlap setting."""
        super().__init__(model)
        self.overlap = model.args.overlap_mask

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate and return the combined loss for detection and segmentation."""
        loss = torch.zeros(4, device=self.device)  # box, seg, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo11n-seg.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            # Bbox loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.box  # seg gain
        loss[2] *= self.hyp.cls  # cls gain
        loss[3] *= self.hyp.dfl  # dfl gain

        return loss * batch_size, loss.detach()  # loss(box, seg, cls, dfl)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (N, H, W), where N is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (N, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (N, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (N,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).
            overlap (bool): Whether the masks in `masks` tensor overlap.

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses for YOLOv8 pose estimation."""

    def __init__(self, model):  # model must be de-paralleled
        """Initialize v8PoseLoss with model parameters and keypoint-specific loss functions."""
        super().__init__(model)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the total loss and detach it for pose estimation."""
        loss = torch.zeros(5, device=self.device)  # box, cls, dfl, kpt_location, kpt_visibility
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        batch_size = pred_scores.shape[0]
        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[3] *= self.hyp.cls  # cls gain
        loss[4] *= self.hyp.dfl  # dfl gain

        return loss * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def kpts_decode(anchor_points: torch.Tensor, pred_kpts: torch.Tensor) -> torch.Tensor:
        """Decode predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        batch_idx: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            kpts_loss (torch.Tensor): The keypoints loss.
            kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # TODO: any idea how to vectorize this?
        # Fill batched_keypoints with keypoints based on batch_idx
        for i in range(batch_size):
            keypoints_i = keypoints[batch_idx == i]
            batched_keypoints[i, : keypoints_i.shape[0]] = keypoints_i

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        # Divide coordinates by stride
        selected_keypoints[..., :2] /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss


class v8ClassificationLoss:
    """Criterion class for computing training losses for classification."""

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the classification loss between predictions and true labels."""
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean")
        return loss, loss.detach()


class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model):
        """Initialize v8OBBLoss with model, assigner, and rotated bbox loss; model must be de-paralleled."""
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(self.reg_max).to(self.device)

    def preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess targets for oriented bounding box detection."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate and return the loss for oriented bounding box detection."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolo11n-obb.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(
        self, anchor_points: torch.Tensor, pred_dist: torch.Tensor, pred_angle: torch.Tensor
    ) -> torch.Tensor:
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)


class E2EDetectLoss:
    """Criterion class for computing training losses for end-to-end detection."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]


class TVPDetectLoss:
    """Criterion class for computing training losses for text-visual prompt detection."""

    def __init__(self, model):
        """Initialize TVPDetectLoss with task-prompt and visual-prompt criteria using the provided model."""
        self.vp_criterion = v8DetectionLoss(model)
        # NOTE: store following info as it's changeable in __call__
        self.ori_nc = self.vp_criterion.nc
        self.ori_no = self.vp_criterion.no
        self.ori_reg_max = self.vp_criterion.reg_max

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt detection."""
        feats = preds[1] if isinstance(preds, tuple) else preds
        assert self.ori_reg_max == self.vp_criterion.reg_max  # TODO: remove it

        if self.ori_reg_max * 4 + self.ori_nc == feats[0].shape[1]:
            loss = torch.zeros(3, device=self.vp_criterion.device, requires_grad=True)
            return loss, loss.detach()

        vp_feats = self._get_vp_features(feats)
        vp_loss = self.vp_criterion(vp_feats, batch)
        box_loss = vp_loss[0][1]
        return box_loss, vp_loss[1]

    def _get_vp_features(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """Extract visual-prompt features from the model output."""
        vnc = feats[0].shape[1] - self.ori_reg_max * 4 - self.ori_nc

        self.vp_criterion.nc = vnc
        self.vp_criterion.no = vnc + self.vp_criterion.reg_max * 4
        self.vp_criterion.assigner.num_classes = vnc

        return [
            torch.cat((box, cls_vp), dim=1)
            for box, _, cls_vp in [xi.split((self.ori_reg_max * 4, self.ori_nc, vnc), dim=1) for xi in feats]
        ]


class TVPSegmentLoss(TVPDetectLoss):
    """Criterion class for computing training losses for text-visual prompt segmentation."""

    def __init__(self, model):
        """Initialize TVPSegmentLoss with task-prompt and visual-prompt criteria using the provided model."""
        super().__init__(model)
        self.vp_criterion = v8SegmentationLoss(model)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the loss for text-visual prompt segmentation."""
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        assert self.ori_reg_max == self.vp_criterion.reg_max  # TODO: remove it

        if self.ori_reg_max * 4 + self.ori_nc == feats[0].shape[1]:
            loss = torch.zeros(4, device=self.vp_criterion.device, requires_grad=True)
            return loss, loss.detach()

        vp_feats = self._get_vp_features(feats)
        vp_loss = self.vp_criterion((vp_feats, pred_masks, proto), batch)
        cls_loss = vp_loss[0][2]
        return cls_loss, vp_loss[1]


class v8DetectionSRPLLoss(v8DetectionLoss):
    """
    Criterion class for computing training losses for YOLOv8 detection with Super-Resolution and Perceptual Loss.

    优化版（方案A - 零成本优化）：
    1. 检测损失（box + cls + dfl）
    2. ROI SR Loss（目标区域化）：只计算目标区域的 SR Loss
    3. VGG19 感知损失（深度特征匹配）
    4. SR 权重退火：SR Loss 权重随训练进度衰减

    总损失 = 检测损失 + λ_sr(epoch) × (ROI_L1损失 + λ_perc × VGG感知损失)
    其中：λ_sr(epoch) = λ_initial × (1 - epoch / total_epochs)
    """

    def __init__(self, model, tal_topk: int = 10):
        """
        Initialize v8DetectionSRPLLoss with detection, SR, and VGG perceptual loss.

        Args:
            model: The detection model (must be de-paralleled).
            tal_topk (int): Top-k for task-aligned assignment.
        """
        super().__init__(model, tal_topk)

        # 🔧 修复：优先从 model.model 读取（train_PL.py 设置的），否则从 model.args 读取
        # 这样可以兼容两种配置方式
        if hasattr(model, 'model'):
            # 从 model.model 读取（train_PL.py 的配置方式）
            self.use_roi_sr_loss = getattr(model.model, 'use_roi_sr_loss',
                                           getattr(model.args, 'use_roi_sr_loss', True))
            self.roi_expand_ratio = getattr(model.model, 'roi_expand_ratio',
                                           getattr(model.args, 'roi_expand_ratio', 1.1))
            self.use_sr_weight_decay = getattr(model.model, 'use_sr_weight_decay',
                                              getattr(model.args, 'use_sr_weight_decay', True))
            self.sr_weight_initial = getattr(model.model, 'sr_weight_initial',
                                            getattr(model.args, 'sr_weight_initial', 0.1))
            self.sr_weight_final = getattr(model.model, 'sr_weight_final',
                                          getattr(model.args, 'sr_weight_final', 0.0))
            self.decay_start_ratio = getattr(model.model, 'decay_start_ratio',
                                            getattr(model.args, 'decay_start_ratio', 0.5))
        else:
            # 从 model.args 读取（标准配置方式）
            self.use_roi_sr_loss = getattr(model.args, 'use_roi_sr_loss', True)
            self.roi_expand_ratio = getattr(model.args, 'roi_expand_ratio', 1.1)
            self.use_sr_weight_decay = getattr(model.args, 'use_sr_weight_decay', True)
            self.sr_weight_initial = getattr(model.args, 'sr_weight_initial', 0.1)
            self.sr_weight_final = getattr(model.args, 'sr_weight_final', 0.0)
            self.decay_start_ratio = getattr(model.args, 'decay_start_ratio', 0.5)

        # 原始 SR loss weights（如果不使用退火）
        self.sr_weight = getattr(model.args, 'sr_weight', 0.1)  # λ_sr
        self.perceptual_weight = getattr(model.args, 'perceptual_weight', 0.001)

        # L1 loss for SR reconstruction
        self.l1_loss = nn.L1Loss(reduction='none')  # 改为 'none' 以支持 ROI mask

        # VGG19 感知损失
        try:
            from torchvision.models import vgg19, VGG19_Weights
            vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        except:
            # 兼容旧版本 torchvision
            from torchvision.models import vgg19
            vgg = vgg19(pretrained=True)

        # 提取 VGG19 的前 16 层（到 conv3_3）用于感知损失
        # 这些层能捕捉中层语义特征，适合 SR 任务
        self.vgg_layers = nn.Sequential(*list(vgg.features)[:16]).eval()

        # 冻结 VGG 参数
        for param in self.vgg_layers.parameters():
            param.requires_grad = False

        # 将 VGG 移到正确的设备
        self.vgg_layers = self.vgg_layers.to(self.device)

        # 用于记录当前 epoch（由 trainer 传递）
        self.current_epoch = 0
        self.total_epochs = getattr(model.args, 'epochs', 300)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate detection loss + SR loss + perceptual loss.

        Args:
            preds: Model predictions, expected format:
                   - Training: (feats_list, sr_output) where feats_list is list of detection features
                   - Validation: (inference_output, feats_list) standard YOLO format
            batch: Batch data containing images and labels

        Returns:
            loss: Total loss tensor [box_loss, cls_loss, dfl_loss, sr_loss]
            loss_items: Detached loss items for logging
        """
        # Parse preds format: (feats_list, sr_output) in training mode
        has_sr = False

        if isinstance(preds, tuple) and len(preds) == 2:
            first_elem, second_elem = preds

            # Training mode: (feats_list, sr_output) - first_elem is list, second_elem is tensor
            # Validation mode: (inference_output, feats_list) - first_elem is tensor, second_elem is list

            if isinstance(first_elem, list) and isinstance(second_elem, torch.Tensor):
                # Training mode: (feats_list, sr_output)
                feats = first_elem
                sr_outputs = second_elem
                has_sr = True
            elif isinstance(first_elem, torch.Tensor) and isinstance(second_elem, list):
                # Validation mode: (inference_output, feats_list)
                feats = second_elem
                has_sr = False
            else:
                # Default: use first element if it's a list, otherwise second
                feats = first_elem if isinstance(first_elem, list) else second_elem
                has_sr = False
        else:
            # Single output (standard YOLO format)
            feats = preds[1] if isinstance(preds, tuple) else preds
            has_sr = False

        # Calculate standard detection loss (box, cls, dfl)
        det_loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Predicted bboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Classification loss
        det_loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # Bbox loss
        if fg_mask.sum():
            det_loss[0], det_loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        det_loss[0] *= self.hyp.box
        det_loss[1] *= self.hyp.cls
        det_loss[2] *= self.hyp.dfl

        # Calculate SR loss if SR outputs are available
        sr_loss = torch.tensor(0.0, device=self.device)
        if has_sr:
            # 优化1: 使用退化后的输入和原始清晰图像
            # 如果 batch 中有 "img_hr"（原始清晰图像），使用它作为 SR 目标
            # 否则使用 "img"（当前输入图像）
            if "img_hr" in batch:
                original_imgs = batch["img_hr"]  # 原始清晰图像 (B, 3, H, W)
            else:
                original_imgs = batch["img"]  # 当前输入图像 (B, 3, H, W)

            # SR output from DetectSR_Full: (B, 3, 1280, 1280)
            sr_output = sr_outputs

            # 1. 将原始图像上采样到 SR 重建尺寸 (640×640 → 1280×1280)
            target_size = sr_output.shape[2:]  # (1280, 1280)
            target_imgs = F.interpolate(original_imgs, size=target_size, mode='bilinear', align_corners=False)

            # 🔧 修复2: 计算 ROI mask（目标区域化）
            if self.use_roi_sr_loss and len(batch["bboxes"]) > 0:
                # 获取所有 bboxes（需要转换为像素坐标）
                batch_idx = batch["batch_idx"].view(-1)
                bboxes = batch["bboxes"]  # (N, 4) 归一化坐标 [0, 1]，xywh 格式

                # 🔧 修复：先转换 xywh → xyxy 格式
                bboxes_xyxy_norm = xywh2xyxy(bboxes)  # 转换为 xyxy 格式（归一化）

                # 转换为像素坐标
                img_h, img_w = original_imgs.shape[2:]
                bboxes_pixel = bboxes_xyxy_norm.clone()
                bboxes_pixel[:, [0, 2]] *= img_w  # x1, x2
                bboxes_pixel[:, [1, 3]] *= img_h  # y1, y2

                # 为每个 batch 创建 ROI mask
                roi_masks = []
                for b in range(batch_size):
                    # 获取当前 batch 的 bboxes
                    mask_b = batch_idx == b
                    if mask_b.sum() > 0:
                        bboxes_b = bboxes_pixel[mask_b]
                        # bboxes_b 已经是 xyxy 格式，直接使用
                        roi_mask = self.compute_roi_mask(bboxes_b, (img_h, img_w), target_size)
                    else:
                        # 如果没有目标，使用全图
                        roi_mask = torch.ones((1, 1, target_size[0], target_size[1]), device=self.device)
                    roi_masks.append(roi_mask)

                # 合并所有 batch 的 mask
                roi_mask = torch.cat(roi_masks, dim=0)  # (B, 1, H_sr, W_sr)

                # 计算 ROI 区域的 L1 损失
                l1_loss_map = self.l1_loss(sr_output, target_imgs)  # (B, 3, H_sr, W_sr)
                roi_pixels = roi_mask.sum() + 1e-6
                sr_l1_loss = (l1_loss_map * roi_mask).sum() / roi_pixels
            else:
                # 不使用 ROI mask，计算全图 L1 损失
                sr_l1_loss = self.l1_loss(sr_output, target_imgs).mean()

            # 3. VGG19 感知损失
            # 归一化到 ImageNet 标准 (VGG 预训练使用的归一化)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

            # 将 SR 输出和目标图像归一化
            sr_normalized = (sr_output - mean) / std
            target_normalized = (target_imgs - mean) / std

            # 🔧 修复：提取 VGG 特征（尝试不降采样，如果显存不够则降采样）
            try:
                # 方案 A：不降采样（保留高频信息）
                sr_features = self.vgg_layers(sr_normalized)
                with torch.no_grad():
                    target_features = self.vgg_layers(target_normalized)
            except RuntimeError as e:
                # 方案 B：显存不够，降采样到 640×640
                if "out of memory" in str(e).lower():
                    sr_resized = F.interpolate(sr_normalized, size=(640, 640), mode='bilinear', align_corners=False)
                    target_resized = F.interpolate(target_normalized, size=(640, 640), mode='bilinear', align_corners=False)
                    sr_features = self.vgg_layers(sr_resized)
                    with torch.no_grad():
                        target_features = self.vgg_layers(target_resized)
                else:
                    raise e

            # 计算特征级别的 L1 损失
            perceptual_loss = F.l1_loss(sr_features, target_features)

            # 4. 组合 SR 损失：SR损失 = L1损失 + λ_perc × 感知损失
            sr_combined = sr_l1_loss + self.perceptual_weight * perceptual_loss

            # 优化3: 使用动态 SR 权重（权重退火）
            dynamic_sr_weight = self.get_dynamic_sr_weight()
            sr_loss = dynamic_sr_weight * sr_combined

        # Combine all losses: [box, cls, dfl, sr]
        total_loss = torch.cat([det_loss, sr_loss.unsqueeze(0)])

        return total_loss * batch_size, total_loss.detach()

    def compute_roi_mask(self, bboxes: torch.Tensor, img_size: tuple, sr_size: tuple) -> torch.Tensor:
        """
        计算 ROI mask（目标区域掩码）

        Args:
            bboxes: Ground truth bounding boxes, shape (N, 4) in xyxy format (pixel coordinates)
            img_size: Original image size (H, W)
            sr_size: SR output size (H_sr, W_sr)

        Returns:
            mask: ROI mask, shape (1, 1, H_sr, W_sr), values in [0, 1]
        """
        device = bboxes.device
        h_sr, w_sr = sr_size
        h_img, w_img = img_size

        # 创建空白 mask
        mask = torch.zeros((1, 1, h_sr, w_sr), device=device)

        if len(bboxes) == 0:
            return mask

        # 计算缩放比例
        scale_h = h_sr / h_img
        scale_w = w_sr / w_img

        # 将 bboxes 缩放到 SR 尺寸
        bboxes_sr = bboxes.clone()
        bboxes_sr[:, [0, 2]] *= scale_w  # x1, x2
        bboxes_sr[:, [1, 3]] *= scale_h  # y1, y2

        # 扩展 ROI（增加周围区域）
        if self.roi_expand_ratio > 1.0:
            w_bbox = bboxes_sr[:, 2] - bboxes_sr[:, 0]
            h_bbox = bboxes_sr[:, 3] - bboxes_sr[:, 1]
            expand_w = w_bbox * (self.roi_expand_ratio - 1.0) / 2
            expand_h = h_bbox * (self.roi_expand_ratio - 1.0) / 2

            bboxes_sr[:, 0] -= expand_w  # x1
            bboxes_sr[:, 1] -= expand_h  # y1
            bboxes_sr[:, 2] += expand_w  # x2
            bboxes_sr[:, 3] += expand_h  # y2

        # 裁剪到图像范围内
        bboxes_sr[:, [0, 2]] = bboxes_sr[:, [0, 2]].clamp(0, w_sr)
        bboxes_sr[:, [1, 3]] = bboxes_sr[:, [1, 3]].clamp(0, h_sr)

        # 填充 mask
        for bbox in bboxes_sr:
            x1, y1, x2, y2 = bbox.int()
            if x2 > x1 and y2 > y1:
                mask[0, 0, y1:y2, x1:x2] = 1.0

        return mask

    def get_dynamic_sr_weight(self) -> float:
        """
        计算动态 SR 权重（权重退火）

        策略：前 50% epoch 保持初始权重，后 50% epoch 线性衰减到 0

        Returns:
            sr_weight: 当前 epoch 的 SR 权重
        """
        if not self.use_sr_weight_decay:
            return self.sr_weight_initial

        decay_start = int(self.total_epochs * self.decay_start_ratio)

        if self.current_epoch < decay_start:
            # 前 50% epoch: 保持初始权重
            return self.sr_weight_initial
        else:
            # 后 50% epoch: 线性衰减到最终权重
            progress = (self.current_epoch - decay_start) / max(self.total_epochs - decay_start, 1)
            sr_weight = self.sr_weight_initial * (1.0 - progress) + self.sr_weight_final * progress
            return max(sr_weight, 0.0)  # 确保非负


class FeatureReconstructionLoss(nn.Module):
    """
    Feature Reconstruction Loss for auxiliary feature learning.

    🎯 核心创新：特征重建替代图像重建
    ============================================

    **设计理念：**
    不重建图像像素，而是重建检测相关的**语义特征**，使辅助任务与主任务目标一致。

    **Loss 组成：**
    1. L1 Loss：保证特征幅值接近
       - 计算重建特征与目标特征的绝对差
       - 对所有特征通道和空间位置求平均

    2. Cosine Similarity Loss：保证特征方向一致
       - 计算特征向量的余弦相似度
       - 1 - cosine_similarity 作为损失
       - 确保特征在高维空间中方向对齐

    **优势：**
    ✅ 任务对齐：特征重建与检测任务目标一致
    ✅ 梯度有效：特征级监督直接影响主干网络
    ✅ 聚焦目标：特征图自然聚焦于目标区域
    ✅ 计算高效：特征图尺寸远小于图像

    Attributes:
        l1_weight (float): L1 Loss 权重
        cosine_weight (float): Cosine Similarity Loss 权重

    Examples:
        >>> fr_loss = FeatureReconstructionLoss(l1_weight=1.0, cosine_weight=0.3)
        >>> reconstructed = torch.randn(4, 256, 80, 80)  # 重建的 P3 特征
        >>> target = torch.randn(4, 256, 80, 80)  # 真实的 P3 特征
        >>> loss = fr_loss(reconstructed, target)
    """

    def __init__(self, l1_weight: float = 1.0, cosine_weight: float = 0.3):
        """
        Initialize Feature Reconstruction Loss.

        Args:
            l1_weight (float): L1 Loss 权重（默认 1.0）
            cosine_weight (float): Cosine Similarity Loss 权重（默认 0.3）
        """
        super().__init__()
        self.l1_weight = l1_weight
        self.cosine_weight = cosine_weight

    def forward(self, reconstructed: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Compute feature reconstruction loss.

        Args:
            reconstructed (torch.Tensor): 重建的特征 (B, C, H, W)
            target (torch.Tensor): 目标特征 (B, C, H, W)

        Returns:
            total_loss (torch.Tensor): 总损失
            loss_dict (dict): 损失详情字典
                - 'fr_l1': L1 Loss
                - 'fr_cosine': Cosine Similarity Loss
                - 'fr_total': 总损失
        """
        # 1. L1 Loss（特征幅值）
        l1_loss = F.l1_loss(reconstructed, target, reduction='mean')

        # 2. Cosine Similarity Loss（特征方向）
        # 将特征展平为 (B, C, H*W)
        B, C, H, W = reconstructed.shape
        reconstructed_flat = reconstructed.view(B, C, -1)  # (B, C, H*W)
        target_flat = target.view(B, C, -1)  # (B, C, H*W)

        # 计算每个空间位置的余弦相似度
        # (B, C, H*W) -> (B, H*W, C) for cosine_similarity
        reconstructed_flat = reconstructed_flat.permute(0, 2, 1)  # (B, H*W, C)
        target_flat = target_flat.permute(0, 2, 1)  # (B, H*W, C)

        # 计算余弦相似度（沿通道维度）
        cosine_sim = F.cosine_similarity(reconstructed_flat, target_flat, dim=2)  # (B, H*W)

        # Cosine Loss = 1 - cosine_similarity（越相似损失越小）
        cosine_loss = (1.0 - cosine_sim).mean()

        # 3. 总损失
        total_loss = self.l1_weight * l1_loss + self.cosine_weight * cosine_loss

        # 4. 构建损失字典
        loss_dict = {
            'fr_l1': l1_loss.detach(),
            'fr_cosine': cosine_loss.detach(),
            'fr_total': total_loss.detach()
        }

        return total_loss, loss_dict
