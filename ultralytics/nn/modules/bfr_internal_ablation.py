"""Controlled internal ablations with stable classes for saved checkpoints.

Imported by the entry scripts and checkpoints. No shared parser/head code is
patched. Legacy combined classes are retained. Current 01-06 entries select
SeparatedInternalAblationModel: BFSA-only 01-03, FAR-only 04-06.
"""
from __future__ import annotations

from copy import copy

import torch
import torch.nn as nn

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.modules.block import BFSA, C3k2BFSA
from ultralytics.nn.modules.head import Detect, DetectFR
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import FeatureReconstructionLoss
from ultralytics.utils.torch_utils import unwrap_model

VARIANTS = ("full", "no_boundary", "no_multiscale", "no_recalibration",
            "l1_only", "cosine_only", "fixed_weight")


def far_weight(epoch, epochs, base=0.5, fixed=False):
    if fixed:
        return base
    if epochs <= 200:
        raise ValueError("The paper's three-stage schedule requires epochs > 200.")
    if epoch < 20:
        return base * (0.1 + 0.9 * epoch / 20)
    if epoch < 200:
        return base
    return base * (1.0 - 0.8 * min((epoch - 200) / (epochs - 200), 1.0))


class BFSAInternalAblation(BFSA):
    """Remove a branch and its fusion inputs, or remove the gate itself."""

    def forward(self, x):
        pieces = [self.freq_conv(x)]
        if self.ablation_variant != "no_multiscale":
            pieces.extend((self.spatial_conv1(x), self.spatial_conv2(x), self.spatial_conv3(x)))
        if self.ablation_variant != "no_boundary":
            pieces.append(self.boundary_conv(x))
        fused = self.fusion(torch.cat(pieces, 1))
        return x + fused if self.ablation_variant == "no_recalibration" else x + fused * self.gate(fused)


def remove_bfsa_component(module, variant):
    """Preserve retained parameters and RNG state; remove unused parameters."""
    if variant not in {"no_boundary", "no_multiscale", "no_recalibration"}:
        return
    c = module.fusion.conv.out_channels
    if c % 4:
        raise ValueError("Expected BFSA channel count divisible by four.")
    module.__class__ = BFSAInternalAblation
    module.ablation_variant = variant
    if variant == "no_recalibration":
        del module.gate
        return
    # Existing order: semantic c/2; spatial 3c/4; boundary c/4.
    if variant == "no_boundary":
        keep = list(range(c // 2 + 3 * (c // 4)))
        del module.boundary_conv
    else:
        keep = list(range(c // 2)) + list(range(c // 2 + 3 * (c // 4), 3 * c // 2))
        del module.spatial_conv1, module.spatial_conv2, module.spatial_conv3
    conv = module.fusion.conv
    conv.weight = nn.Parameter(conv.weight.detach()[:, keep].clone(), requires_grad=conv.weight.requires_grad)
    conv.in_channels = len(keep)


class DetectFARTrainOnly(DetectFR):
    """Retain the FAR parameters, but skip auxiliary computation in eval mode."""

    def forward(self, x):
        if not self.training:
            return Detect.forward(self, x)
        return super().forward(x)


def split_far_output(preds):
    """Accept FAR train output and both historical/standard eval formats."""
    if isinstance(preds, tuple) and len(preds) == 2:
        first, second = preds
        if isinstance(second, dict) and {"reconstructed", "target"} <= second.keys():
            return first, second
        if (isinstance(second, tuple) and len(second) == 2 and isinstance(second[1], dict)
                and {"reconstructed", "target"} <= second[1].keys()):
            return second[0], second[1]
    return preds, None


class InternalAblationModel(DetectionModel):
    def __init__(self, cfg=None, ch=3, nc=None, verbose=True, variant=None):
        # Some server ModelEMA implementations reconstruct type(model)(model.yaml).
        # Persist the ablation in YAML so that strict state loading sees the
        # same removed branches and fusion shapes, rather than the full model.
        selected = variant if variant is not None else (
            cfg.get("bfr_ablation_variant", "full") if isinstance(cfg, dict) else "full")
        if selected not in VARIANTS:
            raise ValueError(f"Unknown internal ablation: {selected}")
        super().__init__(cfg=copy(cfg) if isinstance(cfg, dict) else cfg, ch=ch, nc=nc, verbose=verbose)
        self.ablation_variant = "full"
        self.model[-1].__class__ = DetectFARTrainOnly
        self.configure_ablation(selected)

    def configure_ablation(self, variant):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown internal ablation: {variant}")
        if self.ablation_variant != "full":
            if self.ablation_variant == variant:
                return
            raise RuntimeError("Cannot reconfigure an already ablated model.")
        for module in list(self.modules()):
            if isinstance(module, BFSA):
                remove_bfsa_component(module, variant)
        self.ablation_variant = variant
        self.yaml["bfr_ablation_variant"] = variant

    def loss(self, batch, preds=None):
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        det_preds, auxiliary = split_far_output(preds)
        det_loss, items = self.criterion(det_preds, batch)
        total = det_loss.sum()
        fr_item = items.new_zeros(1)
        if self.training:
            if auxiliary is None:
                raise RuntimeError("Missing FAR training output; a plain Detect head is not a valid full-model ablation.")
            fr_loss, details = self.fr_criterion(auxiliary["reconstructed"], auxiliary["target"])
            if not torch.isfinite(fr_loss).all():
                raise FloatingPointError("Non-finite FAR loss; refusing to silently disable the auxiliary task.")
            # Add auxiliary loss once, not once per detection-loss component.
            total = total + self.fr_weight * fr_loss
            fr_item = details["fr_total"].detach().reshape(1)
        return total, torch.cat((items, fr_item))


def on_ablation_epoch_start(trainer):
    m = unwrap_model(trainer.model)
    m.fr_weight = far_weight(trainer.epoch, trainer.epochs, trainer.args.fr_weight,
                            m.ablation_variant == "fixed_weight")
    if trainer.epoch % 10 == 0:
        LOGGER.info(f"Ablation={m.ablation_variant}; epoch={trainer.epoch}; FAR weight={m.fr_weight:.6f}")


class InternalAblationTrainer(DetectionTrainer):
    variant = "full"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.callbacks["on_train_epoch_start"].append(on_ablation_epoch_start)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = InternalAblationModel(cfg, nc=self.data["nc"], ch=self.data.get("channels", 3),
                                     verbose=verbose and RANK == -1, variant="full")
        locations = [name for name, m in model.named_modules() if isinstance(m, C3k2BFSA)]
        if len(locations) != 2 or not isinstance(model.model[-1], DetectFR):
            raise RuntimeError("Expected two C3k2BFSA modules and a DetectFR head; check the combination YAML.")
        if weights:
            model.load(weights)
        model.configure_ablation(self.variant)
        LOGGER.info(f"Internal ablation: {self.variant}; BFSA locations={locations}; "
                    f"total parameters={sum(p.numel() for p in model.parameters())}")
        return model

    def set_model_attributes(self):
        super().set_model_attributes()
        model = unwrap_model(self.model)
        model.fr_criterion = FeatureReconstructionLoss(
            l1_weight=self.args.fr_l1_weight, cosine_weight=self.args.fr_cosine_weight)
        model.fr_weight = far_weight(0, self.args.epochs, self.args.fr_weight,
                                     self.variant == "fixed_weight")

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "fr_loss"
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                  _callbacks=self.callbacks)


class NoBoundaryTrainer(InternalAblationTrainer):
    variant = "no_boundary"


class NoMultiscaleTrainer(InternalAblationTrainer):
    variant = "no_multiscale"


class NoRecalibrationTrainer(InternalAblationTrainer):
    variant = "no_recalibration"


class L1OnlyTrainer(InternalAblationTrainer):
    variant = "l1_only"


class CosineOnlyTrainer(InternalAblationTrainer):
    variant = "cosine_only"


class FixedWeightTrainer(InternalAblationTrainer):
    variant = "fixed_weight"


TRAINERS = {cls.variant: cls for cls in (InternalAblationTrainer, NoBoundaryTrainer,
    NoMultiscaleTrainer, NoRecalibrationTrainer, L1OnlyTrainer, CosineOnlyTrainer, FixedWeightTrainer)}


# Keep the classes above unchanged: existing combined-model checkpoints use them.
BFSA_ONLY_VARIANTS = {"no_boundary", "no_multiscale", "no_recalibration"}
FAR_ONLY_VARIANTS = {"l1_only", "cosine_only", "fixed_weight"}


class SeparatedInternalAblationModel(InternalAblationModel):
    """01-03: BFSA without FAR; 04-06: FAR without BFSA. EMA-safe YAML metadata."""

    def __init__(self, cfg=None, ch=3, nc=None, verbose=True, variant=None):
        selected = variant if variant is not None else (
            cfg.get("bfr_ablation_variant") if isinstance(cfg, dict) else None)
        if selected not in BFSA_ONLY_VARIANTS | FAR_ONLY_VARIANTS:
            raise ValueError("Separated experiments require an explicit 01-06 variant")
        DetectionModel.__init__(self, cfg=copy(cfg) if isinstance(cfg, dict) else cfg,
                                ch=ch, nc=nc, verbose=verbose)
        self.ablation_scope = "bfsa_only" if selected in BFSA_ONLY_VARIANTS else "far_only"
        bfsa_count = sum(isinstance(m, C3k2BFSA) for m in self.modules())
        far_count = sum(isinstance(m, DetectFR) for m in self.modules())
        if self.ablation_scope == "bfsa_only":
            if bfsa_count != 2 or far_count or type(self.model[-1]) is not Detect:
                raise RuntimeError("01-03 require two C3k2BFSA modules and plain Detect; FAR is forbidden")
        else:
            if bfsa_count or any(isinstance(m, BFSA) for m in self.modules()) or far_count != 1:
                raise RuntimeError("04-06 require DetectFR and no BFSA anywhere")
            self.model[-1].__class__ = DetectFARTrainOnly
        self.ablation_variant = "full"
        self.configure_ablation(selected)
        self.yaml["bfr_ablation_scope"] = self.ablation_scope

    def loss(self, batch, preds=None):
        if self.ablation_scope == "bfsa_only":
            return DetectionModel.loss(self, batch, preds)
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        det_preds, auxiliary = split_far_output(preds)
        det_loss, items = self.criterion(det_preds, batch)
        fr_item = items.new_zeros(1)
        total = det_loss
        if self.training:
            if auxiliary is None:
                raise RuntimeError("FAR training output missing; refusing silent auxiliary disabling")
            fr_loss, details = self.fr_criterion(auxiliary["reconstructed"], auxiliary["target"])
            if not torch.isfinite(fr_loss).all():
                raise FloatingPointError("Non-finite FAR loss")
            # Match the supplied train_FR_neck.py loss combination, including its
            # vector/scalar broadcasting. Do not silently change its normalization.
            total = det_loss + self.fr_weight * fr_loss
            fr_item = details["fr_total"].detach().reshape(1)
        return total, torch.cat((items, fr_item))


class SeparatedInternalAblationTrainer(InternalAblationTrainer):
    def __init__(self, *args, **kwargs):
        DetectionTrainer.__init__(self, *args, **kwargs)
        if self.variant in FAR_ONLY_VARIANTS:
            self.callbacks["on_train_epoch_start"].append(on_ablation_epoch_start)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Construct the unablated family first so pretrained loading matches the
        # source script, then remove only the requested BFSA component.
        model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data.get("channels", 3), verbose=False)
        if weights:
            model.load(weights)
        original_state = model.state_dict()
        with torch.random.fork_rng(devices=[]):
            separate = SeparatedInternalAblationModel(cfg, nc=self.data["nc"],
                ch=self.data.get("channels", 3), verbose=verbose and RANK == -1, variant=self.variant)
        # For deleted branches, load only retained exact-shape tensors. Fusion
        # input slices are transferred explicitly rather than reinitialized.
        current = separate.state_dict()
        for key, value in original_state.items():
            if key in current and current[key].shape == value.shape:
                current[key] = value
            elif key in current and key.endswith("bfsa.fusion.conv.weight"):
                c = value.shape[0]
                keep = (list(range(c//2+3*(c//4))) if self.variant == "no_boundary" else
                        list(range(c//2))+list(range(c//2+3*(c//4), 3*c//2)))
                current[key] = value[:, keep].clone()
        separate.load_state_dict(current, strict=True)
        del model
        LOGGER.info(f"Separated ablation: {self.variant}; scope={separate.ablation_scope}; "
                    f"parameters={sum(p.numel() for p in separate.parameters())}")
        return separate

    def set_model_attributes(self):
        DetectionTrainer.set_model_attributes(self)
        if self.variant in FAR_ONLY_VARIANTS:
            m = unwrap_model(self.model)
            m.fr_criterion = FeatureReconstructionLoss(self.args.fr_l1_weight, self.args.fr_cosine_weight)
            m.fr_weight = far_weight(0, self.args.epochs, self.args.fr_weight, self.variant == "fixed_weight")
            LOGGER.warning("FAR loss combination matches source; weight is updated each epoch. "
                           "The source script's one-off pre-loop schedule hook is NOT reproduced.")

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
        if self.variant in FAR_ONLY_VARIANTS:
            self.loss_names += ("fr_loss",)
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                  _callbacks=self.callbacks)


class BFSAWithoutBoundaryTrainer(SeparatedInternalAblationTrainer):
    variant = "no_boundary"


class BFSAWithoutMultiscaleTrainer(SeparatedInternalAblationTrainer):
    variant = "no_multiscale"


class BFSAWithoutRecalibrationTrainer(SeparatedInternalAblationTrainer):
    variant = "no_recalibration"


class FARL1OnlyTrainer(SeparatedInternalAblationTrainer):
    variant = "l1_only"


class FARCosineOnlyTrainer(SeparatedInternalAblationTrainer):
    variant = "cosine_only"


class FARFixedWeightTrainer(SeparatedInternalAblationTrainer):
    variant = "fixed_weight"


SEPARATED_TRAINERS = {cls.variant: cls for cls in (
    BFSAWithoutBoundaryTrainer, BFSAWithoutMultiscaleTrainer, BFSAWithoutRecalibrationTrainer,
    FARL1OnlyTrainer, FARCosineOnlyTrainer, FARFixedWeightTrainer)}
