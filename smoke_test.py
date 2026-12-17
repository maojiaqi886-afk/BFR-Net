"""CPU forward/backward, FAR gradients, inference bypass and fused parameter check."""
from pathlib import Path


def main():
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.modules.head import DetectFR
    from ultralytics.utils.loss import FeatureReconstructionLoss
    from bfrnet.schedule import far_weight
    from bfrnet.trainer import DetectionBFSAFRNeckModel
    torch.set_num_threads(2)
    cfg = str(Path(__file__).resolve().parent / "configs/yolo12n_bfr.yaml")
    model = DetectionBFSAFRNeckModel(cfg, nc=6, verbose=False)
    model.args = get_cfg()
    head = model.model[-1]
    assert isinstance(head, DetectFR)
    model.train()
    image = torch.randn(2, 3, 64, 64)
    detection, auxiliary = model(image)
    assert len(detection) == 3
    assert auxiliary["reconstructed"].shape == auxiliary["target"].shape
    assert not auxiliary["target"].requires_grad
    criterion = FeatureReconstructionLoss(l1_weight=1.0, cosine_weight=0.3)
    loss, _ = criterion(auxiliary["reconstructed"], auxiliary["target"])
    assert torch.isfinite(loss)
    model.fr_criterion = criterion
    model.fr_weight = .5
    batch = {"img": image, "batch_idx": torch.tensor([0, 1]),
             "cls": torch.tensor([[0.], [1.]]),
             "bboxes": torch.tensor([[.5, .5, .25, .25], [.4, .4, .2, .2]])}
    total, items = model.loss(batch, preds=(detection, auxiliary))
    det, _ = model.criterion(detection, batch)
    assert torch.allclose(total, det.sum() + .5 * loss)
    assert total.ndim == 0 and items.numel() == 4 and torch.isfinite(total)
    total.backward()
    assert any(p.grad is not None for p in head.fr_extractor.parameters())
    assert abs(far_weight(300) - .3) < 1e-12
    calls = []
    hook = head.fr_extractor.register_forward_hook(lambda *args: calls.append(True))
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))
    hook.remove()
    assert not calls, "FAR must not execute in eval mode"
    assert isinstance(output, tuple) and isinstance(output[1], list)
    before = sum(p.numel() for p in head.fr_extractor.parameters())
    model.fuse(verbose=False)
    retained = sum(p.numel() for p in head.fr_extractor.parameters())
    assert retained > 0 and retained <= before
    print({"smoke_test": "passed", "fused_parameters": sum(p.numel() for p in model.parameters()),
           "FAR_parameters_retained": retained})


if __name__ == "__main__":
    main()
