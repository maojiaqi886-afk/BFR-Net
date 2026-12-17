# BFR-Net

Paper-aligned implementation of boundary-aware fused spatial attention (BFSA) and
feature auxiliary reconstruction (FAR) for insect detection, based on YOLOv12n.

**Release status:** source release candidate. The training implementation was revised
to match the manuscript. Historical checkpoints, exact dataset split lists and the
complete original server dependency lock are not included. This repository does not
claim that its revised code has reproduced the reported scores. See
[source provenance](NOTICE.md) and [remaining release checks](docs/RELEASE_CHECKLIST.md).
Local CPU checks, synthetic integration and ONNX runtime verification are recorded in
[VALIDATION.md](docs/VALIDATION.md).

## Installation

Run commands from the repository root in a Python 3.11 environment. The manuscript
reports Python 3.11.14 and PyTorch 2.2.2 with CUDA 12.1. The following Torch/torchvision
pair is listed in the [official PyTorch installation archive](https://pytorch.org/get-started/previous-versions/#v222).

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python smoke_test.py
```

For a CPU smoke test, replace the PyTorch index URL with
`https://download.pytorch.org/whl/cpu`. Install this fork using `-e .`; installing the
unmodified `ultralytics` package instead will omit BFSA and FAR. The requirements are
installation constraints, not the historical server's recovered `pip freeze`.

## Data

Use separate dataset YAMLs for the self-built and YST datasets. Copy a template in
`configs/datasets/` to `selfbuilt.local.yaml` or `yst.local.yaml`, then enter actual
paths and verify **class ID order against label files**. Templates are not verified
replacements for the original server YAMLs. The two datasets share model/training code
but keep their own labels, splits, checkpoints and result directories.

Expected YOLO detection layout:

```text
dataset_root/
  images/train/    images/val/    images/test/
  labels/train/    labels/val/    labels/test/
```

Labels use `class_id center_x center_y width height` with normalized coordinates.
For the self-built dataset, split original images first; all overlapping crops of
one original image must stay in the same subset. Do not reshuffle existing evaluation
splits when reproducing results. Images and exact split lists are not distributed here.

## Training

```bash
python train.py --data configs/datasets/selfbuilt.local.yaml --weights weights/yolo12n.pt --name selfbuilt_bfr --seed 0
python train.py --data configs/datasets/yst.local.yaml --weights weights/yolo12n.pt --name yst_bfr --seed 0
```

Obtain the original YOLOv12n pretrained checkpoint separately; no checkpoint is bundled.
The default is nano (`configs/yolo12n_bfr.yaml`); class count is taken from the data YAML.
Use `--variant baseline`, `--variant bfsa`, `--variant far` or `--variant bfr` for the
four main ablation configurations. These are derived by replacing only the two BFSA
blocks and/or the FAR head. The additional internal-component and attention-comparison
experiments are not exposed as verified reproduction workflows in this initial release.

For repeated runs, execute the same command with `--seed 0`, `--seed 1` and `--seed 2`;
keep all dataset splits fixed. `--dry-run` prints the settings without training.

The shared settings are in `configs/train.yaml`:

| Setting | Value |
|---|---|
| Image size / epochs / batch / workers | 640 / 400 / 6 / 8 |
| Patience / dropout | 80 / 0.15 |
| lr0 / lrf / optimizer warm-up / weight decay | 0.01 / 0.05 / 5.0 / 0.001 |
| FAR L1 / cosine / base auxiliary weight | 1.0 / 0.3 / 0.5 |
| Default seed / mixed precision | 0 / disabled |

For zero-based epoch `t` and planned horizon `T=400`, FAR uses:

```text
t < 20:          0.5 * (0.1 + 0.9*t/20)
20 <= t < 200:   0.5
t >= 200:       0.5 * (1 - 0.8*(t-200)/(T-200))
```

This schedule is updated at every epoch start. Early stopping does not change `T`.
The optimizer policy `auto` and augmentation settings are inherited from the supplied
server script. `optimizer=auto` may choose its own effective learning rate; a configured
`lr0=0.01` is not proof it was used. Verify the historical optimizer and log before
claiming exact reproduction (see the release checklist).

## Evaluation

```bash
python evaluate.py --weights runs/train/selfbuilt_bfr/weights/best.pt --data configs/datasets/selfbuilt.local.yaml --name selfbuilt_test
python evaluate_scales.py --weights runs/train/selfbuilt_bfr/weights/best.pt --data configs/datasets/selfbuilt.local.yaml --output runs/scales/selfbuilt
```

Standard AP evaluation uses the test split and FP32. It writes unrounded overall and
class-wise metrics. Overall F1 is calculated from the reported mean P and R before
rounding. Its default confidence threshold is the framework AP default, 0.001; the
historical standard-AP confidence/NMS settings still need confirmation. Do not substitute
the 0.25 scale-specific prediction threshold for the standard-AP protocol.

Scale AP uses COCOeval, predictions at confidence 0.25, and evaluation `maxDets=100`,
with original-image box areas and the COCO small/medium/large area ranges. The NMS IoU
0.7 is inherited from the supplied configuration, pending historical script verification.

After evaluating both models at seeds 0/1/2:

```bash
python summarize_seeds.py --baseline base0.json base1.json base2.json --bfr bfr0.json bfr1.json bfr2.json
```

This computes mean, sample SD and the two-sided exact paired permutation p-value by
enumerating all eight sign flips. It never substitutes paper values for measured results.

## Server benchmark and ONNX export

```bash
python benchmark.py --weights runs/train/selfbuilt_bfr/weights/best.pt --images /path/to/test/images
python -m pip install -r requirements-export.txt
python export_onnx.py --weights runs/train/selfbuilt_bfr/weights/best.pt
```

The benchmark uses batch 6, FP32, 20 warm-up passes and 50 measured passes. FPS is
computed from preprocessing + inference + postprocessing profiles; image decoding is
excluded. Peak memory means PyTorch peak allocated tensor memory. GFLOPs and total
retained parameters are counted after Conv-BN fusion, including FAR parameters; FAR
forward computation is bypassed in inference. The benchmark uses a fixed batch of six
decoded images and is newly implemented, not a recovered historical benchmark script.

ONNX export uses input 640x640, batch 1, FP32, opset 12, no embedded NMS. Only the
inference graph is exported; its unused FAR initializers need not remain in the ONNX
file. Retained PyTorch FAR parameters and the exported ONNX graph are distinct artifacts.
The Raspberry Pi timed deployment script and desktop GUI are outside this initial
training-source release; do not attribute new deployment timings to it.

## License

Ultralytics-derived source retains AGPL-3.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE.md).
Paper citation metadata and the final repository URL will be added when supplied.
