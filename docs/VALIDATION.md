# Validation performed for this release candidate

These are software checks on CPU with synthetic inputs, not a reproduction of paper
accuracy, statistical significance, server FPS or Raspberry Pi throughput.

Runtime: Windows, Python 3.11.9, PyTorch 2.2.2+cpu, torchvision 0.17.2+cpu,
NumPy 1.26.4. The paper's training runtime is Linux/Python 3.11.14/CUDA 12.1;
GPU training and deployment still need checking in that environment.

Passed:

- Python syntax and static module path checks for the assembled source tree.
- Editable package installation with both ultralytics and bfrnet namespaces.
- Five dependency-free tests for paper settings, schedule boundaries and exact
  paired permutation calculations.
- Model training forward, scalar detection+FAR loss, backward gradients, detached
  P3 target, inference FAR bypass and retained auxiliary parameters.
- All four main architecture variants constructed at both six and three classes.
  See MODEL_COMPLEXITY_CHECK.json for measured counts and GFLOPs.
- A one-epoch synthetic CPU train/validate/save/reload/predict integration check.
  The planned horizon stayed 400 and an epoch-end callback stopped after one epoch.
  Synthetic input size/batch/workers were 64/2/0, not the paper's 640/6/8.
- Standard/class-wise AP entry on synthetic data.
- Scale-AP entry through COCOeval, including the empty-prediction path. Missing
  ground-truth scales are reported as null, not fabricated zero-valued observations.
- FP32 ONNX export at 640x640, batch 1, opset 12 with no embedded NMS.
- ONNX checker and ONNX Runtime 1.31.0 CPU inference. Output shape [1,10,8400]
  for six classes; maximum absolute difference from PyTorch was 0.0001220703125
  on the comparison input, within rtol=0.001 and atol=0.001.
- No FAR auxiliary initializers in the exported inference graph.

Not verified here: complete real-data training, historical result correspondence,
all internal/attention ablation workflows, GPU benchmark measurements, Raspberry Pi
timing, desktop GUI integration, exact original environment and dataset split mapping.

The six-class fused BFR-Net count is 2,590,950 including 16,448 FAR parameters.
Current inference profiling yields 6.6371968 GFLOPs, rounded 6.6; the manuscript's
self-built table says 6.7 and requires investigation before claiming correspondence.
