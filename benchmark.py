"""Paper server protocol: batch 6, FP32, 20 warm-ups, 50 measured passes."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True, help="Directory with at least 6 images")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="runs/benchmark")
    args = parser.parse_args()
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.data.utils import IMG_FORMATS
    from ultralytics.utils.torch_utils import get_flops
    from bfrnet.runtime import capture_environment
    if not torch.cuda.is_available():
        parser.error("Server GPU-memory/FPS protocol requires a CUDA GPU")
    paths = sorted(p for p in Path(args.images).rglob("*") if p.suffix[1:].lower() in IMG_FORMATS)[:6]
    if len(paths) < 6:
        parser.error("At least 6 images are required")
    decoded = [cv2.imread(str(p)) for p in paths]
    if any(x is None for x in decoded):
        parser.error("An input image could not be decoded")
    model = YOLO(args.weights, task="detect")
    options = dict(source=decoded, batch=6, imgsz=640, device=args.device, half=False,
                   conf=0.25, iou=0.7, max_det=300, rect=False, verbose=False, save=False)
    for _ in range(20):
        model.predict(**options)
    device = next(model.predictor.model.model.parameters()).device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    records = []
    for _ in range(50):
        results = model.predict(**options)
        records.append({key: sum(r.speed[key] for r in results) / len(results)
                        for key in ("preprocess", "inference", "postprocess")})
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    average = {key: sum(row[key] for row in records) / len(records) for key in records[0]}
    network = model.predictor.model.model
    # AutoBackend fuses Conv-BN during setup. Count retained FAR parameters too.
    gflops = float(get_flops(network, imgsz=640))
    result = {"batch": 6, "dtype": "FP32", "warmup_passes": 20, "measured_passes": 50,
              "images": [p.name for p in paths], "mean_ms_per_image": average,
              "FPS": 1000.0 / sum(average.values()), "peak_allocated_bytes": peak,
              "peak_allocated_MiB": peak / 1024**2,
              "parameters_after_fusion_including_FAR": sum(p.numel() for p in network.parameters()),
              "GFLOPs": gflops if gflops > 0 else None,
              "notes": "Input decoding/model setup excluded; timing uses predictor stage profiles; fixed six-image batch."}
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    capture_environment(dest / "environment.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
