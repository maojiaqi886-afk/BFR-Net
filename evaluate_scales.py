"""COCOeval scale AP from YOLO labels and predictions in original image pixels."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="runs/scales")
    args = parser.parse_args()
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset, img2label_paths, IMG_FORMATS
    from bfrnet.runtime import capture_environment

    data = check_det_dataset(args.data, autodownload=False)
    sources = data["test"] if isinstance(data["test"], list) else [data["test"]]
    images = []
    for source in sources:
        p = Path(source)
        if p.is_dir():
            images.extend(q.resolve() for q in p.rglob("*") if q.suffix[1:].lower() in IMG_FORMATS)
        elif p.is_file() and p.suffix == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    q = Path(line.strip())
                    images.append((p.parent / q).resolve() if not q.is_absolute() else q.resolve())
        else:
            raise ValueError(f"Expected test image directory or image-list file: {p}")
    images = sorted(set(images))
    if not images:
        raise ValueError("No test images found")
    labels = img2label_paths([str(p) for p in images])
    missing = [str(p) for p in labels if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing labels; use empty label files for verified background images: {missing[:5]}")
    model = YOLO(args.weights, task="detect")
    ground = {"info": {}, "images": [], "annotations": [], "categories": [
        {"id": int(i), "name": name} for i, name in data["names"].items()]}
    predictions = []
    aid = 1
    results = model.predict(source=[str(p) for p in images], stream=True, batch=1,
                            imgsz=640, conf=0.25, iou=0.7, max_det=300,
                            device=args.device, half=False, verbose=False, save=False)
    processed = 0
    for image_id, result in enumerate(results):
        path, label = images[image_id], labels[image_id]
        processed += 1
        h, w = result.orig_shape
        ground["images"].append({"id": image_id, "file_name": path.name, "height": h, "width": w})
        for line in Path(label).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            values = list(map(float, line.split()))
            if len(values) != 5:
                raise ValueError(f"Expected YOLO detection boxes (5 fields), got: {label}")
            cls, cx, cy, bw, bh = values
            if cls != int(cls) or int(cls) not in data["names"]:
                raise ValueError(f"Invalid category in {label}")
            if not all(0 <= v <= 1 for v in (cx, cy, bw, bh)) or min(bw, bh) <= 0:
                raise ValueError(f"Invalid normalized box in {label}")
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
            ground["annotations"].append({"id": aid, "image_id": image_id,
                "category_id": int(cls), "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
            aid += 1
        for box in result.boxes.data.cpu().tolist():
            x1, y1, x2, y2, confidence, cls = box[:6]
            predictions.append({"image_id": image_id, "category_id": int(cls),
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": confidence})
    if processed != len(images):
        raise RuntimeError(f"Expected {len(images)} results, received {processed}")
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "ground_truth.json").write_text(json.dumps(ground), encoding="utf-8")
    (dest / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    gt = COCO()
    gt.dataset = ground
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {**ground, "annotations": []}
        dt.createIndex()
    evaluation = COCOeval(gt, dt, "bbox")
    evaluation.params.maxDets = [1, 10, 100]
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    precision = evaluation.eval["precision"]  # IoU, recall, category, area, maxDet
    def ap(area_index, iou50=False):
        v = precision[:1 if iou50 else precision.shape[0], :, :, area_index, -1]
        valid = v[v > -1]
        return float(valid.mean()) if valid.size else None
    output = {"protocol": "COCOeval_scale_AP", "confidence": 0.25, "nms_iou": 0.7,
              "max_detections_evaluation": 100, "area_units": "original_image_pixels_squared",
              "small_boundary": 32**2, "large_boundary": 96**2,
              "metrics": {f"AP{suffix}_{name}": ap(i, suffix == "50")
                          for i, name in enumerate(("all", "s", "m", "l")) for suffix in ("50", "")}}
    (dest / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    capture_environment(dest / "environment.json")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
