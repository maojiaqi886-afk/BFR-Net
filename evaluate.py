"""Standard test AP and class-wise AP. Scale-specific COCO AP is a separate protocol."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Ultralytics AP default; historical standard-AP threshold still needs verification")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU, not the AP evaluation IoUs")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--name", default="bfrnet_test")
    args = parser.parse_args()
    from ultralytics import YOLO
    from bfrnet.runtime import capture_environment
    model = YOLO(args.weights, task="detect")
    metrics = model.val(data=args.data, split="test", imgsz=640, batch=args.batch,
                        device=args.device, half=False, conf=args.conf, iou=args.iou,
                        max_det=args.max_det, plots=True, project="runs/eval", name=args.name)
    p, r, ap50, ap = map(float, metrics.box.mean_results())
    classes = []
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        cp, cr, ca50, ca = map(float, metrics.box.class_result(i))
        classes.append({"class_id": int(cls_id), "name": model.names[int(cls_id)],
                        "P": cp, "R": cr, "AP50": ca50, "AP50_95": ca})
    result = {"protocol": "standard_AP", "P": p, "R": r,
              "F1": 2 * p * r / (p + r) if p + r else 0.0,
              "mAP50": ap50, "mAP50_95": ap, "classes": classes,
              "settings": vars(args), "rounding": "Only round when presenting tables"}
    dest = Path(metrics.save_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    capture_environment(dest / "environment.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
