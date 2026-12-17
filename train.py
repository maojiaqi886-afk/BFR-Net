"""Shared training entry for both datasets. Run from the repository root."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train BFR-Net with the paper configuration")
    parser.add_argument("--data", required=True, help="Dataset YAML with the original fixed splits")
    parser.add_argument("--weights", required=True, help="Local YOLOv12n pretrained checkpoint")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--variant", choices=("baseline", "bfsa", "far", "bfr"), default="bfr")
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="bfrnet")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved options without importing Torch")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    options = json.loads((root / "configs/train.yaml").read_text(encoding="utf-8"))
    options.update(data=str(Path(args.data).resolve()), pretrained=str(Path(args.weights).resolve()),
                   seed=args.seed, device=args.device, name=args.name, project=args.project)
    model_yaml = root / f"configs/yolo12n_{args.variant}.yaml"
    if args.variant in ("baseline", "bfsa"):
        for key in ("fr_weight", "fr_l1_weight", "fr_cosine_weight"):
            options.pop(key)
    if args.dry_run:
        print(json.dumps({"model": str(model_yaml), "options": options}, indent=2))
        return
    for path in (args.data, args.weights):
        if not Path(path).is_file():
            parser.error(f"Missing required local file: {path}")
    from ultralytics import YOLO
    from bfrnet.trainer import DetectionBFSAFRNeckTrainer
    from bfrnet.runtime import capture_environment
    capture_environment(Path(args.project) / f"environment_{args.name}_seed{args.seed}.json")
    model = YOLO(str(model_yaml), task="detect")
    if args.variant in ("far", "bfr"):
        model.train(trainer=DetectionBFSAFRNeckTrainer, **options)
    else:
        model.train(**options)


if __name__ == "__main__":
    main()
