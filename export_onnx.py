"""Export the inference graph with the auxiliary FAR computation disabled."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    from ultralytics import YOLO
    YOLO(args.weights, task="detect").export(format="onnx", imgsz=640, batch=1,
                                           opset=12, half=False, dynamic=False,
                                           simplify=False, nms=False, device="cpu")


if __name__ == "__main__":
    main()
