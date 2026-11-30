"""
Train a YOLO person detector with Ultralytics.

Examples:
  python train.py --data configs/train_all.yaml --model yolov8s.pt --name yolov8s_all
  python train.py --data configs/train_no_c2a.yaml --model yolov8s.pt --name yolov8s_no_c2a
  python train.py --data configs/train_all.yaml --model yolov5su.pt --name yolov5s_all
  python train.py --resume runs/yolov8s_all/weights/last.pt          # continue an interrupted run

Weights end up in <project>/<name>/weights/{best,last}.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="training config YAML")
    ap.add_argument("--model", default="yolov8s.pt", help="COCO-pretrained starting weights")
    ap.add_argument("--name", default="yolov8s_all")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = pick automatically for the GPU")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="False", help="False | ram  (ram = faster if memory allows)")
    ap.add_argument("--patience", type=int, default=15, help="stop early after N epochs without improvement")
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    args = ap.parse_args()

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    cache = False if args.cache.lower() == "false" else args.cache
    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=cache,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=0,
        plots=True,
    )


if __name__ == "__main__":
    main()
