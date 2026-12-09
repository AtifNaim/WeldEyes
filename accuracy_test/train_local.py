"""
train_local.py - Train the YOLO classification model on your laptop.

Usage:
    python train_local.py --data dataset_local --model yolo26n-cls.pt --epochs 30

Uses train/ for learning and val/ for choosing best.pt. test/ is NOT touched here.
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_local')
    ap.add_argument('--model', default='yolo26n-cls.pt', help="yolo26n-cls.pt or yolov8n-cls.pt")
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=224)   # same as Master.inspection.py
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--name', default='rod_inspection_model')
    args = ap.parse_args()

    if not os.path.isdir(os.path.join(args.data, 'val')):
        raise SystemExit("No val/ folder found. Run split_dataset.py first "
                         "(otherwise Ultralytics validates on test/ and the accuracy is biased).")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=16,
        seed=args.seed,
        deterministic=True,
        workers=2,
        project='local_runs',
        name=args.name,
        exist_ok=True,
    )

    # Newer Ultralytics versions save under runs/classify/<project>/<name>, so ask the trainer
    save_dir = getattr(getattr(model, 'trainer', None), 'save_dir', None) or os.path.join('local_runs', args.name)
    best = os.path.relpath(os.path.join(str(save_dir), 'weights', 'best.pt'))
    print(f"\nTraining complete. Best model: {best}")
    print(f"Next: python eval_accuracy.py --model {best} --test {os.path.join(args.data, 'test')}")


if __name__ == '__main__':
    main()
