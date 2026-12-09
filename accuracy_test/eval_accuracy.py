"""
eval_accuracy.py - Measure accuracy of a trained model on the held-out test images.

Usage:
    python eval_accuracy.py --model local_runs/rod_inspection_model/weights/best.pt --test dataset_local/test
    python eval_accuracy.py --model best.onnx --test dataset_local/test     # ONNX also works

Outputs (in --out folder):
    per_image_results.csv   every test image with actual / predicted / confidence
    metrics.txt             accuracy, confusion matrix, precision / recall / F1 per class
    confusion_matrix.png    figure for your thesis (if matplotlib is installed)
"""
import argparse
import csv
import os

from ultralytics import YOLO

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--test', default='dataset_local/test')
    ap.add_argument('--imgsz', type=int, default=224)
    ap.add_argument('--out', default='eval_results')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = YOLO(args.model, task='classify')
    classes = sorted(d for d in os.listdir(args.test) if os.path.isdir(os.path.join(args.test, d)))
    idx = {c: i for i, c in enumerate(classes)}
    cm = [[0] * len(classes) for _ in classes]   # cm[actual][predicted]
    rows = []

    print(f"{'IMAGE':<42} | {'ACTUAL':<8} | {'PREDICTED':<8} | {'CONF':>6} | RESULT")
    print('-' * 85)
    for actual in classes:
        folder = os.path.join(args.test, actual)
        for name in sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)):
            r = model(os.path.join(folder, name), imgsz=args.imgsz, verbose=False)[0]
            pred = r.names[r.probs.top1].lower()
            conf = float(r.probs.top1conf) * 100
            ok = pred == actual
            if pred not in idx:
                raise SystemExit(f"Model predicted class '{pred}' which has no test folder. "
                                 f"Model classes: {list(r.names.values())}, test folders: {classes}")
            cm[idx[actual]][idx[pred]] += 1
            rows.append([name, actual, pred, f"{conf:.1f}", 'CORRECT' if ok else 'WRONG'])
            print(f"{name[:42]:<42} | {actual.upper():<8} | {pred.upper():<8} | {conf:5.1f}% | {'OK' if ok else 'WRONG'}")

    total = sum(map(sum, cm))
    correct = sum(cm[i][i] for i in range(len(classes)))
    lines = ['=' * 60,
             f"MODEL           : {args.model}",
             f"TEST IMAGES     : {total}",
             f"CORRECT         : {correct}",
             f"ACCURACY        : {100 * correct / total:.2f}%" if total else "ACCURACY        : n/a",
             '',
             'CONFUSION MATRIX (rows = actual, columns = predicted)',
             ' ' * 10 + ''.join(f"{c.upper():>10}" for c in classes)]
    for i, c in enumerate(classes):
        lines.append(f"{c.upper():<10}" + ''.join(f"{v:>10}" for v in cm[i]))

    lines += ['', f"{'CLASS':<10}{'PRECISION':>11}{'RECALL':>9}{'F1':>8}{'SUPPORT':>9}"]
    for i, c in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(len(classes))) - tp
        fn = sum(cm[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        lines.append(f"{c.upper():<10}{p:>11.3f}{rc:>9.3f}{f1:>8.3f}{sum(cm[i]):>9}")

    if 'defect' in idx:
        d = idx['defect']
        missed = sum(cm[d]) - cm[d][d]
        lines += ['', f"MISSED DEFECTS (defect predicted as something else): {missed} of {sum(cm[d])}"]
    lines.append('=' * 60)

    report = '\n'.join(lines)
    print(report)
    with open(os.path.join(args.out, 'metrics.txt'), 'w') as f:
        f.write(report + '\n')
    with open(os.path.join(args.out, 'per_image_results.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'actual', 'predicted', 'confidence_pct', 'result'])
        w.writerows(rows)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4 + len(classes), 3.5 + 0.8 * len(classes)))
        ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(classes)), [c.upper() for c in classes])
        ax.set_yticks(range(len(classes)), [c.upper() for c in classes])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'Confusion matrix (accuracy {100 * correct / total:.1f}%, n={total})')
        vmax = max(max(r) for r in cm) or 1
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i][j], ha='center', va='center',
                        color='white' if cm[i][j] > vmax / 2 else 'black', fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, 'confusion_matrix.png'), dpi=200)
    except ImportError:
        pass
    print(f"Saved results to '{args.out}/'")


if __name__ == '__main__':
    main()
