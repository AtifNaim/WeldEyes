"""
eval_hef_emulator.py - Test the QUANTIZED (INT8) model accuracy on your laptop,
without the IRIV / Hailo-8L, using the Hailo Dataflow Compiler emulator.

Run inside the same Linux / WSL environment where you compile the .hef:
    python eval_hef_emulator.py --har best_quantized.har --test dataset_local/test

--har   the *quantized* .har produced by the optimize step (runner.optimize(...) then
        runner.save_har('best_quantized.har')), i.e. the model just before compile().

Why: the .pt runs in float32, but the Hailo NPU runs an INT8-quantized version.
Accuracy can drop after quantization, so report both numbers.

NOTE: written against the DFC Python API (hailo_sdk_client: ClientRunner,
InferenceContext). Check it against your DFC version's user guide if an
import or call name differs.
"""
import argparse
import os

import cv2
import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def load(path, size):
    # Same preprocessing as HailoInferenceEngine.predict_crop() in Master.inspection.py:
    # BGR crop -> resize -> RGB, raw 0-255 values (normalization must be inside the .hef).
    img = cv2.imread(path)
    img = cv2.resize(img, (size, size))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--har', required=True)
    ap.add_argument('--test', default='dataset_local/test')
    ap.add_argument('--imgsz', type=int, default=224)
    args = ap.parse_args()

    # Class order = alphabetical folder names (same order Ultralytics used in training)
    classes = sorted(d for d in os.listdir(args.test) if os.path.isdir(os.path.join(args.test, d)))
    paths, labels = [], []
    for i, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(args.test, c))):
            if f.lower().endswith(IMG_EXT):
                paths.append(os.path.join(args.test, c, f))
                labels.append(i)

    batch = np.stack([load(p, args.imgsz) for p in paths])
    runner = ClientRunner(har=args.har)
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
        out = runner.infer(ctx, batch)
    out = np.asarray(out).reshape(len(paths), -1)
    preds = out.argmax(axis=1)

    cm = np.zeros((len(classes), len(classes)), int)
    for a, p, path in zip(labels, preds, paths):
        cm[a, p] += 1
        flag = 'OK' if a == p else 'WRONG'
        print(f"{os.path.basename(path)[:42]:<42} | {classes[a].upper():<8} | {classes[p].upper():<8} | {flag}")

    acc = 100 * np.trace(cm) / cm.sum()
    print('=' * 60)
    print(f"QUANTIZED (INT8, Hailo emulator) ACCURACY: {acc:.2f}%  ({np.trace(cm)}/{cm.sum()})")
    print('Confusion matrix (rows = actual, cols = predicted):', [c.upper() for c in classes])
    print(cm)
    print('=' * 60)


if __name__ == '__main__':
    main()
