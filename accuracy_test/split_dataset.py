"""
split_dataset.py - Split cropped ROI images into train / val / test folders.

Usage (on your laptop):
    python split_dataset.py --src dataset_shared --dst dataset_local --test 8 --val 6 --seed 42
    python split_dataset.py --src dataset_shared --dst dataset_local --classes defect selected_pass:pass waiting --max-train 24
      (selected_pass:pass = take images from folder 'selected_pass', save them as class 'pass')

--src   folder with one sub-folder per class (pass/, defect/, waiting/ ...),
        e.g. a copy of /home/pi/iriv-edgeai-examples/dataset_shared
--dst   output folder (will contain train/, val/, test/)
--test  images per class held out for the FINAL accuracy test (never seen in training)
--val   images per class used during training to pick best.pt
--seed  fixed seed so the split is reproducible (report it in your thesis)

Why a separate val split?
    If an Ultralytics classification dataset has no val/ folder, Ultralytics silently
    uses test/ for validation and picks best.pt by TEST accuracy. The test result is
    then no longer an unbiased measurement.
"""
import argparse
import csv
import os
import random
import shutil

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', default='dataset_local')
    ap.add_argument('--test', type=int, default=8)
    ap.add_argument('--val', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--classes', nargs='*', default=None,
                    help="Optional subset. Use folder:class to rename, "
                         "e.g. --classes defect selected_pass:pass waiting")
    ap.add_argument('--max-train', type=int, default=None,
                    help="Optional cap on TRAIN images per class (balances classes)")
    args = ap.parse_args()

    if os.path.exists(args.dst) and os.listdir(args.dst):
        raise SystemExit(f"'{args.dst}' already exists and is not empty. Delete it or choose another --dst.")

    specs = args.classes or sorted(d for d in os.listdir(args.src)
                                   if os.path.isdir(os.path.join(args.src, d)))
    pairs = [tuple(s.split(':', 1)) if ':' in s else (s, s) for s in specs]   # (source folder, class name)
    rng = random.Random(args.seed)
    manifest = []

    print(f"{'SOURCE FOLDER':<15} {'CLASS':<10} {'TOTAL':>6} {'TRAIN':>6} {'VAL':>5} {'TEST':>5}")
    for folder, cls in pairs:
        files = sorted(f for f in os.listdir(os.path.join(args.src, folder)) if f.lower().endswith(IMG_EXT))
        rng.shuffle(files)
        n_test, n_val = args.test, args.val
        if len(files) < n_test + n_val + 5:
            raise SystemExit(f"Class '{cls}' has only {len(files)} images - need at least {n_test + n_val + 5}.")

        splits = {
            'test': files[:n_test],
            'val': files[n_test:n_test + n_val],
            'train': files[n_test + n_val:][:args.max_train] if args.max_train else files[n_test + n_val:],
        }
        for split, names in splits.items():
            out_dir = os.path.join(args.dst, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for name in names:
                shutil.copy2(os.path.join(args.src, folder, name), os.path.join(out_dir, name))
                manifest.append((split, cls, folder, name))
        used = sum(len(v) for v in splits.values())
        print(f"{folder:<15} {cls:<10} {len(files):>6} {len(splits['train']):>6} {len(splits['val']):>5} "
              f"{len(splits['test']):>5}" + (f"   ({len(files) - used} unused)" if used < len(files) else ""))

    with open(os.path.join(args.dst, 'split_manifest.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'class', 'source_folder', 'filename'])
        w.writerows(manifest)
    print(f"\nSplit saved to '{args.dst}' (seed={args.seed}). File list: {args.dst}/split_manifest.csv")


if __name__ == '__main__':
    main()
