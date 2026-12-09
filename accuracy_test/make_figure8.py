"""
make_figure8.py - Build Figure 8: every wrongly classified test image, labelled.

Run in the 'iriv thing' folder:
    python make_figure8.py

Reads each run's per_image_results.csv, takes the rows marked WRONG, and saves
figure8_wrong_images.png with one labelled tile per mistake.
"""
import csv
import os

from PIL import Image, ImageDraw, ImageFont

RUNS = [
    ("Run 1", "eval_results_35", "dataset_testing_35"),
    ("Run 2", "eval_results_35_s2", "dataset_testing_35_s2"),
    ("Run 3", "eval_results_35_s3", "dataset_testing_35_s3"),
    ("Run 4", "eval_results_35_s4", "dataset_testing_35_s4"),
    ("Run 5", "eval_results_35_s5", "dataset_testing_35_s5"),
]
TILE = 240          # image size in px
COLS = 3
LABEL_H = 92
GAP = 24
PAD = 30


def font(size, bold=False):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    items = []
    for run, eval_dir, data_dir in RUNS:
        csv_path = os.path.join(eval_dir, "per_image_results.csv")
        if not os.path.exists(csv_path):
            print(f"[skip] {csv_path} not found")
            continue
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["result"] != "WRONG":
                    continue
                img_path = os.path.join(data_dir, "test", row["actual"], row["image"])
                if not os.path.exists(img_path):
                    print(f"[missing] {img_path}")
                    continue
                items.append((run, row, img_path))
                print(f"{run}: {row['image']}  actual={row['actual']}  predicted={row['predicted']}  ({row['confidence_pct']}%)")

    if not items:
        raise SystemExit("No WRONG rows found.")

    rows = (len(items) + COLS - 1) // COLS
    cols = min(COLS, len(items))
    W = PAD * 2 + cols * TILE + (cols - 1) * GAP
    H = PAD * 2 + rows * (TILE + LABEL_H) + (rows - 1) * GAP
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_bold, f_reg = font(24, True), font(20)

    for i, (run, row, path) in enumerate(items):
        x = PAD + (i % COLS) * (TILE + GAP)
        y = PAD + (i // COLS) * (TILE + LABEL_H + GAP)
        canvas.paste(Image.open(path).convert("RGB").resize((TILE, TILE), Image.LANCZOS), (x, y))
        d.text((x, y + TILE + 10), run, font=f_bold, fill=(20, 33, 43))
        d.text((x, y + TILE + 40), f"Actual: {row['actual'].upper()}", font=f_reg, fill=(20, 33, 43))
        d.text((x, y + TILE + 64), f"AI: {row['predicted'].upper()} ({row['confidence_pct']}%)",
               font=f_reg, fill=(154, 52, 18))

    canvas.save("figure8_wrong_images.png")
    print(f"\nSaved figure8_wrong_images.png with {len(items)} images.")
    os.startfile("figure8_wrong_images.png") if hasattr(os, "startfile") else None


if __name__ == "__main__":
    main()
