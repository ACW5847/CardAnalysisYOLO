# Anthony Wert
# CMPSC 489
# Analyze playing card bounding box sizes

from pathlib import Path
import numpy as np

widths = []
heights = []
areas = []
aspect_ratios = []

labels = Path("../dataset_clean/train/labels")

for file in labels.glob("*.txt"):

    for line in file.read_text().splitlines():

        values = line.split()

        if len(values) != 5:
            continue

        class_id, x, y, w, h = map(float, values)

        widths.append(w)
        heights.append(h)
        areas.append(w * h)

        if h > 0:
            aspect_ratios.append(w / h)

if not areas:
    raise RuntimeError("No training annotations found.")

print("TRAINING CARD SCALE ANALYSIS")
print("----------------------------")
print(f"Total cards: {len(areas)}")

print(f"\nMedian width: {np.median(widths)*100:.2f}%")
print(f"Median height: {np.median(heights)*100:.2f}%")
print(f"Median area: {np.median(areas)*100:.2f}%")

print(f"\nMean width: {np.mean(widths)*100:.2f}%")
print(f"Mean height: {np.mean(heights)*100:.2f}%")
print(f"Mean area: {np.mean(areas)*100:.2f}%")

print("\nBounding box area percentiles:")

for p in [10, 25, 50, 75, 90]:
    value = np.percentile(areas, p)
    print(f"{p}th percentile: {value*100:.2f}%")

print("\nMedian normalized aspect ratio:")
print(f"{np.median(aspect_ratios):.3f}")