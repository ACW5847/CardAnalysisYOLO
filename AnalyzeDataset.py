# Anthony Wert
# CMPSC 489
# Analyze the cleaned playing card dataset

from pathlib import Path
from collections import Counter
import random
import yaml
import cv2
import matplotlib.pyplot as plt

dataset = Path("dataset_clean")
output = Path("DatasetAnalysis")
output.mkdir(exist_ok=True)

with open(dataset / "data.yaml", "r") as file:
    config = yaml.safe_load(file)

names = config["names"]
total_counts = Counter()

# Analyze each dataset split
for split in ["train", "valid", "test"]:

    images = list((dataset / split / "images").glob("*"))
    labels = list((dataset / split / "labels").glob("*.txt"))

    counts = Counter()

    for label in labels:
        for line in label.read_text().splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[class_id] += 1

    total_counts.update(counts)

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Annotations:", sum(counts.values()))
    print("Classes represented:", len(counts))
    print("Average objects per image:",
          round(sum(counts.values()) / len(images), 2))

# Generate class distribution graph
plt.figure(figsize=(16, 6))

plt.bar(
    names,
    [total_counts[i] for i in range(len(names))]
)

plt.title("Playing Card Dataset Class Distribution")
plt.xlabel("Card Class")
plt.ylabel("Number of Annotations")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(output / "ClassDistribution.png", dpi=200)
plt.close()

# Select 10 random training images
random.seed(42)

images = list((dataset / "train" / "images").glob("*"))
samples = random.sample(images, 10)

for i, image_path in enumerate(samples, start=1):

    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]

    label_path = (
        dataset / "train" / "labels"
        / (image_path.stem + ".txt")
    )

    # Draw annotated bounding boxes
    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        class_id, x, y, w, h = map(float, line.split())
        class_id = int(class_id)

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            image, names[class_id],
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

    cv2.imwrite(
        str(output / f"TrainingSample{i}.jpg"),
        image
    )

print("\nDataset analysis complete.")
print("Results saved to:", output.resolve())