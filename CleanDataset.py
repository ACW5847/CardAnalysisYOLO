# Anthony Wert
# CMPSC 489
# Correct playing card dataset labels

from pathlib import Path
from collections import Counter
import shutil
import yaml

source = Path("dataset")
destination = Path("dataset_clean")

# Copy original dataset
if destination.exists():
    raise FileExistsError("Cleaned dataset already exists.")

shutil.copytree(source, destination)

# Load original configuration
with open(source / "data.yaml", "r") as file:
    config = yaml.safe_load(file)

# Remove invalid class and rename Trefoils to Clubs
names = [
    name.replace("Trefoils", "Clubs")
    for name in config["names"]
    if name != "59"
]

# Map incorrect class IDs to correct IDs
mapping = {}

for old_id in range(53):
    if old_id <= 18:
        mapping[old_id] = old_id + 1
    elif old_id == 19:
        mapping[old_id] = names.index("J Hearts")
    elif old_id == 20:
        mapping[old_id] = 0
    else:
        mapping[old_id] = old_id - 1

counts = Counter()
total = 0

# Correct annotations in all three splits
for split in ["train", "valid", "test"]:
    label_folder = destination / split / "labels"

    for label_file in label_folder.glob("*.txt"):
        corrected = []

        for line in label_file.read_text().splitlines():
            parts = line.split()

            if not parts:
                continue

            old_id = int(parts[0])
            new_id = mapping[old_id]

            parts[0] = str(new_id)
            corrected.append(" ".join(parts))

            counts[new_id] += 1
            total += 1

        label_file.write_text("\n".join(corrected) + "\n")

# Update dataset configuration
config["nc"] = len(names)
config["names"] = names
config["path"] = str(destination.resolve())
config["train"] = "train/images"
config["val"] = "valid/images"
config["test"] = "test/images"

with open(destination / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

# Display corrected dataset statistics
print("Dataset cleaning complete.")
print("Number of classes:", len(names))
print("Total annotations:", total)

print("\nClass distribution:")

for class_id, name in enumerate(names):
    print(f"{class_id:2} - {name:12}: {counts[class_id]}")

print("\nCleaned dataset:", destination.resolve())