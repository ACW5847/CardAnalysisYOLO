# Anthony Wert
# CMPSC 489
# Verify trained model class mappings

from pathlib import Path
from ultralytics import YOLO
import random

model = YOLO(
    "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
)

source = Path("../dataset_clean/train/images")

images = sorted([
    p for p in source.iterdir()
    if p.suffix.lower() in
    [".jpg", ".jpeg", ".png", ".webp"]
])

random.seed(42)

samples = random.sample(images, min(20, len(images)))

for image in samples:

    result = model.predict(
        source=str(image),
        imgsz=640,
        conf=0.25,
        device="cpu",
        save=True,
        project="LabelCheckResults",
        name="TrainingImages",
        exist_ok=True,
        verbose=False
    )[0]

    print(f"\nImage: {image.name}")

    for box in result.boxes:

        class_id = int(box.cls.item())
        confidence = box.conf.item()

        print(
            f"{model.names[class_id]}: "
            f"{confidence * 100:.2f}%"
        )

print("\nLabel checking complete.")