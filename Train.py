# Anthony Wert
# CMPSC 489
# Train YOLOv8 for playing card detection

from pathlib import Path
from ultralytics import YOLO
import time

if __name__ == "__main__":

    dataset = Path("dataset_clean/data.yaml").resolve()

    # Load pretrained YOLOv8 nano model
    model = YOLO("yolov8n.pt")

    start = time.time()

    # Train the model
    model.train(
        data=str(dataset),
        epochs=50,
        imgsz=640,
        batch=16,
        device="cpu",
        workers=0,
        seed=42,
        plots=True,
        project="TrainingResults",
        name="PlayingCards"
    )

    elapsed = time.time() - start

    print(f"\nTotal training time: {elapsed / 60:.2f} minutes")