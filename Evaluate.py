# Anthony Wert
# CMPSC 489
# Evaluate trained YOLO model on the test dataset

from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":

    weights = Path(
        "runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    dataset = Path("dataset_clean/data.yaml").resolve()

    model = YOLO(str(weights))

    # Evaluate on the separate test split
    results = model.val(
        data=str(dataset),
        split="test",
        imgsz=640,
        batch=16,
        device="cpu",
        workers=0,
        plots=True,
        project="TestingResults",
        name="OnlineTest"
    )

    # Print performance metrics
    print("\nFINAL TEST RESULTS")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")