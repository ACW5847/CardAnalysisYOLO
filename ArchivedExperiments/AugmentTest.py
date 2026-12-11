# Anthony Wert
# CMPSC 489
# Test trained YOLO model on real-world photographs

from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":

    weights = Path(
        "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    model = YOLO(str(weights))

    results = model.predict(
        source="PreliminaryImages",
        imgsz=416,
        conf=0.25,
        augment=True,
        agnostic_nms=True,
        device="cpu",
        save=True,
        project="RealWorldResults",
        name="AugmentTest",
        exist_ok=True
    )

    # Display detected cards and confidence scores
    for result in results:

        print(f"\nImage: {Path(result.path).name}")
        print(f"Cards detected: {len(result.boxes)}")

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = box.conf.item()

            print(
                f"{model.names[class_id]}: "
                f"{confidence * 100:.2f}%"
            )

    print("\nTesting complete.")