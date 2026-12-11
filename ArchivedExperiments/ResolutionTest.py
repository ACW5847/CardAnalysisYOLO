# Anthony Wert
# CMPSC 489
# Compare object detection at different input resolutions

from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":

    weights = Path(
        "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    model = YOLO(str(weights))

    resolutions = [256, 320, 384, 416, 480, 640]

    for size in resolutions:

        print(f"\nINPUT RESOLUTION: {size}")

        results = model.predict(
            source="PreliminaryImages",
            imgsz=size,
            conf=0.25,
            device="cpu",
            save=True,
            verbose=False,
            project="RealWorldResults",
            name=f"Resolution_{size}",
            exist_ok=True
        )

        for result in results:

            print(f"\nImage: {Path(result.path).name}")

            if len(result.boxes) == 0:
                print("No detections")

            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = box.conf.item()

                print(
                    f"{model.names[class_id]}: "
                    f"{confidence * 100:.2f}%"
                )