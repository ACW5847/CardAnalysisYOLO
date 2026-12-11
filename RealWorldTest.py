# Anthony Wert
# CMPSC 489
# Final real-world playing card detection

from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO("models/best.pt")

    results = model.predict(
        source="RealWorldImages",
        imgsz=416,
        conf=0.25,
        device="cpu",
        agnostic_nms=True,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(Path("Results").resolve()),
        name="FinalRealWorldTest",
        exist_ok=True
    )

    total_cards = 0

    for result in results:

        print(f"\nImage: {Path(result.path).name}")
        print(f"Cards detected: {len(result.boxes)}")

        total_cards += len(result.boxes)

        for box in result.boxes:

            class_id = int(box.cls.item())
            confidence = box.conf.item()

            print(
                f"{model.names[class_id]}: "
                f"{confidence * 100:.2f}%"
            )

    print("\nFINAL TEST SUMMARY")
    print(f"Images tested: {len(results)}")
    print(f"Total detections: {total_cards}")
    print("\nTesting complete.")