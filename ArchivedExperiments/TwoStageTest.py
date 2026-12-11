# Anthony Wert
# CMPSC 489
# Two-stage playing card detection

from pathlib import Path
from ultralytics import YOLO
import cv2
import time

if __name__ == "__main__":

    weights = Path(
        "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    model = YOLO(str(weights))

    source = Path("../PreliminaryImages")
    output = Path("../Results/TwoStageResults")
    output.mkdir(exist_ok=True)

    images = sorted([
        p for p in source.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp"]
    ])

    start = time.time()

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        annotated = image.copy()
        height, width = image.shape[:2]

        # Stage 1: Locate cards
        first_result = model.predict(
            source=image,
            imgsz=416,
            conf=0.25,
            agnostic_nms=True,
            device="cpu",
            verbose=False
        )[0]

        print(f"\nImage: {image_path.name}")
        print(f"Cards detected: {len(first_result.boxes)}")

        for box in first_result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            original_class = int(box.cls.item())
            original_conf = box.conf.item()

            final_class = original_class
            final_conf = original_conf

            # Only isolate cards in multi-card images
            if len(first_result.boxes) > 1:

                # Include surrounding background
                pad_x = int((x2 - x1) * 0.30)
                pad_y = int((y2 - y1) * 0.30)

                crop = image[
                    max(0, y1 - pad_y):
                    min(height, y2 + pad_y),
                    max(0, x1 - pad_x):
                    min(width, x2 + pad_x)
                ]

                if crop.size > 0:

                    # Stage 2: Recognize isolated card
                    second_result = model.predict(
                        source=crop,
                        imgsz=416,
                        conf=0.25,
                        agnostic_nms=True,
                        device="cpu",
                        verbose=False
                    )[0]

                    if len(second_result.boxes) > 0:

                        best = max(
                            second_result.boxes,
                            key=lambda b: b.conf.item()
                        )

                        final_class = int(best.cls.item())
                        final_conf = best.conf.item()

            original_name = model.names[original_class]
            final_name = model.names[final_class]

            print(
                f"{original_name} "
                f"({original_conf * 100:.2f}%) -> "
                f"{final_name} "
                f"({final_conf * 100:.2f}%)"
            )

            # Draw final prediction
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                annotated,
                f"{final_name} {final_conf * 100:.1f}%",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imwrite(
            str(output / image_path.name),
            annotated
        )

    print("\nTwo-stage testing complete.")
    print(f"Total time: {time.time() - start:.2f} seconds")
    print("Results saved to:", output.resolve())