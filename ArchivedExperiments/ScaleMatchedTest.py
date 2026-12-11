# Anthony Wert
# CMPSC 489
# Scale-matched two-stage playing card detection

from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
import math
import time


# Resize a card to match the training object scale
def prepare_card(crop, target_area=0.103, size=640):

    height, width = crop.shape[:2]

    desired_area = target_area * size * size
    scale = math.sqrt(desired_area / (width * height))

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    interpolation = (
        cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        crop,
        (new_width, new_height),
        interpolation=interpolation
    )

    # Create a neutral background
    canvas = np.full(
        (size, size, 3),
        114,
        dtype=np.uint8
    )

    x = (size - new_width) // 2
    y = (size - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas, (x, y, x + new_width, y + new_height)


# Calculate bounding box overlap
def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


if __name__ == "__main__":

    weights = Path(
        "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    model = YOLO(str(weights))

    source = Path("../PreliminaryImages")
    output = Path("../Results/ScaleMatchedResults")
    crops = output / "ProcessedCards"

    output.mkdir(exist_ok=True)
    crops.mkdir(exist_ok=True)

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

        for index, box in enumerate(first_result.boxes):

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            original_class = int(box.cls.item())
            original_conf = box.conf.item()

            final_class = original_class
            final_conf = original_conf

            crop = image[y1:y2, x1:x2]

            # Stage 2: Match training object scale
            if crop.size > 0:

                crop_height, crop_width = crop.shape[:2]

                # Avoid invalid or unusually shaped crops
                ratio = crop_width / crop_height

                if 0.103 < ratio < 1 / 0.103:

                    prepared, target_box = prepare_card(crop)

                    cv2.imwrite(
                        str(crops / f"{image_path.stem}_{index}.jpg"),
                        prepared
                    )

                    second_result = model.predict(
                        source=prepared,
                        imgsz=640,
                        conf=0.25,
                        agnostic_nms=True,
                        device="cpu",
                        verbose=False
                    )[0]

                    candidates = []

                    for prediction in second_result.boxes:

                        overlap = calculate_iou(
                            prediction.xyxy[0].tolist(),
                            target_box
                        )

                        if overlap >= 0.5:
                            candidates.append(prediction)

                    if candidates:

                        best = max(
                            candidates,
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

    print("\nScale-matched testing complete.")
    print(f"Total time: {time.time() - start:.2f} seconds")
    print("Results saved to:", output.resolve())