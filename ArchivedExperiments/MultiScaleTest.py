# Anthony Wert
# CMPSC 489
# Multi-scale playing card detection

from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import cv2
import numpy as np
import time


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


# Group predictions belonging to the same object
def combine_predictions(predictions):

    predictions.sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    groups = []

    for prediction in predictions:

        best_group = None
        best_overlap = 0.5

        for group in groups:

            overlap = calculate_iou(
                prediction["box"],
                group[0]["box"]
            )

            if overlap > best_overlap:
                best_overlap = overlap
                best_group = group

        if best_group is None:
            groups.append([prediction])
        else:
            best_group.append(prediction)

    final_predictions = []

    for group in groups:

        # Keep strongest prediction per class and resolution
        unique_votes = {}

        for prediction in group:

            key = (
                prediction["class"],
                prediction["resolution"]
            )

            if key not in unique_votes:
                unique_votes[key] = prediction

        scores = defaultdict(float)

        for prediction in unique_votes.values():

            scores[prediction["class"]] += (
                prediction["confidence"]
            )

        # Select the class with the strongest combined score
        best_class = max(scores, key=scores.get)

        matching = [
            p for p in unique_votes.values()
            if p["class"] == best_class
        ]

        # Require agreement from at least two resolutions
        if len(matching) < 2:
            continue

        confidences = [
            p["confidence"] for p in matching
        ]

        boxes = [
            p["box"] for p in matching
        ]

        final_box = np.average(
            boxes,
            axis=0,
            weights=confidences
        )

        final_predictions.append({
            "class": best_class,
            "confidence": np.mean(confidences),
            "box": final_box,
            "votes": len(matching)
        })

    return final_predictions


if __name__ == "__main__":

    weights = Path(
        "../runs/detect/TrainingResults/PlayingCards/weights/best.pt"
    )

    model = YOLO(str(weights))

    source = Path("../PreliminaryImages")
    output = Path("../Results/MultiScaleResults")
    output.mkdir(exist_ok=True)

    resolutions = [256, 320, 384, 416, 480, 640]

    images = sorted([
        p for p in source.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ])

    start = time.time()

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        predictions = []

        # Run detection at each resolution
        for size in resolutions:

            result = model.predict(
                source=str(image_path),
                imgsz=size,
                conf=0.15,
                device="cpu",
                agnostic_nms=True,
                verbose=False
            )[0]

            for box in result.boxes:

                predictions.append({
                    "class": int(box.cls.item()),
                    "confidence": box.conf.item(),
                    "box": box.xyxy[0].cpu().numpy(),
                    "resolution": size
                })

        final = combine_predictions(predictions)

        print(f"\nImage: {image_path.name}")
        print(f"Cards detected: {len(final)}")

        # Draw final bounding boxes
        for prediction in final:

            name = model.names[prediction["class"]]
            confidence = prediction["confidence"]
            votes = prediction["votes"]

            x1, y1, x2, y2 = map(
                int, prediction["box"]
            )

            print(
                f"{name}: {confidence * 100:.2f}% "
                f"({votes}/{len(resolutions)} resolutions)"
            )

            label = f"{name} {confidence * 100:.1f}%"

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                image,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imwrite(
            str(output / image_path.name),
            image
        )

    print("\nMulti-scale testing complete.")
    print(f"Total time: {time.time() - start:.2f} seconds")
    print("Results saved to:", output.resolve())