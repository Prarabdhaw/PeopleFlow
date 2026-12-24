
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "peopleflow_yolo"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "annotation_audit"
PREVIEW_DIR = OUTPUT_DIR / "previews"

MODEL_NAME = "yolo11n.pt"

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 960

# =========================================================
# SETUP
# =========================================================

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_NAME)

report_rows = []

total_images = 0
total_gt = 0
total_predictions = 0
total_matched = 0
total_unmatched_gt = 0
total_unmatched_predictions = 0

# =========================================================
# FUNCTIONS
# =========================================================

def load_ground_truth(label_path, image_width, image_height):
    boxes = []

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    content = label_path.read_text(encoding="utf-8").strip()

    if not content:
        return boxes

    for line in content.splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        if class_id != 0:
            continue

        x, y, w, h = map(float, parts[1:])

        x1 = (x - w / 2) * image_width
        y1 = (y - h / 2) * image_height
        x2 = (x + w / 2) * image_width
        y2 = (y + h / 2) * image_height

        boxes.append([x1, y1, x2, y2])

    return boxes


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(
        0, box_a[3] - box_a[1]
    )

    area_b = max(0, box_b[2] - box_b[0]) * max(
        0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def match_boxes(gt_boxes, predicted_boxes):
    candidates = []

    for gt_index, gt_box in enumerate(gt_boxes):
        for pred_index, pred_box in enumerate(predicted_boxes):
            iou = calculate_iou(gt_box, pred_box)

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gt_index, pred_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()

    for iou, gt_index, pred_index in candidates:
        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

    unmatched_gt = [
        i for i in range(len(gt_boxes))
        if i not in matched_gt
    ]

    unmatched_predictions = [
        i for i in range(len(predicted_boxes))
        if i not in matched_predictions
    ]

    return matched_gt, matched_predictions, unmatched_gt, unmatched_predictions


def draw_audit_preview(
    image,
    gt_boxes,
    predicted_boxes,
    unmatched_gt,
    unmatched_predictions,
    output_path
):
    preview = image.copy()

    # All ground-truth boxes: green
    for index, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            preview, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

    # Unmatched ground-truth boxes: yellow
    for index in unmatched_gt:
        x1, y1, x2, y2 = map(
            int, gt_boxes[index]
        )

        cv2.rectangle(
            preview, (x1, y1), (x2, y2),
            (0, 255, 255), 3
        )

        cv2.putText(
            preview, "GT NOT MATCHED",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 255), 2
        )

    # Unmatched predictions: red
    for index in unmatched_predictions:
        x1, y1, x2, y2 = map(
            int, predicted_boxes[index]
        )

        cv2.rectangle(
            preview, (x1, y1), (x2, y2),
            (0, 0, 255), 3
        )

        cv2.putText(
            preview, "PREDICTION NOT MATCHED",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 255), 2
        )

    cv2.imwrite(str(output_path), preview)


# =========================================================
# AUDIT DATASET
# =========================================================

for split in ("train", "val"):

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(f"\nAuditing {split.upper()}: {len(image_paths)} images")

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        height, width = image.shape[:2]

        label_path = label_dir / f"{image_path.stem}.txt"

        gt_boxes = load_ground_truth(
            label_path, width, height
        )

        results = model.predict(
            source=image,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        predicted_boxes = []

        if results and results[0].boxes is not None:
            predicted_boxes = (
                results[0].boxes.xyxy.cpu().numpy().tolist()
            )

        (
            matched_gt,
            matched_predictions,
            unmatched_gt,
            unmatched_predictions
        ) = match_boxes(gt_boxes, predicted_boxes)

        is_negative = len(gt_boxes) == 0

        if unmatched_gt and unmatched_predictions:
            status = "GT_AND_PREDICTION_MISMATCH"
        elif unmatched_gt:
            status = "ANNOTATED_PERSON_NOT_DETECTED"
        elif unmatched_predictions and is_negative:
            status = "PREDICTION_ON_NEGATIVE"
        elif unmatched_predictions:
            status = "POSSIBLE_MISSING_ANNOTATION"
        else:
            status = "MATCHED"

        total_images += 1
        total_gt += len(gt_boxes)
        total_predictions += len(predicted_boxes)
        total_matched += len(matched_gt)
        total_unmatched_gt += len(unmatched_gt)
        total_unmatched_predictions += len(unmatched_predictions)

        preview_path = ""

        if unmatched_gt or unmatched_predictions:
            preview_file = PREVIEW_DIR / (
                f"{split}__{image_path.stem}.jpg"
            )

            draw_audit_preview(
                image,
                gt_boxes,
                predicted_boxes,
                unmatched_gt,
                unmatched_predictions,
                preview_file
            )

            preview_path = str(preview_file)

        report_rows.append({
            "split": split,
            "image": image_path.name,
            "ground_truth_count": len(gt_boxes),
            "prediction_count": len(predicted_boxes),
            "matched_count": len(matched_gt),
            "unmatched_ground_truth": len(unmatched_gt),
            "unmatched_predictions": len(unmatched_predictions),
            "status": status,
            "preview": preview_path
        })

    print(f"Completed {split.upper()} audit.")


# =========================================================
# SAVE REPORT
# =========================================================

report_path = OUTPUT_DIR / "annotation_audit_report.csv"

with open(report_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "image",
            "ground_truth_count",
            "prediction_count",
            "matched_count",
            "unmatched_ground_truth",
            "unmatched_predictions",
            "status",
            "preview"
        ]
    )

    writer.writeheader()
    writer.writerows(report_rows)


# =========================================================
# SUMMARY
# =========================================================

print("\n========== ANNOTATION AUDIT SUMMARY ==========")

print(f"Images audited: {total_images}")
print(f"Ground-truth boxes: {total_gt}")
print(f"YOLO predictions: {total_predictions}")
print(f"Matched boxes: {total_matched}")
print(f"Unmatched ground-truth boxes: {total_unmatched_gt}")
print(f"Unmatched predictions: {total_unmatched_predictions}")

print("\nStatus breakdown:")

for status in sorted(set(row["status"] for row in report_rows)):
    count = sum(
        row["status"] == status
        for row in report_rows
    )
    print(f"{status}: {count}")

print("\nCSV report:", report_path)
print("Visual previews:", PREVIEW_DIR)
print("\nAudit completed. Original labels were not modified.")
