
from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "peopleflow_yolo"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

errors = []
stats = {
    "train": {"images": 0, "labels": 0, "positive": 0, "negative": 0},
    "val": {"images": 0, "labels": 0, "positive": 0, "negative": 0},
}

for split in ("train", "val"):
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    stats[split]["images"] = len(images)

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"

        if "footpath_flow_01" in image_path.name:
            errors.append(f"Holdout image found: {image_path.name}")

        if not label_path.exists():
            errors.append(f"Missing label: {label_path}")
            continue

        stats[split]["labels"] += 1

        image = cv2.imread(str(image_path))
        if image is None:
            errors.append(f"Unreadable image: {image_path}")
            continue

        content = label_path.read_text(encoding="utf-8").strip()

        # Empty labels are valid only for negative images.
        is_negative = image_path.name.startswith(
            ("empty_airport_01__", "empty_corridor_01__", "hall_empty_01__")
        )

        if not content:
            if is_negative:
                stats[split]["negative"] += 1
            else:
                errors.append(f"Unexpected empty positive label: {label_path}")
            continue

        if is_negative:
            errors.append(f"Negative image has annotations: {label_path}")
            continue

        stats[split]["positive"] += 1

        for line_number, line in enumerate(content.splitlines(), start=1):
            parts = line.split()

            if len(parts) != 5:
                errors.append(
                    f"Invalid format: {label_path}, line {line_number}"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(
                    f"Non-numeric annotation: {label_path}, line {line_number}"
                )
                continue

            if class_id != 0:
                errors.append(f"Unexpected class ID in {label_path}")

            if not all(0 <= value <= 1 for value in (x, y, w, h)):
                errors.append(f"Coordinates outside 0-1: {label_path}")

            if w <= 0 or h <= 0:
                errors.append(f"Invalid box dimensions: {label_path}")

            if not (0 <= x - w / 2 and x + w / 2 <= 1):
                errors.append(f"Bounding box exceeds image width: {label_path}")

            if not (0 <= y - h / 2 and y + h / 2 <= 1):
                errors.append(f"Bounding box exceeds image height: {label_path}")

    # Check for label files without corresponding images.
    image_stems = {p.stem for p in images}
    for label_path in label_dir.glob("*.txt"):
        if label_path.stem not in image_stems:
            errors.append(f"Label without matching image: {label_path.name}")

print("\n========== DATASET VERIFICATION ==========")

for split, values in stats.items():
    print(f"\n{split.upper()}")
    for key, value in values.items():
        print(f"{key.capitalize()}: {value}")

print("\n========== RESULT ==========")

if errors:
    print(f"FAILED: {len(errors)} issue(s) found.")
    for error in errors[:50]:
        print("-", error)
    if len(errors) > 50:
        print(f"... and {len(errors) - 50} more.")
else:
    print("PASSED: No structural or annotation-format issues found.")

print("\nNote: This checks label structure, not visual annotation accuracy.")
