
from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "peopleflow_yolo"

for split in ("train", "val"):
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    print(f"\n{'=' * 65}")
    print(f"{split.upper()} BOUNDARY ISSUES")
    print("=" * 65)

    issue_count = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = image_dir / f"{label_path.stem}.jpg"

        if not image_path.exists():
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        height, width = image.shape[:2]

        for line_no, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            parts = line.split()
            if len(parts) != 5:
                continue

            class_id = parts[0]
            x, y, w, h = map(float, parts[1:])

            left = x - w / 2
            right = x + w / 2
            top = y - h / 2
            bottom = y + h / 2

            issues = []

            if left < 0:
                issues.append(f"left={left:.4f}")
            if right > 1:
                issues.append(f"right={right:.4f}")
            if top < 0:
                issues.append(f"top={top:.4f}")
            if bottom > 1:
                issues.append(f"bottom={bottom:.4f}")

            if issues:
                issue_count += 1
                print(f"\nImage: {label_path.stem}.jpg")
                print(f"Line: {line_no}")
                print(f"Image size: {width} x {height}")
                print(f"Original label: {line}")
                print(
                    f"Box edges (pixels): "
                    f"L={left * width:.1f}, "
                    f"T={top * height:.1f}, "
                    f"R={right * width:.1f}, "
                    f"B={bottom * height:.1f}"
                )
                print("Issues:", ", ".join(issues))

    print(f"\nTotal offending boxes in {split}: {issue_count}")
