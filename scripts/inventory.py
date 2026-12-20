
from pathlib import Path
import csv
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRAMES_DIR = PROJECT_ROOT / "dataset" / "frames"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "metadata"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def inspect_dataset():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for video_dir in sorted(FRAMES_DIR.iterdir()):

        if not video_dir.is_dir():
            continue

        for image_path in sorted(video_dir.iterdir()):

            if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Unreadable: {image_path.name}")
                continue

            height, width = image.shape[:2]

            records.append({
                "video_source": video_dir.name,
                "filename": image_path.name,
                "width": width,
                "height": height,
                "file_path": str(image_path.relative_to(PROJECT_ROOT))
            })

    csv_path = OUTPUT_DIR / "dataset_inventory.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_source",
                "filename",
                "width",
                "height",
                "file_path"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nDATASET INVENTORY COMPLETED")
    print("=" * 45)
    print(f"Total readable frames: {len(records)}")

    for source in sorted(set(r["video_source"] for r in records)):
        count = sum(r["video_source"] == source for r in records)
        print(f"{source}: {count} frames")

    print(f"\nSaved inventory: {csv_path}")


if __name__ == "__main__":
    inspect_dataset()