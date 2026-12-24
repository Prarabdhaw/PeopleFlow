
from pathlib import Path
import shutil
import csv

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Source directories
POSITIVE_IMAGES = PROJECT_DIR / "dataset" / "frames"
POSITIVE_LABELS = PROJECT_DIR / "dataset" / "annotations"

NEGATIVE_IMAGES = PROJECT_DIR / "dataset" / "negative_verified"
NEGATIVE_LABELS = PROJECT_DIR / "dataset" / "negative_annotations"

# Destination
OUTPUT = PROJECT_DIR / "dataset" / "peopleflow_yolo"

# Video-level validation split
POSITIVE_VAL = {
    "airport_flow_01",
    "people_walking_01",
}

NEGATIVE_VAL = {
    "empty_corridor_01",
}

# Deliberately excluded independent test video
EXCLUDED = {"footpath_flow_01"}

splits = ["train", "val"]

# Create destination directories
for split in splits:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

counts = {
    "train": {"positive": 0, "negative": 0},
    "val": {"positive": 0, "negative": 0},
}

manifest = []

def copy_sample(image_path, label_path, video_name, split, sample_type):

    if not label_path.exists():
        raise FileNotFoundError(f"Missing label: {label_path}")

    # Positive labels must contain person annotations.
    if sample_type == "positive":
        content = label_path.read_text(encoding="utf-8").strip()

        if not content:
            raise ValueError(f"Empty positive label: {label_path}")

    # Negative labels must be empty.
    else:
        if label_path.stat().st_size != 0:
            raise ValueError(f"Non-empty negative label: {label_path}")

    # Unique filenames prevent collisions between videos.
    filename = f"{video_name}__{image_path.name}"
    label_filename = Path(filename).with_suffix(".txt")

    destination_image = OUTPUT / "images" / split / filename
    destination_label = OUTPUT / "labels" / split / label_filename

    shutil.copy2(image_path, destination_image)
    shutil.copy2(label_path, destination_label)

    counts[split][sample_type] += 1

    manifest.append({
        "filename": filename,
        "source_video": video_name,
        "split": split,
        "type": sample_type,
        "image": str(destination_image.relative_to(OUTPUT)),
        "label": str(destination_label.relative_to(OUTPUT)),
    })


# --------------------------------------------------
# 1. Process positive images
# --------------------------------------------------

print("\nProcessing positive samples...\n")

for video_folder in sorted(POSITIVE_IMAGES.iterdir()):

    if not video_folder.is_dir():
        continue

    video_name = video_folder.name

    if video_name in EXCLUDED:
        print(f"EXCLUDED TEST VIDEO: {video_name}")
        continue

    label_folder = POSITIVE_LABELS / video_name

    if not label_folder.exists():
        print(f"Skipping folder without labels: {video_name}")
        continue

    split = "val" if video_name in POSITIVE_VAL else "train"

    images = sorted(video_folder.glob("*.jpg"))

    for image_path in images:

        label_path = label_folder / f"{image_path.stem}.txt"

        copy_sample(
            image_path,
            label_path,
            video_name,
            split,
            "positive"
        )

    print(f"{video_name}: {len(images)} images -> {split}")


# --------------------------------------------------
# 2. Process negative images
# --------------------------------------------------

print("\nProcessing negative samples...\n")

for video_folder in sorted(NEGATIVE_IMAGES.iterdir()):

    if not video_folder.is_dir():
        continue

    video_name = video_folder.name
    label_folder = NEGATIVE_LABELS / video_name

    if not label_folder.exists():
        raise FileNotFoundError(
            f"Missing negative annotation folder: {label_folder}"
        )

    split = "val" if video_name in NEGATIVE_VAL else "train"

    images = sorted(video_folder.glob("*.jpg"))

    for image_path in images:

        label_path = label_folder / f"{image_path.stem}.txt"

        copy_sample(
            image_path,
            label_path,
            video_name,
            split,
            "negative"
        )

    print(f"{video_name}: {len(images)} images -> {split}")


# --------------------------------------------------
# 3. Save dataset manifest
# --------------------------------------------------

manifest_path = OUTPUT / "dataset_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "source_video",
            "split",
            "type",
            "image",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(manifest)


# --------------------------------------------------
# 4. Generate YOLO data.yaml
# --------------------------------------------------

yaml_content = """# PeopleFlow Person Detection Dataset

path: .
train: images/train
val: images/val

nc: 1
names:
  0: person
"""

(OUTPUT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# --------------------------------------------------
# 5. Print summary
# --------------------------------------------------

print("\n========== DATASET SUMMARY ==========")

for split in splits:

    positive = counts[split]["positive"]
    negative = counts[split]["negative"]
    total = positive + negative

    print(f"\n{split.upper()}")
    print(f"Positive images: {positive}")
    print(f"Negative images: {negative}")
    print(f"Total images: {total}")

print("\nTOTAL IMAGES:",
      sum(counts[s]["positive"] + counts[s]["negative"]
          for s in splits))

print("\nManifest:", manifest_path)
print("YOLO configuration:", OUTPUT / "data.yaml")

print("\nDataset preparation completed.")
