
from pathlib import Path
import cv2
import shutil

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

FRAMES_DIR = PROJECT_DIR / "dataset" / "frames"
CANDIDATES_DIR = PROJECT_DIR / "dataset" / "negative_candidates"

CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
SAMPLE_EVERY = 1
MIN_WIDTH = 320
MIN_HEIGHT = 240

total_frames = 0
candidate_count = 0

print("Scanning extracted frames...\n")

for video_folder in sorted(FRAMES_DIR.iterdir()):

    if not video_folder.is_dir():
        continue

    image_files = sorted(video_folder.glob("*.jpg"))

    print(f"Processing: {video_folder.name}")

    for index, image_path in enumerate(image_files):

        total_frames += 1

        if index % SAMPLE_EVERY != 0:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        height, width = image.shape[:2]

        if width < MIN_WIDTH or height < MIN_HEIGHT:
            continue

        # Preserve original folder structure
        output_folder = CANDIDATES_DIR / video_folder.name
        output_folder.mkdir(parents=True, exist_ok=True)

        output_path = output_folder / image_path.name

        shutil.copy2(image_path, output_path)

        candidate_count += 1

print("\n========== SUMMARY ==========")
print(f"Total frames scanned: {total_frames}")
print(f"Candidate frames copied: {candidate_count}")
print(f"Output directory: {CANDIDATES_DIR}")
print("=============================")
