
from pathlib import Path
import cv2
import math

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_DIR / "dataset" / "negative_verified"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "negative_previews"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Contact sheet settings
THUMB_WIDTH = 240
THUMB_HEIGHT = 150
LABEL_HEIGHT = 30
COLUMNS = 4
GAP = 12

for video_folder in sorted(SOURCE_DIR.iterdir()):

    if not video_folder.is_dir():
        continue

    images = sorted(video_folder.glob("*.jpg"))

    if not images:
        continue

    print(f"Generating contact sheet: {video_folder.name}")

    rows = math.ceil(len(images) / COLUMNS)

    sheet_width = COLUMNS * THUMB_WIDTH + (COLUMNS + 1) * GAP
    sheet_height = rows * (THUMB_HEIGHT + LABEL_HEIGHT) + (rows + 1) * GAP

    sheet = 255 * __import__("numpy").ones(
        (sheet_height, sheet_width, 3), dtype="uint8"
    )

    for index, image_path in enumerate(images):

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image = cv2.resize(image, (THUMB_WIDTH, THUMB_HEIGHT))

        row = index // COLUMNS
        col = index % COLUMNS

        x = GAP + col * (THUMB_WIDTH + GAP)
        y = GAP + row * (THUMB_HEIGHT + LABEL_HEIGHT + GAP)

        sheet[y:y + THUMB_HEIGHT, x:x + THUMB_WIDTH] = image

        label = image_path.stem

        cv2.putText(
            sheet,
            label,
            (x, y + THUMB_HEIGHT + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    output_path = OUTPUT_DIR / f"{video_folder.name}_contact_sheet.jpg"

    cv2.imwrite(str(output_path), sheet)

    print(f"Saved: {output_path}")

print("\nAll contact sheets generated successfully.")
