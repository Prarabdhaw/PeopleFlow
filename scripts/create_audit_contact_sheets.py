
from pathlib import Path
import cv2
import csv
import math

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORT = PROJECT_DIR / "outputs/annotation_audit/annotation_audit_report.csv"
PREVIEW_DIR = PROJECT_DIR / "outputs/annotation_audit/previews"

OUTPUT = PROJECT_DIR / "outputs/annotation_audit/mall_contact_sheet.jpg"

# Read audit report
with open(REPORT, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Select mall frames with the largest disagreements
mall_rows = [
    row for row in rows
    if row["image"].startswith("mall_walkway_01")
]

mall_rows.sort(
    key=lambda row: (
        int(row["unmatched_ground_truth"]) +
        int(row["unmatched_predictions"])
    ),
    reverse=True
)

selected = mall_rows[:4]

cards = []

for row in selected:
    preview_path = Path(row["preview"])

    image = cv2.imread(str(preview_path))

    if image is None:
        print("Could not read:", preview_path)
        continue

    # Resize while preserving aspect ratio
    max_width = 900
    scale = max_width / image.shape[1]

    image = cv2.resize(
        image,
        (
            max_width,
            int(image.shape[0] * scale)
        )
    )

    header = (
        f'{row["image"]} | '
        f'GT: {row["ground_truth_count"]} | '
        f'Pred: {row["prediction_count"]} | '
        f'Unmatched GT: {row["unmatched_ground_truth"]}'
    )

    header_image = 50
    canvas = 255 * (
        image.copy() * 0 + 1
    )

    canvas = canvas.astype("uint8")

    cv2.putText(
        canvas,
        header,
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    card = cv2.vconcat([canvas, image])
    cards.append(card)

if not cards:
    raise RuntimeError("No preview images were found.")

# Arrange in two columns
rows_of_cards = []

for i in range(0, len(cards), 2):
    current = cards[i:i + 2]

    if len(current) == 1:
        current.append(
            255 * (current[0] * 0 + 1)
        )
        current[1] = current[1].astype("uint8")

    rows_of_cards.append(cv2.hconcat(current))

contact_sheet = cv2.vconcat(rows_of_cards)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT), contact_sheet)

print("Contact sheet saved:", OUTPUT)