
from pathlib import Path
import argparse
import csv

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "dataset"
    / "frames"
    / "subway_entrance_01"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "quality_reports"
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def calculate_sharpness(image):
    """
    Calculate image sharpness using Variance of Laplacian.

    Higher values generally indicate more visible edge detail.
    This is a screening score, not a definitive blur classifier.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    return float(laplacian.var())


def create_contact_sheet(results, output_path):
    """Create a visual overview of all analyzed frames."""

    if not results:
        return

    thumbnail_width = 320
    thumbnail_height = 180
    columns = 3
    rows = int(np.ceil(len(results) / columns))

    cell_height = thumbnail_height + 45

    sheet = np.full(
        (rows * cell_height, columns * thumbnail_width, 3),
        35,
        dtype=np.uint8
    )

    for index, result in enumerate(results):

        image = cv2.imread(str(result["path"]))

        if image is None:
            continue

        image = cv2.resize(
            image,
            (thumbnail_width, thumbnail_height)
        )

        row = index // columns
        col = index % columns

        x = col * thumbnail_width
        y = row * cell_height

        sheet[
            y:y + thumbnail_height,
            x:x + thumbnail_width
        ] = image

        filename = result["path"].name
        score = result["sharpness_score"]

        label = f"{filename} | Score: {score:.2f}"

        cv2.putText(
            sheet,
            label,
            (x + 5, y + thumbnail_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(str(output_path), sheet)


def analyze_frames(input_dir, output_dir):

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        print("No images found.")
        return

    results = []

    print(f"\nAnalyzing {len(image_paths)} frames...\n")

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        height, width = image.shape[:2]

        sharpness = calculate_sharpness(image)

        result = {
            "path": image_path,
            "filename": image_path.name,
            "width": width,
            "height": height,
            "sharpness_score": sharpness
        }

        results.append(result)

        print(
            f"{image_path.name:25}"
            f" Sharpness: {sharpness:10.2f}"
        )

    if not results:
        print("No readable images found.")
        return

    # Save detailed CSV report
    csv_path = output_dir / "frame_quality_report.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "filename",
                "width",
                "height",
                "sharpness_score"
            ]
        )

        writer.writeheader()

        for result in sorted(
            results,
            key=lambda item: item["sharpness_score"]
        ):

            writer.writerow({
                "filename": result["filename"],
                "width": result["width"],
                "height": result["height"],
                "sharpness_score": round(
                    result["sharpness_score"], 2
                )
            })

    # Generate contact sheet
    contact_sheet_path = output_dir / "contact_sheet.jpg"

    create_contact_sheet(
        results,
        contact_sheet_path
    )

    scores = [
        result["sharpness_score"]
        for result in results
    ]

    print("\n" + "=" * 55)
    print("FRAME QUALITY ASSESSMENT COMPLETED")
    print("=" * 55)

    print(f"Total frames: {len(results)}")
    print(f"Average sharpness: {np.mean(scores):.2f}")
    print(f"Median sharpness: {np.median(scores):.2f}")
    print(f"Lowest sharpness: {np.min(scores):.2f}")
    print(f"Highest sharpness: {np.max(scores):.2f}")

    print(f"\nCSV report: {csv_path}")
    print(f"Contact sheet: {contact_sheet_path}")

    print(
        "\nNOTE: Scores rank image sharpness. "
        "They do not automatically determine "
        "whether a person is annotatable."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Analyze PeopleFlow frame quality"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    analyze_frames(
        args.input,
        args.output
    )
