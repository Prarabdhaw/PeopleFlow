
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "peopleflow_yolo"

TOLERANCE = 1e-5

boundary_issues = []
duplicate_rows = []

for split in ("train", "val"):
    label_dir = DATASET_DIR / "labels" / split

    for label_path in sorted(label_dir.glob("*.txt")):
        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        seen = Counter(lines)

        for line, count in seen.items():
            if count > 1:
                duplicate_rows.append(
                    (split, label_path.name, line, count)
                )

        for line_number, line in enumerate(lines, start=1):
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                continue

            left = x - w / 2
            right = x + w / 2
            top = y - h / 2
            bottom = y + h / 2

            if (
                left < -TOLERANCE
                or right > 1 + TOLERANCE
                or top < -TOLERANCE
                or bottom > 1 + TOLERANCE
            ):
                boundary_issues.append(
                    (split, label_path.name, line_number, line)
                )

print("\n========== ANNOTATION QUALITY CHECK ==========")

print(f"\nBoundary issues beyond tolerance: {len(boundary_issues)}")
for issue in boundary_issues:
    print(issue)

print(f"\nExact duplicate annotation rows: {len(duplicate_rows)}")
for split, filename, line, count in duplicate_rows:
    print(f"\n{split}/{filename}")
    print(f"Repeated {count} times: {line}")

if not boundary_issues and not duplicate_rows:
    print("\nNo boundary or duplicate-row issues found.")
