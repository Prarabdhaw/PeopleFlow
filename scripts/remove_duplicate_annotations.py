
from pathlib import Path
from collections import Counter
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "peopleflow_yolo"
BACKUP_DIR = PROJECT_DIR / "dataset" / "annotation_backups" / "before_deduplication"

if BACKUP_DIR.exists():
    raise FileExistsError(
        f"Backup already exists: {BACKUP_DIR}\n"
        "Stopping to avoid overwriting your backup."
    )

BACKUP_DIR.mkdir(parents=True)

total_removed = 0
files_changed = 0

for split in ("train", "val"):
    label_dir = DATASET_DIR / "labels" / split

    for label_path in sorted(label_dir.glob("*.txt")):
        lines = label_path.read_text(encoding="utf-8").splitlines()

        # Keep the first occurrence of each exact annotation row.
        cleaned_lines = list(dict.fromkeys(lines))

        removed = len(lines) - len(cleaned_lines)

        if removed == 0:
            continue

        # Back up the original prepared label before modifying it.
        backup_path = BACKUP_DIR / split / label_path.name
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(label_path, backup_path)

        label_path.write_text(
            "\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""),
            encoding="utf-8"
        )

        total_removed += removed
        files_changed += 1

        print(f"{split}/{label_path.name}: removed {removed} duplicate rows")

print("\n========== CLEANUP SUMMARY ==========")
print(f"Files changed: {files_changed}")
print(f"Duplicate rows removed: {total_removed}")
print(f"Backup location: {BACKUP_DIR}")
print("\nOriginal annotations under dataset/annotations were not modified.")
