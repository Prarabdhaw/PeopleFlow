
from pathlib import Path
import cv2
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolo11n.pt"
TRACKER = "bytetrack.yaml"

CONFIDENCE = 0.35
IMAGE_SIZE = 640
CAMERA_INDEX = 0

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading PeopleFlow tracking model...")

model = YOLO(MODEL_PATH)

# ==========================================
# OPEN CAMERA
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Tracking started. Press Q to quit.")

# IDs observed during this session
unique_ids = set()

# ==========================================
# REAL-TIME TRACKING
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read frame.")
        break

    results = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    annotated_frame = results[0].plot()

    current_ids = set()

    if results[0].boxes is not None:
        boxes = results[0].boxes

        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()

            for track_id in ids:
                current_ids.add(track_id)
                unique_ids.add(track_id)

    # Display tracking statistics
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (390, 105),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"Currently visible: {len(current_ids)}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Unique IDs observed: {len(unique_ids)}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "PeopleFlow - Real-Time Tracking",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("\nTracking session completed.")
print("Unique IDs observed:", len(unique_ids))
