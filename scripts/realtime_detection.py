
from pathlib import Path
import cv2
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = "yolo11n.pt"

CONFIDENCE = 0.35
IMAGE_SIZE = 640

CAMERA_INDEX = 0

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading PeopleFlow detection model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")

# ==========================================
# OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(
        "Could not access webcam. Check CAMERA_INDEX."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Webcam started.")
print("Press Q to quit.")

# ==========================================
# REAL-TIME DETECTION
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    # Run person detection
    results = model.predict(
        source=frame,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    # Count detected people
    person_count = 0

    if results and results[0].boxes is not None:
        person_count = len(results[0].boxes)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Display people count
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (310, 65),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        annotated_frame,
        f"People Detected: {person_count}",
        (20, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Display frame
    cv2.imshow(
        "PeopleFlow - Real-Time Detection",
        annotated_frame
    )

    # Quit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("PeopleFlow detection stopped.")
