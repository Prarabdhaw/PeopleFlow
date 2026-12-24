
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolo11n.pt"
TRACKER = "bytetrack.yaml"

CONFIDENCE = 0.35
IMAGE_SIZE = 640
CAMERA_INDEX = 0

LINE_START = (100, 360)
LINE_END = (1180, 360)

CROSSING_TOLERANCE = 12
MIN_MOVEMENT_DISTANCE = 25

# ==========================================
# LOAD MODEL AND CAMERA
# ==========================================

print("Loading PeopleFlow...")

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ==========================================
# STATE
# ==========================================

entry_count = 0
exit_count = 0

previous_sides = {}
previous_positions = {}

counted_ids = set()

line_start = list(LINE_START)
line_end = list(LINE_END)

dragging = None

# ==========================================
# GEOMETRY FUNCTIONS
# ==========================================

def signed_distance(point, start, end):

    px, py = point
    x1, y1 = start
    x2, y2 = end

    dx = x2 - x1
    dy = y2 - y1

    length = np.hypot(dx, dy)

    if length == 0:
        return 0

    return (
        dx * (py - y1) - dy * (px - x1)
    ) / length


def get_side(distance):

    if distance > CROSSING_TOLERANCE:
        return 1

    if distance < -CROSSING_TOLERANCE:
        return -1

    return 0


# ==========================================
# MOUSE CALLBACK
# ==========================================

def mouse_callback(event, x, y, flags, param):

    global dragging, line_start, line_end

    if event == cv2.EVENT_LBUTTONDOWN:

        start_distance = np.hypot(
            x - line_start[0],
            y - line_start[1]
        )

        end_distance = np.hypot(
            x - line_end[0],
            y - line_end[1]
        )

        if start_distance < 30:
            dragging = "start"

        elif end_distance < 30:
            dragging = "end"

    elif event == cv2.EVENT_MOUSEMOVE and dragging:

        if dragging == "start":
            line_start = [x, y]

        elif dragging == "end":
            line_end = [x, y]

    elif event == cv2.EVENT_LBUTTONUP:

        dragging = None


# ==========================================
# CREATE DISPLAY WINDOW
# ==========================================

WINDOW_NAME = "PeopleFlow - Configurable Counter"

cv2.namedWindow(WINDOW_NAME)

cv2.setMouseCallback(
    WINDOW_NAME,
    mouse_callback
)

print("\nPeopleFlow started.")
print("Drag either blue endpoint of the yellow line.")
print("Press R to reset counters.")
print("Press Q to quit.\n")

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera frame.")
        break

    height, width = frame.shape[:2]

    # Keep line endpoints inside frame
    line_start[0] = max(0, min(width - 1, line_start[0]))
    line_start[1] = max(0, min(height - 1, line_start[1]))

    line_end[0] = max(0, min(width - 1, line_end[0]))
    line_end[1] = max(0, min(height - 1, line_end[1]))

    # ======================================
    # PERSON DETECTION AND TRACKING
    # ======================================

    results = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    if results[0].boxes is not None:

        boxes = results[0].boxes

        if boxes.id is not None:

            detections = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(detections, track_ids):

                x1, y1, x2, y2 = map(int, box)

                # Bottom-center tracking point
                center_x = (x1 + x2) // 2
                center_y = y2

                point = (center_x, center_y)

                # Determine which side of the line
                distance = signed_distance(
                    point,
                    line_start,
                    line_end
                )

                current_side = get_side(distance)

                # ==================================
                # LINE CROSSING LOGIC
                # ==================================

                if track_id in previous_sides:

                    previous_side = previous_sides[track_id]

                    if (
                        previous_side != 0
                        and current_side != 0
                        and previous_side != current_side
                        and track_id not in counted_ids
                    ):

                        previous_point = previous_positions[track_id]

                        movement = np.hypot(
                            center_x - previous_point[0],
                            center_y - previous_point[1]
                        )

                        if movement >= MIN_MOVEMENT_DISTANCE:

                            # Positive to negative = entry
                            if previous_side == 1 and current_side == -1:

                                entry_count += 1
                                counted_ids.add(track_id)

                                print(f"ENTRY: ID {track_id}")

                            # Negative to positive = exit
                            elif previous_side == -1 and current_side == 1:

                                exit_count += 1
                                counted_ids.add(track_id)

                                print(f"EXIT: ID {track_id}")

                # Save latest definite position
                if current_side != 0:

                    previous_sides[track_id] = current_side
                    previous_positions[track_id] = point

                # ==================================
                # DRAW PERSON AND TRACKING ID
                # ==================================

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    point,
                    5,
                    (255, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    f"ID: {track_id}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # ======================================
    # DRAW CONFIGURABLE COUNTING LINE
    # ======================================

    cv2.line(
        frame,
        tuple(line_start),
        tuple(line_end),
        (0, 255, 255),
        3
    )

    # Draggable endpoints
    cv2.circle(
        frame,
        tuple(line_start),
        9,
        (255, 0, 0),
        -1
    )

    cv2.circle(
        frame,
        tuple(line_end),
        9,
        (255, 0, 0),
        -1
    )

    # ======================================
    # DISPLAY COUNTERS
    # ======================================

    occupancy = entry_count - exit_count

    cv2.rectangle(
        frame,
        (10, 10),
        (410, 155),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        f"Entries: {entry_count}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Exits: {exit_count}",
        (25, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Occupancy: {occupancy}",
        (25, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Drag blue endpoints | R: Reset | Q: Quit",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(WINDOW_NAME, frame)

    # ======================================
    # KEYBOARD CONTROLS
    # ======================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("r"):

        entry_count = 0
        exit_count = 0

        previous_sides.clear()
        previous_positions.clear()
        counted_ids.clear()

        print("Counters reset.")

# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("\nPeopleFlow Session Summary")
print("Entries:", entry_count)
print("Exits:", exit_count)
print("Final occupancy:", entry_count - exit_count)
