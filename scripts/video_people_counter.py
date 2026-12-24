import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

VIDEO_PATH = "dataset/test_videos/office_test_video.mp4"

MODEL_PATH = "yolo11n.pt"

OUTPUT_DIR = Path("outputs/video_test")
OUTPUT_PATH = OUTPUT_DIR / "office_test_counted.mp4"

CONFIDENCE = 0.25
IMAGE_SIZE = 640
TRACKER = "bytetrack.yaml"

LINE_TOLERANCE = 12

# Direction:
# Positive side -> Negative side = ENTRY
# Negative side -> Positive side = EXIT


# ============================================================
# 2. INITIALIZATION
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 24

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not initialize video writer.")


# ============================================================
# 3. COUNTING LINE
# ============================================================

line_start = [width // 2 - 150, height // 2]
line_end = [width // 2 + 150, height // 2]

dragging_endpoint = None


def mouse_callback(event, x, y, flags, param):
    global dragging_endpoint

    if event == cv2.EVENT_LBUTTONDOWN:

        d1 = np.linalg.norm(
            np.array([x, y]) - np.array(line_start)
        )

        d2 = np.linalg.norm(
            np.array([x, y]) - np.array(line_end)
        )

        if d1 < 25:
            dragging_endpoint = "start"

        elif d2 < 25:
            dragging_endpoint = "end"

    elif event == cv2.EVENT_MOUSEMOVE:

        if dragging_endpoint == "start":
            line_start[0] = max(0, min(x, width - 1))
            line_start[1] = max(0, min(y, height - 1))

        elif dragging_endpoint == "end":
            line_end[0] = max(0, min(x, width - 1))
            line_end[1] = max(0, min(y, height - 1))

    elif event == cv2.EVENT_LBUTTONUP:
        dragging_endpoint = None


WINDOW_NAME = "PeopleFlow - Live Preview"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, width, height)
cv2.setMouseCallback(WINDOW_NAME, mouse_callback)


# ============================================================
# 4. GEOMETRY FUNCTIONS
# ============================================================

def signed_distance(point, start, end):

    p = np.array(point, dtype=float)
    a = np.array(start, dtype=float)
    b = np.array(end, dtype=float)

    direction = b - a
    length = np.linalg.norm(direction)

    if length == 0:
        return 0

    relative = p - a

    cross = (
        direction[0] * relative[1]
        - direction[1] * relative[0]
    )

    return cross / length


def get_side(distance):

    if distance > LINE_TOLERANCE:
        return 1

    if distance < -LINE_TOLERANCE:
        return -1

    return 0


def get_crossing_point(
    previous_position,
    current_position,
    previous_distance,
    current_distance
):

    denominator = previous_distance - current_distance

    if abs(denominator) < 1e-6:
        return None

    t = previous_distance / denominator

    if not 0 <= t <= 1:
        return None

    p1 = np.array(previous_position, dtype=float)
    p2 = np.array(current_position, dtype=float)

    return p1 + t * (p2 - p1)


def crossing_is_on_line(crossing_point, start, end):

    a = np.array(start, dtype=float)
    b = np.array(end, dtype=float)
    p = np.array(crossing_point, dtype=float)

    direction = b - a
    length_squared = np.dot(direction, direction)

    if length_squared == 0:
        return False

    projection = np.dot(p - a, direction) / length_squared

    return -0.05 <= projection <= 1.05


# ============================================================
# 5. COUNTING VARIABLES
# ============================================================

entry_count = 0
exit_count = 0
occupancy = 0

previous_positions = {}
previous_sides = {}
last_counted_direction = {}


def reset_counting():

    global entry_count, exit_count, occupancy

    entry_count = 0
    exit_count = 0
    occupancy = 0

    previous_positions.clear()
    previous_sides.clear()
    last_counted_direction.clear()


# ============================================================
# 6. MAIN PROCESSING LOOP
# ============================================================

paused = False
frame_number = 0
display_frame = None

print("\n====================================")
print("PEOPLEFLOW VIDEO COUNTER")
print("====================================")
print("Drag yellow endpoints to position the line.")
print("POSITIVE -> NEGATIVE = ENTRY")
print("NEGATIVE -> POSITIVE = EXIT")
print("SPACE = Pause / Resume")
print("R     = Reset counting")
print("Q/ESC = Exit")
print("====================================\n")


try:

    while True:

        if not paused:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # ------------------------------------------------
            # YOLO DETECTION + BYTETRACK
            # ------------------------------------------------

            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER,
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                classes=[0],
                verbose=False
            )

            result = results[0]

            output_frame = frame.copy()

            # ------------------------------------------------
            # PROCESS DETECTIONS
            # ------------------------------------------------

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                boxes = result.boxes.xyxy.cpu().numpy()

                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                confidences = result.boxes.conf.cpu().numpy()

                for box, track_id, confidence in zip(
                    boxes, track_ids, confidences
                ):

                    x1, y1, x2, y2 = map(int, box)

                    # Bottom-center point
                    current_position = (
                        (x1 + x2) // 2,
                        y2
                    )

                    distance = signed_distance(
                        current_position,
                        line_start,
                        line_end
                    )

                    current_side = get_side(distance)

                    # ----------------------------------------
                    # ENTRY / EXIT COUNTING
                    # ----------------------------------------

                    if current_side != 0:

                        if track_id in previous_positions:

                            previous_position = (
                                previous_positions[track_id]
                            )

                            previous_side = (
                                previous_sides[track_id]
                            )

                            if current_side != previous_side:

                                previous_distance = signed_distance(
                                    previous_position,
                                    line_start,
                                    line_end
                                )

                                crossing_point = get_crossing_point(
                                    previous_position,
                                    current_position,
                                    previous_distance,
                                    distance
                                )

                                if crossing_point is not None:

                                    valid_crossing = crossing_is_on_line(
                                        crossing_point,
                                        line_start,
                                        line_end
                                    )

                                    if valid_crossing:

                                        # --------------------------------
                                        # ENTRY: POSITIVE -> NEGATIVE
                                        # --------------------------------

                                        if (
                                            previous_side == 1
                                            and current_side == -1
                                        ):

                                            if (
                                                last_counted_direction.get(
                                                    track_id
                                                ) != "ENTRY"
                                            ):

                                                entry_count += 1
                                                occupancy += 1

                                                last_counted_direction[
                                                    track_id
                                                ] = "ENTRY"

                                                print(
                                                    f"[ENTRY] ID {track_id} | "
                                                    f"Entries: {entry_count} | "
                                                    f"Occupancy: {occupancy}"
                                                )

                                        # --------------------------------
                                        # EXIT: NEGATIVE -> POSITIVE
                                        # --------------------------------

                                        elif (
                                            previous_side == -1
                                            and current_side == 1
                                        ):

                                            if (
                                                last_counted_direction.get(
                                                    track_id
                                                ) != "EXIT"
                                            ):

                                                exit_count += 1

                                                occupancy = max(
                                                    0,
                                                    occupancy - 1
                                                )

                                                last_counted_direction[
                                                    track_id
                                                ] = "EXIT"

                                                print(
                                                    f"[EXIT] ID {track_id} | "
                                                    f"Exits: {exit_count} | "
                                                    f"Occupancy: {occupancy}"
                                                )

                        # Update confirmed position
                        previous_positions[track_id] = current_position
                        previous_sides[track_id] = current_side

                    # ----------------------------------------
                    # DRAW BOUNDING BOXES
                    # ----------------------------------------

                    cv2.rectangle(
                        output_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        output_frame,
                        f"ID {track_id} | {confidence:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2
                    )

            # ------------------------------------------------
            # DRAW COUNTER PANEL
            # ------------------------------------------------

            cv2.rectangle(
                output_frame,
                (10, 10),
                (290, 145),
                (25, 25, 25),
                -1
            )

            cv2.putText(
                output_frame,
                f"Entries: {entry_count}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                output_frame,
                f"Exits: {exit_count}",
                (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.putText(
                output_frame,
                f"Occupancy: {occupancy}",
                (25, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            writer.write(output_frame)

            display_frame = output_frame.copy()

        # ----------------------------------------------------
        # LIVE PREVIEW
        # ----------------------------------------------------

        if display_frame is None:
            continue

        preview = display_frame.copy()

        cv2.line(
            preview,
            tuple(line_start),
            tuple(line_end),
            (0, 255, 255),
            3
        )

        cv2.circle(
            preview,
            tuple(line_start),
            8,
            (255, 0, 0),
            -1
        )

        cv2.circle(
            preview,
            tuple(line_end),
            8,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            preview,
            "Drag endpoints to position counting line",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        if paused:

            cv2.putText(
                preview,
                "PAUSED",
                (width - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        cv2.imshow(WINDOW_NAME, preview)

        # ----------------------------------------------------
        # KEYBOARD CONTROLS
        # ----------------------------------------------------

        key = cv2.waitKey(30 if paused else 1) & 0xFF

        if key == ord(" "):

            paused = not paused

        elif key == ord("r"):

            reset_counting()

            model.predictor = None

            print("\nCounting history reset.\n")

        elif key == ord("q") or key == 27:

            break


finally:

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("\n====================================")
    print("PEOPLEFLOW TEST COMPLETED")
    print("====================================")
    print(f"Total frames: {frame_number}/{total_frames}")
    print(f"Total entries: {entry_count}")
    print(f"Total exits: {exit_count}")
    print(f"Final occupancy: {occupancy}")
    print(f"Output: {OUTPUT_PATH}")
    print("====================================")
