
from ultralytics import YOLO
import cv2
import math
import time

from sensor import (
    get_sensor_data,
    check_sensor_status,
    calculate_sensor_risk
)

from risk_engine import (
    calculate_final_risk,
    get_final_risk_level
)


# YOLO Model
model = YOLO("yolo11n.pt")

# Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open nahi ho raha.")
    exit()


# Initial risk values
camera_risk = 0

sensor_data = get_sensor_data()
sensor_status = check_sensor_status(sensor_data)
sensor_risk = calculate_sensor_risk(sensor_status)

last_sensor_update = time.time()


# Objects to detect
TARGET_OBJECTS = ["backpack", "suitcase", "handbag"]

# Unattended time in seconds
UNATTENDED_TIME = 5

# Store object timers
object_timers = {}


# Calculate center of bounding box
def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


# Calculate distance between two points
def distance(p1, p2):
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


# Risk level
def get_risk_level(score):

    if score <= 30:
        return "LOW", (0, 255, 0)

    elif score <= 60:
        return "MEDIUM", (0, 255, 255)

    else:
        return "HIGH", (0, 0, 255)


# Main loop
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame read nahi ho raha.")
        break

    current_time = time.time()

    # Reset camera risk for every frame
    camera_risk = 0

    # Update sensors every 1 second
    if current_time - last_sensor_update >= 1:

        sensor_data = get_sensor_data()

        sensor_status = check_sensor_status(sensor_data)

        sensor_risk = calculate_sensor_risk(sensor_status)

        last_sensor_update = current_time


    # YOLO object tracking
    results = model.track(
        frame,
        persist=True,
        conf=0.3,
        tracker="bytetrack.yaml"
    )

    result = results[0]

    people = []
    objects = []

    # Detect people and bags
    if result.boxes is not None:

        for box in result.boxes:

            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            object_center = center((x1, y1, x2, y2))

            # Person detection
            if class_name == "person":

                people.append(object_center)

            # Bag detection
            elif class_name in TARGET_OBJECTS:

                track_id = (
                    int(box.id[0])
                    if box.id is not None
                    else None
                )

                objects.append(
                    (
                        track_id,
                        class_name,
                        object_center,
                        (x1, y1, x2, y2)
                    )
                )


    # Process detected bags
    high_risk = False

    for track_id, class_name, obj_center, box in objects:

        x1, y1, x2, y2 = box

        nearest_distance = float("inf")

        # Find nearest person
        for person_center in people:

            d = distance(obj_center, person_center)

            if d < nearest_distance:
                nearest_distance = d


        # Person proximity threshold
        PERSON_NEAR_DISTANCE = 180

        # Default values
        status = "TRACKING..."
        status_color = (255, 255, 255)
        object_risk = 0


        # If tracking ID is unavailable
        if track_id is None:

            status = "TRACKING..."
            status_color = (255, 255, 255)

        # Person is nearby
        elif nearest_distance < PERSON_NEAR_DISTANCE:

            object_timers.pop(track_id, None)

            status = "NORMAL"
            status_color = (0, 255, 0)

            object_risk = 0

        else:

            # Start unattended timer
            if track_id not in object_timers:

                object_timers[track_id] = current_time

            elapsed = current_time - object_timers[track_id]

            # High risk after 5 seconds
            if elapsed >= UNATTENDED_TIME:

                object_risk = 70

                risk_level, status_color = get_risk_level(
                    object_risk
                )

                status = f"RISK: {object_risk}/100"

                high_risk = True

            else:

                # Checking phase
                object_risk = 20

                risk_level, status_color = get_risk_level(
                    object_risk
                )

                status = f"CHECKING {int(elapsed)}s"


        # Aggregate risk of all detected objects
        camera_risk = max(camera_risk, object_risk)


        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            status_color,
            2
        )

        # Display object name and ID
        id_text = str(track_id) if track_id is not None else "N/A"

        cv2.putText(
            frame,
            f"{class_name} ID:{id_text}",
            (x1, y1 - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        # Display object status
        cv2.putText(
            frame,
            status,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )


    # Risk Fusion
    final_score = calculate_final_risk(
        camera_risk,
        sensor_risk
    )

    final_level = get_final_risk_level(final_score)


    # Dashboard background
    cv2.rectangle(
        frame,
        (10, 10),
        (370, 175),
        (0, 0, 0),
        -1
    )


    # Dashboard information
    cv2.putText(
        frame,
        f"CAMERA RISK: {camera_risk}/100",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"SENSOR RISK: {sensor_risk}/100",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FINAL RISK: {final_score}/100",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"LEVEL: {final_level}",
        (25, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # High risk alert banner
    if high_risk:

        banner_y = frame.shape[0] - 60

        cv2.rectangle(
            frame,
            (0, banner_y),
            (frame.shape[1], frame.shape[0]),
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            "ALERT: POTENTIAL UNATTENDED OBJECT!",
            (20, banner_y + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


    # Display camera
    cv2.imshow(
        "RailGuard-X | Unattended Object Detection",
        frame
    )


    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release resources
cap.release()
cv2.destroyAllWindows()

