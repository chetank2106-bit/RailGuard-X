import streamlit as st
import cv2
import time
import threading
import math
import av

from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration
)

from database import (
    create_database,
    save_event,
    get_events,
    clear_events
)

from sensor import (
    check_sensor_status,
    calculate_sensor_risk,
    get_sensor_risk_level
)

from risk_engine import (
    calculate_final_risk,
    get_final_risk_level
)

from alert_manager import AlertManager


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RailGuard-X",
    page_icon="🚆",
    layout="wide"
)


# =========================================================
# CONSTANTS
# =========================================================

UNATTENDED_SECONDS = 5

# Person within this pixel distance from bag
# means bag is considered attended.
PERSON_DISTANCE = 180

# IMPORTANT:
# These are the primary objects for this application.
TARGET_OBJECTS = {
    "backpack",
    "handbag",
    "suitcase"
}

# Lower threshold for bags because bags can be small.
BAG_CONFIDENCE = 0.12

# Person detection threshold.
PERSON_CONFIDENCE = 0.25

# Detection interval.
AI_INTERVAL = 0.15

# Higher resolution helps small bags.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# YOLO inference size.
YOLO_IMAGE_SIZE = 640

# Position matching when tracker ID is unavailable.
OBJECT_MATCH_DISTANCE = 140

# Keep object memory during temporary detector failure.
OBJECT_TIMEOUT = 5

# Maximum number of frames allowed between
# visible detections before considering the object stale.
MAX_MISSED_TIME = 2.0


# =========================================================
# WEBRTC CONFIGURATION
# =========================================================

RTC_CONFIGURATION = RTCConfiguration(
    {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302",
                    "stun:stun1.l.google.com:19302"
                ]
            }
        ]
    }
)


# =========================================================
# DATABASE
# =========================================================

try:

    create_database()

except Exception as e:

    st.error(
        f"Database initialization error: {e}"
    )


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div style="
        text-align:center;
        padding:18px;
        border-radius:14px;
        background:
        linear-gradient(135deg,#111827,#1e3a5f);
        margin-bottom:20px;
    ">

        <h1 style="
            color:white;
            margin-bottom:5px;
        ">
            🚆 RailGuard-X
        </h1>

        <p style="
            color:#dbeafe;
            font-size:18px;
            margin:5px;
        ">
            AI-Based Railway Safety & Risk Prioritization System
        </p>

        <p style="
            color:#93c5fd;
            margin-top:8px;
        ">
            🎒 Bag Detection &nbsp; | &nbsp;
            🎥 AI Vision &nbsp; | &nbsp;
            🧪 Environmental Sensors &nbsp; | &nbsp;
            🧠 Risk Fusion
        </p>

    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# VIDEO PROCESSOR
# =========================================================

class RailGuardProcessor(VideoProcessorBase):

    def __init__(self):

        # =================================================
        # MODEL
        # =================================================

        try:

            # -------------------------------------------------
            # Use yolo11s for better small-object detection.
            #
            # If you only have yolo11n.pt, change this to:
            # YOLO("yolo11n.pt")
            # -------------------------------------------------

            self.model = YOLO(
                "yolo11s.pt"
            )

            self.initialization_error = ""

        except Exception as e:

            self.model = None

            self.initialization_error = (
                f"YOLO model error: {str(e)}"
            )

        # =================================================
        # LOCK
        # =================================================

        self.lock = threading.Lock()

        # =================================================
        # FRAME
        # =================================================

        self.latest_frame = None

        # =================================================
        # AI THREAD
        # =================================================

        self.running = True

        self.ai_thread = threading.Thread(
            target=self.ai_worker,
            daemon=True
        )

        self.ai_thread.start()

        # =================================================
        # TIMERS
        # =================================================

        self.last_ai_time = 0

        self.last_sensor_update = 0

        # =================================================
        # OBJECT MEMORY
        # =================================================

        # Stable object -> start time
        self.object_timers = {}

        # Stable object -> exact unattended start
        self.unattended_since = {}

        # Stable object -> elapsed alone time
        self.object_elapsed = {}

        # Stable object -> current center
        self.object_positions = {}

        # Stable object -> last seen time
        self.object_last_seen = {}

        # Stable object -> whether person is nearby
        self.object_person_nearby = {}

        # Stable object -> class
        self.object_classes = {}

        # Stable object -> confidence
        self.object_confidence = {}

        # =================================================
        # EVENT MEMORY
        # =================================================

        self.logged_events = set()

        # =================================================
        # ALERT
        # =================================================

        try:

            self.alert_manager = AlertManager()

        except Exception:

            self.alert_manager = None

        # =================================================
        # DEMO SENSOR
        # =================================================

        self.demo_mode = "NORMAL"

        # =================================================
        # CAMERA STATE
        # =================================================

        self.camera_risk = 0

        self.camera_status = (
            "NO BAG DETECTED"
        )

        # =================================================
        # SENSOR STATE
        # =================================================

        self.sensor_risk = 0

        self.sensor_risk_level = "LOW"

        self.sensor_data = {

            "temperature": 25,

            "gas": 0,

            "smoke": 0,

            "vibration": 0
        }

        self.sensor_status = {

            "temperature": "NORMAL",

            "gas": "NORMAL",

            "smoke": "NORMAL",

            "vibration": "NORMAL"
        }

        # =================================================
        # FINAL RISK
        # =================================================

        self.final_risk = 0

        self.final_level = "LOW"

        # =================================================
        # DETECTIONS
        # =================================================

        self.output_detections = []

        # =================================================
        # ERROR
        # =================================================

        self.error_message = (
            self.initialization_error
        )


    # =====================================================
    # GET STATE
    # =====================================================

    def get_state(self):

        with self.lock:

            return {

                "camera_risk":
                    self.camera_risk,

                "camera_status":
                    self.camera_status,

                "sensor_risk":
                    self.sensor_risk,

                "sensor_level":
                    self.sensor_risk_level,

                "final_risk":
                    self.final_risk,

                "final_level":
                    self.final_level,

                "sensor_data":
                    self.sensor_data.copy(),

                "sensor_status":
                    self.sensor_status.copy(),

                "error":
                    self.error_message
            }


    # =====================================================
    # RESET EVENT MEMORY
    # =====================================================

    def reset_event_memory(self):

        with self.lock:

            self.logged_events.clear()


    # =====================================================
    # DEMO SENSOR
    # =====================================================

    def get_demo_sensor_data(self):

        if self.demo_mode == "NORMAL":

            return {

                "temperature": 25,

                "gas": 0,

                "smoke": 0,

                "vibration": 0
            }

        if self.demo_mode == "WARNING":

            return {

                "temperature": 42,

                "gas": 20,

                "smoke": 10,

                "vibration": 25
            }

        return {

            "temperature": 70,

            "gas": 80,

            "smoke": 75,

            "vibration": 85
        }


    # =====================================================
    # SENSOR UPDATE
    # =====================================================

    def update_sensor(self):

        try:

            data = (
                self.get_demo_sensor_data()
            )

            status = (
                check_sensor_status(data)
            )

            risk = (
                calculate_sensor_risk(status)
            )

            level = (
                get_sensor_risk_level(risk)
            )

            with self.lock:

                self.sensor_data = data

                self.sensor_status = status

                self.sensor_risk = risk

                self.sensor_risk_level = level

        except Exception as e:

            with self.lock:

                self.error_message = (
                    f"Sensor error: {str(e)}"
                )


    # =====================================================
    # DISTANCE
    # =====================================================

    @staticmethod
    def distance(
        point1,
        point2
    ):

        return math.sqrt(

            (point1[0] - point2[0]) ** 2

            +

            (point1[1] - point2[1]) ** 2
        )


    # =====================================================
    # IOU
    # =====================================================

    @staticmethod
    def calculate_iou(
        box1,
        box2
    ):

        try:

            x1 = max(
                box1[0],
                box2[0]
            )

            y1 = max(
                box1[1],
                box2[1]
            )

            x2 = min(
                box1[2],
                box2[2]
            )

            y2 = min(
                box1[3],
                box2[3]
            )

            intersection_width = max(
                0,
                x2 - x1
            )

            intersection_height = max(
                0,
                y2 - y1
            )

            intersection = (
                intersection_width
                *
                intersection_height
            )

            area1 = (
                max(
                    0,
                    box1[2] - box1[0]
                )
                *
                max(
                    0,
                    box1[3] - box1[1]
                )
            )

            area2 = (
                max(
                    0,
                    box2[2] - box2[0]
                )
                *
                max(
                    0,
                    box2[3] - box2[1]
                )
            )

            union = (
                area1
                +
                area2
                -
                intersection
            )

            if union <= 0:

                return 0.0

            return intersection / union

        except Exception:

            return 0.0


    # =====================================================
    # OBJECT KEY
    # =====================================================

    def get_object_key(
        self,
        obj
    ):

        class_name = (
            obj["class"]
        )

        track_id = (
            obj["track_id"]
        )

        center = (
            obj["center"]
        )

        box = (
            obj["box"]
        )

        # =================================================
        # TRACK ID
        # =================================================

        if track_id is not None:

            return (
                class_name,
                track_id
            )

        # =================================================
        # POSITION / IOU MATCHING
        # =================================================

        best_key = None

        best_score = 0

        current_time = time.time()

        for key in list(
            self.object_positions.keys()
        ):

            if key[0] != class_name:

                continue

            last_seen = (
                self.object_last_seen.get(
                    key,
                    0
                )
            )

            # Don't match very old objects.
            if (
                current_time
                -
                last_seen
                >
                OBJECT_TIMEOUT
            ):

                continue

            old_center = (
                self.object_positions.get(
                    key
                )
            )

            if old_center is None:

                continue

            old_box = getattr(
                self,
                "_last_boxes",
                {}
            ).get(
                key
            )

            center_distance = (
                self.distance(
                    center,
                    old_center
                )
            )

            if center_distance > OBJECT_MATCH_DISTANCE:

                continue

            score = (
                1.0
                -
                (
                    center_distance
                    /
                    OBJECT_MATCH_DISTANCE
                )
            )

            if old_box is not None:

                iou = (
                    self.calculate_iou(
                        box,
                        old_box
                    )
                )

                score = (
                    score * 0.5
                    +
                    iou * 0.5
                )

            if score > best_score:

                best_score = score

                best_key = key

        if best_key is not None:

            return best_key

        # =================================================
        # NEW OBJECT
        # =================================================

        return (

            class_name,

            f"temp_{time.time_ns()}"
        )


    # =====================================================
    # PROCESS DETECTIONS
    # =====================================================

    def process_detections(
        self,
        result
    ):

        detections = []

        people = []

        bags = []

        current_time = time.time()

        # =================================================
        # INVALID RESULT
        # =================================================

        if result is None:

            return (
                detections,
                0,
                "NO BAG DETECTED"
            )

        if result.boxes is None:

            return (
                detections,
                0,
                "NO BAG DETECTED"
            )

        # =================================================
        # TEMP BOX MEMORY
        # =================================================

        if not hasattr(
            self,
            "_last_boxes"
        ):

            self._last_boxes = {}

        # =================================================
        # READ DETECTIONS
        # =================================================

        for box in result.boxes:

            try:

                if box.cls is None:

                    continue

                class_id = int(
                    box.cls[0]
                )

                class_name = (
                    self.model.names[
                        class_id
                    ]
                )

                confidence = float(
                    box.conf[0]
                )

                # =================================================
                # CLASS-SPECIFIC CONFIDENCE
                # =================================================

                if class_name in TARGET_OBJECTS:

                    if confidence < BAG_CONFIDENCE:

                        continue

                elif class_name == "person":

                    if confidence < PERSON_CONFIDENCE:

                        continue

                else:

                    # Ignore irrelevant COCO objects.
                    continue

                # =================================================
                # BOX
                # =================================================

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                center_x = int(
                    (x1 + x2) / 2
                )

                center_y = int(
                    (y1 + y2) / 2
                )

                # =================================================
                # TRACK ID
                # =================================================

                track_id = None

                if box.id is not None:

                    try:

                        track_id = int(
                            box.id[0]
                        )

                    except Exception:

                        track_id = None

                detection = {

                    "class":
                        class_name,

                    "confidence":
                        confidence,

                    "box":
                        (
                            x1,
                            y1,
                            x2,
                            y2
                        ),

                    "center":
                        (
                            center_x,
                            center_y
                        ),

                    "track_id":
                        track_id
                }

                detections.append(
                    detection
                )

                # =================================================
                # PERSON
                # =================================================

                if class_name == "person":

                    people.append(
                        (
                            center_x,
                            center_y
                        )
                    )

                # =================================================
                # BAG
                # =================================================

                elif class_name in TARGET_OBJECTS:

                    bags.append(
                        detection
                    )

            except Exception:

                continue

        # =================================================
        # NO BAGS
        # =================================================

        if not bags:

            # We intentionally keep old object memory.
            # This prevents one missed detection from
            # resetting the unattended timer.

            return (
                detections,
                0,
                "SEARCHING FOR BAG..."
            )

        # =================================================
        # CAMERA RISK
        # =================================================

        camera_risk = 0

        camera_status = (
            "BAG DETECTED"
        )

        # =================================================
        # PROCESS EACH BAG
        # =================================================

        bag_statuses = []

        for bag in bags:

            class_name = (
                bag["class"]
            )

            center = (
                bag["center"]
            )

            box = (
                bag["box"]
            )

            # =================================================
            # STABLE KEY
            # =================================================

            object_key = (
                self.get_object_key(
                    bag
                )
            )

            # =================================================
            # SAVE MEMORY
            # =================================================

            self.object_positions[
                object_key
            ] = center

            self.object_last_seen[
                object_key
            ] = current_time

            self.object_classes[
                object_key
            ] = class_name

            self.object_confidence[
                object_key
            ] = bag["confidence"]

            self._last_boxes[
                object_key
            ] = box

            # =================================================
            # FIND NEAREST PERSON
            # =================================================

            nearest_distance = float(
                "inf"
            )

            for person in people:

                d = self.distance(
                    center,
                    person
                )

                if d < nearest_distance:

                    nearest_distance = d

            # =================================================
            # PERSON NEARBY
            # =================================================

            if (
                nearest_distance
                <=
                PERSON_DISTANCE
            ):

                self.object_person_nearby[
                    object_key
                ] = True

                # Reset timer.
                self.unattended_since.pop(
                    object_key,
                    None
                )

                self.object_timers.pop(
                    object_key,
                    None
                )

                self.object_elapsed[
                    object_key
                ] = 0

                status_text = (
                    f"{class_name.upper()} "
                    f"- ATTENDED"
                )

                bag_statuses.append(
                    status_text
                )

                continue

            # =================================================
            # PERSON NOT NEARBY
            # =================================================

            self.object_person_nearby[
                object_key
            ] = False

            # =================================================
            # START ALONE TIMER
            # =================================================

            if object_key not in (
                self.unattended_since
            ):

                self.unattended_since[
                    object_key
                ] = current_time

                self.object_timers[
                    object_key
                ] = current_time

            # =================================================
            # CALCULATE ALONE TIME
            # =================================================

            unattended_time = (

                current_time

                -

                self.unattended_since[
                    object_key
                ]
            )

            self.object_elapsed[
                object_key
            ] = unattended_time

            elapsed_seconds = int(
                unattended_time
            )

            # =================================================
            # BEFORE 5 SECONDS
            # =================================================

            if (
                unattended_time
                <
                UNATTENDED_SECONDS
            ):

                camera_risk = max(
                    camera_risk,
                    20
                )

                status_text = (

                    f"ALONE "

                    f"{class_name.upper()} "

                    f"{elapsed_seconds}/"

                    f"{UNATTENDED_SECONDS}s"
                )

                bag_statuses.append(
                    status_text
                )

            # =================================================
            # AFTER 5 SECONDS
            # =================================================

            else:

                camera_risk = max(
                    camera_risk,
                    70
                )

                status_text = (

                    f"UNATTENDED "

                    f"{class_name.upper()} "

                    f"{elapsed_seconds}s"
                )

                bag_statuses.append(
                    status_text
                )

                # =================================================
                # SAVE EVENT ONLY ONCE
                # =================================================

                if object_key not in (
                    self.logged_events
                ):

                    try:

                        with self.lock:

                            sensor_risk = (
                                self.sensor_risk
                            )

                        final_score = (
                            calculate_final_risk(
                                camera_risk,
                                sensor_risk
                            )
                        )

                        final_level = (
                            get_final_risk_level(
                                final_score
                            )
                        )

                        save_event(

                            event_type=
                                "UNATTENDED OBJECT",

                            object_type=
                                class_name,

                            camera_risk=
                                camera_risk,

                            sensor_risk=
                                sensor_risk,

                            final_risk=
                                final_score,

                            risk_level=
                                final_level
                        )

                        self.logged_events.add(
                            object_key
                        )

                    except Exception as e:

                        with self.lock:

                            self.error_message = (
                                f"Database error: "
                                f"{str(e)}"
                            )

        # =================================================
        # CAMERA STATUS
        # =================================================

        if bag_statuses:

            # Prioritize unattended status.
            unattended_status = next(
                (
                    x
                    for x in bag_statuses
                    if "UNATTENDED" in x
                ),
                None
            )

            if unattended_status:

                camera_status = (
                    unattended_status
                )

            else:

                # Prioritize ALONE.
                alone_status = next(
                    (
                        x
                        for x in bag_statuses
                        if "ALONE" in x
                    ),
                    None
                )

                if alone_status:

                    camera_status = (
                        alone_status
                    )

                else:

                    camera_status = (
                        bag_statuses[0]
                    )

        # =================================================
        # CLEAN OLD OBJECTS
        # =================================================

        cleanup_before = (
            current_time
            -
            OBJECT_TIMEOUT
        )

        old_keys = []

        for key, last_seen in list(
            self.object_last_seen.items()
        ):

            if last_seen < cleanup_before:

                old_keys.append(
                    key
                )

        for key in old_keys:

            self.object_last_seen.pop(
                key,
                None
            )

            self.object_positions.pop(
                key,
                None
            )

            self.object_timers.pop(
                key,
                None
            )

            self.unattended_since.pop(
                key,
                None
            )

            self.object_elapsed.pop(
                key,
                None
            )

            self.object_person_nearby.pop(
                key,
                None
            )

            self.object_classes.pop(
                key,
                None
            )

            self.object_confidence.pop(
                key,
                None
            )

            self._last_boxes.pop(
                key,
                None
            )

        return (

            detections,

            camera_risk,

            camera_status
        )


    # =====================================================
    # AI WORKER
    # =====================================================

    def ai_worker(self):

        while self.running:

            try:

                current_time = time.time()

                # =================================================
                # SENSOR
                # =================================================

                if (

                    current_time
                    -
                    self.last_sensor_update

                    >=

                    1
                ):

                    self.update_sensor()

                    self.last_sensor_update = (
                        current_time
                    )

                # =================================================
                # FRAME
                # =================================================

                with self.lock:

                    if self.latest_frame is None:

                        frame = None

                    else:

                        frame = (
                            self.latest_frame.copy()
                        )

                if frame is None:

                    time.sleep(
                        0.02
                    )

                    continue

                # =================================================
                # AI INTERVAL
                # =================================================

                if (

                    current_time
                    -
                    self.last_ai_time

                    <

                    AI_INTERVAL
                ):

                    time.sleep(
                        0.005
                    )

                    continue

                self.last_ai_time = (
                    current_time
                )

                # =================================================
                # MODEL CHECK
                # =================================================

                if self.model is None:

                    with self.lock:

                        self.error_message = (
                            "YOLO model not available. "
                            "Place yolo11s.pt in project folder."
                        )

                    time.sleep(
                        0.5
                    )

                    continue

                # =================================================
                # YOLO TRACK
                # =================================================

                results = self.model.track(

                    source=frame,

                    persist=True,

                    conf=BAG_CONFIDENCE,

                    iou=0.45,

                    imgsz=YOLO_IMAGE_SIZE,

                    tracker="bytetrack.yaml",

                    verbose=False
                )

                if not results:

                    continue

                # =================================================
                # PROCESS
                # =================================================

                (
                    detections,
                    camera_risk,
                    camera_status
                ) = self.process_detections(
                    results[0]
                )

                # =================================================
                # FINAL RISK
                # =================================================

                with self.lock:

                    sensor_risk = (
                        self.sensor_risk
                    )

                final_score = (
                    calculate_final_risk(
                        camera_risk,
                        sensor_risk
                    )
                )

                final_level = (
                    get_final_risk_level(
                        final_score
                    )
                )

                # =================================================
                # SAVE STATE
                # =================================================

                with self.lock:

                    self.output_detections = (
                        detections
                    )

                    self.camera_risk = (
                        camera_risk
                    )

                    self.camera_status = (
                        camera_status
                    )

                    self.final_risk = (
                        final_score
                    )

                    self.final_level = (
                        final_level
                    )

                # =================================================
                # ALERT
                # =================================================

                if final_level == "HIGH":

                    try:

                        if self.alert_manager:

                            self.alert_manager.trigger_alert(
                                final_level
                            )

                    except Exception as e:

                        with self.lock:

                            self.error_message = (
                                f"Alert error: "
                                f"{str(e)}"
                            )

            except Exception as e:

                with self.lock:

                    self.error_message = (
                        f"AI error: {str(e)}"
                    )

                time.sleep(
                    0.10
                )


    # =====================================================
    # DRAW FRAME
    # =====================================================

    def draw_frame(

        self,

        frame,

        detections,

        camera_status,

        camera_risk,

        final_risk,

        final_level

    ):

        # =================================================
        # DRAW DETECTIONS
        # =================================================

        for detection in detections:

            try:

                x1, y1, x2, y2 = (
                    detection["box"]
                )

                class_name = (
                    detection["class"]
                )

                confidence = (
                    detection["confidence"]
                )

                track_id = (
                    detection["track_id"]
                )

                # =================================================
                # COLOR
                # =================================================

                if class_name in TARGET_OBJECTS:

                    # Orange for bags.
                    color = (
                        0,
                        165,
                        255
                    )

                elif class_name == "person":

                    color = (
                        255,
                        255,
                        0
                    )

                else:

                    continue

                # =================================================
                # BOX
                # =================================================

                cv2.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    color,

                    3 if class_name in TARGET_OBJECTS else 2
                )

                # =================================================
                # LABEL
                # =================================================

                label = (

                    f"{class_name.upper()} "

                    f"{confidence:.2f}"
                )

                # =================================================
                # BAG TIMER
                # =================================================

                if class_name in TARGET_OBJECTS:

                    try:

                        object_key = (
                            self.get_object_key(
                                detection
                            )
                        )

                        elapsed = (
                            self.object_elapsed.get(
                                object_key,
                                0
                            )
                        )

                        person_nearby = (
                            self.object_person_nearby.get(
                                object_key,
                                False
                            )
                        )

                        # -----------------------------------------
                        # ATTENDED
                        # -----------------------------------------

                        if person_nearby:

                            label += (
                                " | ATTENDED"
                            )

                        # -----------------------------------------
                        # ALONE
                        # -----------------------------------------

                        else:

                            seconds = int(
                                elapsed
                            )

                            if (
                                seconds
                                >=
                                UNATTENDED_SECONDS
                            ):

                                label += (

                                    f" | ALONE "

                                    f"{seconds}s"
                                )

                            else:

                                label += (

                                    f" | ALONE "

                                    f"{seconds}/"

                                    f"{UNATTENDED_SECONDS}s"
                                )

                    except Exception:

                        pass

                # =================================================
                # TRACK ID
                # =================================================

                if track_id is not None:

                    label += (
                        f" | ID:{track_id}"
                    )

                # =================================================
                # LABEL SIZE
                # =================================================

                text_size = cv2.getTextSize(

                    label,

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.52,

                    2
                )[0]

                text_width = (
                    text_size[0]
                )

                text_height = (
                    text_size[1]
                )

                label_y = max(
                    y1 - 8,
                    text_height + 12
                )

                # =================================================
                # LABEL BACKGROUND
                # =================================================

                cv2.rectangle(

                    frame,

                    (
                        x1,
                        label_y - text_height - 10
                    ),

                    (
                        x1 + text_width + 10,
                        label_y + 5
                    ),

                    (
                        15,
                        15,
                        15
                    ),

                    -1
                )

                # =================================================
                # LABEL TEXT
                # =================================================

                cv2.putText(

                    frame,

                    label,

                    (
                        x1 + 5,
                        label_y
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.52,

                    color,

                    2
                )

                # =================================================
                # BAG TIMER BAR
                # =================================================

                if class_name in TARGET_OBJECTS:

                    try:

                        object_key = (
                            self.get_object_key(
                                detection
                            )
                        )

                        elapsed = (
                            self.object_elapsed.get(
                                object_key,
                                0
                            )
                        )

                        progress = min(
                            elapsed
                            /
                            UNATTENDED_SECONDS,
                            1.0
                        )

                        bar_width = (
                            x2 - x1
                        )

                        filled_width = int(
                            bar_width
                            *
                            progress
                        )

                        # Background
                        cv2.rectangle(

                            frame,

                            (
                                x1,
                                y2 + 5
                            ),

                            (
                                x2,
                                y2 + 14
                            ),

                            (
                                60,
                                60,
                                60
                            ),

                            -1
                        )

                        # Progress
                        if filled_width > 0:

                            if elapsed >= UNATTENDED_SECONDS:

                                bar_color = (
                                    0,
                                    0,
                                    255
                                )

                            else:

                                bar_color = (
                                    0,
                                    165,
                                    255
                                )

                            cv2.rectangle(

                                frame,

                                (
                                    x1,
                                    y2 + 5
                                ),

                                (
                                    x1 + filled_width,
                                    y2 + 14
                                ),

                                bar_color,

                                -1
                            )

                    except Exception:

                        pass

            except Exception:

                continue

        # =================================================
        # TOP STATUS PANEL
        # =================================================

        cv2.rectangle(

            frame,

            (10, 10),

            (530, 135),

            (15, 15, 15),

            -1
        )

        # =================================================
        # TITLE
        # =================================================

        cv2.putText(

            frame,

            "RailGuard-X | BAG MONITOR",

            (20, 38),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.62,

            (255, 255, 255),

            2
        )

        # =================================================
        # CAMERA STATUS
        # =================================================

        cv2.putText(

            frame,

            camera_status[:55],

            (20, 66),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.48,

            (0, 200, 255),

            2
        )

        # =================================================
        # CAMERA RISK
        # =================================================

        cv2.putText(

            frame,

            f"Camera Risk: {camera_risk}/100",

            (20, 94),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.48,

            (255, 255, 255),

            1
        )

        # =================================================
        # FINAL RISK
        # =================================================

        cv2.putText(

            frame,

            f"Final Risk: {final_risk}/100",

            (20, 116),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.48,

            (255, 255, 255),

            1
        )

        # =================================================
        # HIGH RISK
        # =================================================

        if final_level == "HIGH":

            cv2.rectangle(

                frame,

                (10, 145),

                (510, 190),

                (0, 0, 180),

                -1
            )

            cv2.putText(

                frame,

                "🚨 HIGH RISK ALERT",

                (25, 175),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                (255, 255, 255),

                2
            )

        # =================================================
        # UNATTENDED ALERT
        # =================================================

        if "UNATTENDED" in camera_status:

            cv2.rectangle(

                frame,

                (10, 200),

                (630, 255),

                (0, 0, 220),

                -1
            )

            cv2.putText(

                frame,

                "UNATTENDED BAG DETECTED",

                (25, 233),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.62,

                (255, 255, 255),

                2
            )

            cv2.putText(

                frame,

                camera_status[:42],

                (25, 249),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.42,

                (255, 220, 220),

                1
            )

        # =================================================
        # ALONE STATUS
        # =================================================

        elif "ALONE" in camera_status:

            cv2.rectangle(

                frame,

                (10, 200),

                (570, 250),

                (0, 100, 200),

                -1
            )

            cv2.putText(

                frame,

                camera_status[:48],

                (25, 232),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.58,

                (255, 255, 255),

                2
            )

        return frame


    # =====================================================
    # VIDEO RECEIVE
    # =====================================================

    def recv(
        self,
        frame
    ):

        try:

            img = frame.to_ndarray(
                format="bgr24"
            )

            # =================================================
            # SAVE FRAME
            # =================================================

            with self.lock:

                self.latest_frame = (
                    img.copy()
                )

                detections = list(
                    self.output_detections
                )

                camera_status = (
                    self.camera_status
                )

                camera_risk = (
                    self.camera_risk
                )

                final_risk = (
                    self.final_risk
                )

                final_level = (
                    self.final_level
                )

            # =================================================
            # DRAW
            # =================================================

            output = self.draw_frame(

                img,

                detections,

                camera_status,

                camera_risk,

                final_risk,

                final_level
            )

            # =================================================
            # RETURN
            # =================================================

            return av.VideoFrame.from_ndarray(

                output,

                format="bgr24"
            )

        except Exception as e:

            try:

                with self.lock:

                    self.error_message = (
                        f"Video error: "
                        f"{str(e)}"
                    )

            except Exception:

                pass

            return frame


# =========================================================
# LIVE CAMERA
# =========================================================

st.markdown(
    "## 📹 Live AI Camera"
)

st.caption(
    "🎒 Primary focus: backpack, handbag and suitcase "
    "detection + unattended-bag timing."
)


webrtc_ctx = webrtc_streamer(

    key="railguard-x-camera-bag-v6",

    video_processor_factory=
        RailGuardProcessor,

    rtc_configuration=
        RTC_CONFIGURATION,

    media_stream_constraints={

        "video": {

            "width": {
                "ideal": FRAME_WIDTH
            },

            "height": {
                "ideal": FRAME_HEIGHT
            },

            "frameRate": {
                "ideal": 20,
                "max": 25
            }
        },

        "audio": False
    },

    async_processing=True
)


# =========================================================
# DEMO SENSOR CONTROL
# =========================================================

st.divider()

st.markdown(
    "## 🎛️ Demonstration Control"
)

st.caption(
    "Sensor values can be changed to simulate "
    "different security scenarios."
)

processor = (
    webrtc_ctx.video_processor
)

mode1, mode2, mode3 = st.columns(3)


if mode1.button(
    "🟢 NORMAL",
    use_container_width=True
):

    if processor is not None:

        with processor.lock:

            processor.demo_mode = (
                "NORMAL"
            )


if mode2.button(
    "🟡 WARNING",
    use_container_width=True
):

    if processor is not None:

        with processor.lock:

            processor.demo_mode = (
                "WARNING"
            )


if mode3.button(
    "🔴 HIGH RISK",
    use_container_width=True
):

    if processor is not None:

        with processor.lock:

            processor.demo_mode = (
                "HIGH"
            )


# =========================================================
# DASHBOARD
# =========================================================

st.divider()

st.markdown(
    "## 🧠 Live Risk Monitoring"
)

st.caption(
    "Real-time camera, bag status, environmental "
    "sensor and combined risk assessment."
)


@st.fragment(run_every=1)
def dashboard():

    processor = (
        webrtc_ctx.video_processor
    )

    if processor is None:

        st.info(
            "📷 Camera start karne ke liye "
            "upar START button press karein."
        )

        return

    state = (
        processor.get_state()
    )

    # =====================================================
    # RISK
    # =====================================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🎥 Camera Risk",
        f"{state['camera_risk']}/100"
    )

    col2.metric(
        "🧪 Sensor Risk",
        f"{state['sensor_risk']}/100"
    )

    col3.metric(
        "🧠 Final Risk",
        f"{state['final_risk']}/100"
    )

    # =====================================================
    # CAMERA STATUS
    # =====================================================

    st.write(
        f"**🎒 Bag Status:** "
        f"{state['camera_status']}"
    )

    # =====================================================
    # FINAL LEVEL
    # =====================================================

    if state["final_level"] == "HIGH":

        st.error(
            f"🚨 HIGH RISK — "
            f"{state['final_risk']}/100"
        )

    elif state["final_level"] == "MEDIUM":

        st.warning(
            f"⚠️ MEDIUM RISK — "
            f"{state['final_risk']}/100"
        )

    else:

        st.success(
            f"🟢 LOW RISK — "
            f"{state['final_risk']}/100"
        )

    # =====================================================
    # SENSOR
    # =====================================================

    st.divider()

    st.markdown(
        "### 📡 Environmental Sensor Monitoring"
    )

    data = (
        state["sensor_data"]
    )

    s1, s2, s3, s4 = st.columns(4)

    s1.metric(
        "🌡️ Temperature",
        f"{data.get('temperature', 0)} °C"
    )

    s2.metric(
        "🧪 Gas",
        data.get("gas", 0)
    )

    s3.metric(
        "💨 Smoke",
        data.get("smoke", 0)
    )

    s4.metric(
        "📳 Vibration",
        data.get("vibration", 0)
    )

    st.write(
        f"**Sensor Risk Level:** "
        f"{state['sensor_level']}"
    )

    # =====================================================
    # SENSOR STATUS
    # =====================================================

    status = (
        state["sensor_status"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.write(
        "🌡️ Temperature: "
        f"**{status.get('temperature', 'NORMAL')}**"
    )

    c2.write(
        "🧪 Gas: "
        f"**{status.get('gas', 'NORMAL')}**"
    )

    c3.write(
        "💨 Smoke: "
        f"**{status.get('smoke', 'NORMAL')}**"
    )

    c4.write(
        "📳 Vibration: "
        f"**{status.get('vibration', 'NORMAL')}**"
    )

    # =====================================================
    # SYSTEM
    # =====================================================

    st.divider()

    st.markdown(
        "### 🟢 System Status"
    )

    a, b, c = st.columns(3)

    a.success(
        "🎥 Camera Processor: RUNNING"
    )

    b.success(
        "🎒 Bag Detection: ACTIVE"
    )

    c.success(
        "🧪 Sensors: ACTIVE"
    )

    # =====================================================
    # ERROR
    # =====================================================

    if state["error"]:

        st.warning(
            f"⚠️ System message: "
            f"{state['error']}"
        )


dashboard()


# =========================================================
# EVENT HISTORY
# =========================================================

st.divider()

st.markdown(
    "## 📋 Security Event History"
)

events = []

try:

    events = get_events()

except Exception as e:

    st.error(
        f"Could not load event history: {e}"
    )


# =========================================================
# COUNTERS
# =========================================================

total_events = len(
    events
)

high_events = sum(

    1

    for event in events

    if len(event) > 7
    and event[7] == "HIGH"
)

medium_events = sum(

    1

    for event in events

    if len(event) > 7
    and event[7] == "MEDIUM"
)

low_events = sum(

    1

    for event in events

    if len(event) > 7
    and event[7] == "LOW"
)


stat1, stat2, stat3, stat4 = (
    st.columns(4)
)

stat1.metric(
    "📊 Total Events",
    total_events
)

stat2.metric(
    "🔴 High Risk",
    high_events
)

stat3.metric(
    "🟡 Medium Risk",
    medium_events
)

stat4.metric(
    "🟢 Low Risk",
    low_events
)


# =========================================================
# EVENT TABLE
# =========================================================

if events:

    event_table = []

    for event in events:

        try:

            event_table.append(

                {

                    "ID":
                        event[0],

                    "Time":
                        event[1],

                    "Event":
                        event[2],

                    "Object":
                        event[3],

                    "Camera Risk":
                        event[4],

                    "Sensor Risk":
                        event[5],

                    "Final Risk":
                        event[6],

                    "Level":
                        event[7]
                }
            )

        except Exception:

            continue

    if event_table:

        st.dataframe(

            event_table,

            use_container_width=True,

            hide_index=True
        )

else:

    st.info(
        "No security events recorded yet."
    )


# =========================================================
# CLEAR HISTORY
# =========================================================

if st.button(

    "🗑️ Clear Event History",

    use_container_width=True
):

    try:

        clear_events()

        processor = (
            webrtc_ctx.video_processor
        )

        if processor is not None:

            processor.reset_event_memory()

        st.success(
            "Event history cleared successfully."
        )

        st.rerun()

    except Exception as e:

        st.error(
            f"Could not clear history: {e}"
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "RailGuard-X | Prototype for early screening "
    "and risk prioritization — not a final forensic "
    "confirmation system."
)

#end