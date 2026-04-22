import cv2
import numpy as np
import threading
import queue
import csv
import datetime
import os
from ultralytics import YOLO
import supervision as sv
from deepface import DeepFace

# =========================
# CSV SETUP
# =========================
CSV_FILE = "footfall_log.csv"

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "event", "gender", "age", "timestamp"])

def log_event(track_id, event, attr):
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            track_id,
            event,
            attr.get("gender", "Unknown"),
            attr.get("age", "Unknown"),
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])

# =========================
# MODELS & TRACKER
# =========================
yolo = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()

# Annotators
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

# =========================
# MEMORY & ASYNC PIPELINE
# =========================
tracked_people = {}  # track_id -> dict of properties
face_queue = queue.Queue(maxsize=10)

def analyze_face_worker():
    while True:
        item = face_queue.get()
        if item is None:
            break
        
        track_id, crop = item
        try:
            # CCTV Optimization: Use 'opencv' backend which is much faster than retinaface
            # We enforce_detection=False because we already have a person bounding box, 
            # though an explicit face detector is still run by DeepFace.
            result = DeepFace.analyze(
                crop,
                actions=['age', 'gender'],
                detector_backend='opencv', 
                enforce_detection=False,
                silent=True
            )
            
            data = result[0]
            # Map gender to string if it's a dict
            gender = data.get("dominant_gender", "Unknown")
            if isinstance(gender, dict):
                gender = max(gender, key=gender.get)
                
            age = str(data.get("age", "Unknown"))
            
            if track_id in tracked_people:
                tracked_people[track_id]["attr"] = {"gender": gender, "age": age}
                
        except Exception as e:
            # Silent fail for bad crops
            pass
            
        face_queue.task_done()

threading.Thread(target=analyze_face_worker, daemon=True).start()

# =========================
# CAMERA SETUP
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Get frame resolution
ret, frame = cap.read()
if not ret:
    print("Failed to grab initial frame.")
    exit()

h, w, _ = frame.shape

# =========================
# SUPERVISION COUNTING LINE
# =========================
# Draw a vertical line across the middle of the screen
START = sv.Point(w // 2, 0)
END = sv.Point(w // 2, h)
line_zone = sv.LineZone(start=START, end=END)
line_zone_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=1, text_scale=0.5)

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror for natural view
    frame = cv2.flip(frame, 1)

    # 1. Detection
    results = yolo(frame, classes=[0], conf=0.3, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # 2. Tracking
    detections = tracker.update_with_detections(detections)

    # 3. Counting
    cross_in, cross_out = line_zone.trigger(detections)

    labels = []
    
    # 4. Face Capture Logic
    for i in range(len(detections)):
        bbox = detections.xyxy[i]
        track_id = detections.tracker_id[i]
        
        x1, y1, x2, y2 = map(int, bbox)
        box_w = x2 - x1
        box_h = y2 - y1
        
        # Initialize memory for new tracks
        if track_id not in tracked_people:
            tracked_people[track_id] = {
                "frames": 0,
                "analyzed": False,
                "attr": {"gender": "Unknown", "age": "Unknown"},
                "counted_in": False,
                "counted_out": False
            }
            
        tracked_people[track_id]["frames"] += 1
        person_data = tracked_people[track_id]
        
        # --- CCTV FACE QUALITY GATES ---
        # 1. Stability Filter: Must be tracked for at least 5 frames
        # 2. Size Filter: Person width > 60px (roughly implies close enough)
        # 3. Near-Zone: Person's bottom edge (feet) is in the lower half of the screen
        
        if person_data["frames"] > 5 and not person_data["analyzed"]:
            if box_w > 60 and y2 > (h * 0.4):
                # Crop the upper body/head region for DeepFace
                # Head is typically in the top 30% of the bounding box
                head_y2 = int(y1 + (box_h * 0.35))
                crop = frame[max(0, y1):min(h, head_y2), max(0, x1):min(w, x2)]
                
                if crop.size > 0 and not face_queue.full():
                    face_queue.put((track_id, crop))
                    person_data["analyzed"] = True
        
        # Construct label for display
        attr = person_data["attr"]
        labels.append(f"#{track_id} {attr['gender']} {attr['age']}")
        
        # Logging In/Out (Handling Supervision's boolean arrays)
        if cross_in[i] and not person_data["counted_in"]:
            log_event(track_id, "IN", attr)
            person_data["counted_in"] = True
            
        if cross_out[i] and not person_data["counted_out"]:
            log_event(track_id, "OUT", attr)
            person_data["counted_out"] = True

    # 5. Annotation
    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    annotated_frame = line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)

    # 6. UI
    cv2.imshow("MALL PRODUCTION CCTV (BYTE_TRACK + SUPERVISION)", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()