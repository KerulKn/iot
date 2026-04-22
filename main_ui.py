import sys
import cv2
import numpy as np
import threading
import queue
import csv
import datetime
import os
import pandas as pd
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QFont

from ultralytics import YOLO
import supervision as sv
from deepface import DeepFace

CSV_FILE = "footfall_log.csv"

# Make sure CSV exists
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

# Background Face Queue
tracked_people = {}
face_queue = queue.Queue(maxsize=10)

def analyze_face_worker():
    while True:
        item = face_queue.get()
        if item is None:
            break
        track_id, crop = item
        try:
            # Use 'skip' as backend because we already provide a head-focused crop.
            # This avoids the "missing XML" error in the EXE.
            result = DeepFace.analyze(
                crop, 
                actions=['age', 'gender'], 
                detector_backend='skip', 
                enforce_detection=False, 
                silent=True
            )
            data = result[0]
            gender = data.get("dominant_gender", "Unknown")
            if isinstance(gender, dict):
                gender = max(gender, key=gender.get)
            age = str(data.get("age", "Unknown"))
            if track_id in tracked_people:
                tracked_people[track_id]["attr"] = {"gender": gender, "age": age}
                print(f"DEBUG: Analysis complete for {track_id}: {gender}, {age}")
                
        except Exception as e:
            print(f"DEBUG: Analysis failed for {track_id}: {str(e)}")
            pass
        face_queue.task_done()

threading.Thread(target=analyze_face_worker, daemon=True).start()

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    stats_signal = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self._run_flag = True

    def run(self):
        yolo = YOLO("yolov8n.pt")
        tracker = sv.ByteTrack()
        box_annotator = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        ret, frame = cap.read()
        if not ret:
            self.change_pixmap_signal.emit(np.zeros((480, 640, 3), dtype=np.uint8))
            return

        h, w, _ = frame.shape
        START = sv.Point(w // 2, 0)
        END = sv.Point(w // 2, h)
        line_zone = sv.LineZone(start=START, end=END)
        line_zone_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=1, text_scale=0.5)

        total_in = 0
        total_out = 0

        while self._run_flag:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            results = yolo(frame, classes=[0], conf=0.3, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = tracker.update_with_detections(detections)

            cross_in, cross_out = line_zone.trigger(detections)

            labels = []
            for i in range(len(detections)):
                bbox = detections.xyxy[i]
                track_id = detections.tracker_id[i]
                x1, y1, x2, y2 = map(int, bbox)
                box_w = x2 - x1
                box_h = y2 - y1

                if track_id not in tracked_people:
                    tracked_people[track_id] = {
                        "frames": 0, "analyzed": False,
                        "attr": {"gender": "Unknown", "age": "Unknown"},
                        "counted_in": False, "counted_out": False
                    }
                
                tracked_people[track_id]["frames"] += 1
                person_data = tracked_people[track_id]

                if person_data["frames"] > 5 and not person_data["analyzed"]:
                    # Relaxed filters for better capture
                    if box_w > 40: 
                        # Capture top 50% of the bounding box (head/chest area)
                        head_y2 = int(y1 + (box_h * 0.5))
                        crop = frame[max(0, y1):min(h, head_y2), max(0, x1):min(w, x2)]
                        
                        if crop.size > 0 and not face_queue.full():
                            face_queue.put((track_id, crop))
                            person_data["analyzed"] = True
                            print(f"DEBUG: Sent track {track_id} to analysis queue")

                attr = person_data["attr"]
                labels.append(f"#{track_id} {attr['gender']} {attr['age']}")

                if cross_in[i] and not person_data["counted_in"]:
                    log_event(track_id, "IN", attr)
                    person_data["counted_in"] = True
                    total_in += 1
                if cross_out[i] and not person_data["counted_out"]:
                    log_event(track_id, "OUT", attr)
                    person_data["counted_out"] = True
                    total_out += 1

            annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            annotated_frame = line_zone_annotator.annotate(annotated_frame, line_counter=line_zone)

            self.change_pixmap_signal.emit(annotated_frame)
            self.stats_signal.emit(total_in, total_out)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Imago Mall Analytics Dashboard")
        self.setGeometry(100, 100, 1024, 768)
        
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        # TAB 1: Live Dashboard
        self.tab_live = QWidget()
        self.init_live_tab()
        self.tabs.addTab(self.tab_live, "🔴 Live Camera")
        
        # TAB 2: Records
        self.tab_records = QWidget()
        self.init_records_tab()
        self.tabs.addTab(self.tab_records, "📊 Database Records")

        self.thread = None

    def init_live_tab(self):
        layout = QVBoxLayout()
        
        # Top Stats
        stats_layout = QHBoxLayout()
        self.lbl_in = QLabel("IN: 0")
        self.lbl_in.setFont(QFont("Arial", 28, QFont.Weight.Bold))
        self.lbl_in.setStyleSheet("color: #4CAF50; padding: 10px; background: #222; border-radius: 5px;")
        
        self.lbl_out = QLabel("OUT: 0")
        self.lbl_out.setFont(QFont("Arial", 28, QFont.Weight.Bold))
        self.lbl_out.setStyleSheet("color: #F44336; padding: 10px; background: #222; border-radius: 5px;")
        
        stats_layout.addWidget(self.lbl_in, alignment=Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(self.lbl_out, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addLayout(stats_layout)

        # Video Feed
        self.video_label = QLabel("Click 'Start Camera' to begin")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 20px; border-radius: 10px;")
        self.video_label.setMinimumSize(800, 500)
        layout.addWidget(self.video_label, stretch=1)

        # Controls
        controls_layout = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start Camera")
        self.btn_start.setMinimumHeight(60)
        self.btn_start.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 18px; border-radius: 5px;")
        self.btn_start.clicked.connect(self.start_video)
        
        self.btn_stop = QPushButton("⏹ Stop Camera")
        self.btn_stop.setMinimumHeight(60)
        self.btn_stop.setStyleSheet("background-color: #F44336; color: white; font-weight: bold; font-size: 18px; border-radius: 5px;")
        self.btn_stop.clicked.connect(self.stop_video)
        self.btn_stop.setEnabled(False)
        
        controls_layout.addWidget(self.btn_start)
        controls_layout.addWidget(self.btn_stop)
        layout.addLayout(controls_layout)

        self.tab_live.setLayout(layout)

    def init_records_tab(self):
        layout = QVBoxLayout()
        
        btn_refresh = QPushButton("🔄 Refresh Data")
        btn_refresh.setMinimumHeight(40)
        btn_refresh.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; font-size: 14px;")
        btn_refresh.clicked.connect(self.load_data)
        layout.addWidget(btn_refresh)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Track ID", "Event", "Gender", "Age", "Timestamp"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet("alternate-background-color: #333; background-color: #222; color: white;")
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)
        
        self.tab_records.setLayout(layout)
        self.load_data()

    def load_data(self):
        if not os.path.exists(CSV_FILE):
            return
        try:
            df = pd.read_csv(CSV_FILE)
            df = df.tail(100) # Show last 100
            df = df.iloc[::-1] # Reverse order (newest first)
            
            self.table.setRowCount(len(df))
            for i, row in enumerate(df.values):
                for j, val in enumerate(row):
                    self.table.setItem(i, j, QTableWidgetItem(str(val)))
        except Exception as e:
            pass

    def update_image(self, cv_img):
        qt_img = self.convert_cv_qt(cv_img)
        self.video_label.setPixmap(qt_img)

    def update_stats(self, in_count, out_count):
        self.lbl_in.setText(f"IN: {in_count}")
        self.lbl_out.setText(f"OUT: {out_count}")

    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.video_label.width(), self.video_label.height(), Qt.AspectRatioMode.KeepAspectRatio)
        return QPixmap.fromImage(p)

    def start_video(self):
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.stats_signal.connect(self.update_stats)
        self.thread.start()
        
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def stop_video(self):
        if self.thread is not None:
            self.thread.stop()
            self.thread = None
        self.video_label.clear()
        self.video_label.setText("Camera Stopped")
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def closeEvent(self, event):
        self.stop_video()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Apply a modern dark theme
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(palette.ColorRole.Window, Qt.GlobalColor.darkGray)
    palette.setColor(palette.ColorRole.WindowText, Qt.GlobalColor.white)
    palette.setColor(palette.ColorRole.Base, Qt.GlobalColor.black)
    palette.setColor(palette.ColorRole.AlternateBase, Qt.GlobalColor.darkGray)
    palette.setColor(palette.ColorRole.ToolTipBase, Qt.GlobalColor.white)
    palette.setColor(palette.ColorRole.ToolTipText, Qt.GlobalColor.white)
    palette.setColor(palette.ColorRole.Text, Qt.GlobalColor.white)
    palette.setColor(palette.ColorRole.Button, Qt.GlobalColor.darkGray)
    palette.setColor(palette.ColorRole.ButtonText, Qt.GlobalColor.white)
    palette.setColor(palette.ColorRole.BrightText, Qt.GlobalColor.red)
    palette.setColor(palette.ColorRole.Link, Qt.GlobalColor.blue)
    palette.setColor(palette.ColorRole.Highlight, Qt.GlobalColor.blue)
    palette.setColor(palette.ColorRole.HighlightedText, Qt.GlobalColor.black)
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
