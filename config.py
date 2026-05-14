"""
config.py - Central configuration for AI Attendance Tracking System
"""

import os

# ─────────────────────────────────────────────
#  Database
# ─────────────────────────────────────────────
DATABASE_TYPE = "sqlite"          # "sqlite" | "mysql"
SQLITE_DB_PATH = "attendance.db"

MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", "password"),
    "database": os.getenv("MYSQL_DB", "attendance_db"),
}

# ─────────────────────────────────────────────
#  Face Recognition
# ─────────────────────────────────────────────
FACE_RECOGNITION_MODEL = "VGG-Face"   # DeepFace model
FACE_RECOGNITION_BACKEND = "opencv"   # detector backend
FACE_DISTANCE_THRESHOLD = 0.6         # lower = stricter match
FRAME_SKIP = 5                        # process every Nth frame

# ─────────────────────────────────────────────
#  Folders
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
UNKNOWN_FACES_DIR = os.path.join(BASE_DIR, "unknown_faces")

for _dir in (KNOWN_FACES_DIR, UNKNOWN_FACES_DIR):
    os.makedirs(_dir, exist_ok=True)

# ─────────────────────────────────────────────
#  Camera / RTSP
# ─────────────────────────────────────────────
# Example RTSP URLs:
#   rtsp://admin:password@192.168.1.64:554/stream1          (Hikvision)
#   rtsp://admin:password@192.168.1.64:554/cam/realmonitor  (Dahua)
#   rtsp://192.168.1.64:8554/live.sdp                       (Generic)
#   0                                                        (Local webcam)

DEFAULT_CAMERAS = [
    {
        "id": "cam_01",
        "name": "Main Entrance",
        "url": os.getenv("RTSP_URL_1", "0"),   # replace with real RTSP URL
    },
    # Add more cameras here:
    # {"id": "cam_02", "name": "Side Door", "url": "rtsp://..."},
]

RECONNECT_DELAY_SECONDS = 5       # wait before reconnecting on failure
CAMERA_READ_TIMEOUT_SECONDS = 30  # declare camera dead after N secs

# ─────────────────────────────────────────────
#  Flask API
# ─────────────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE = "attendance_system.log"
