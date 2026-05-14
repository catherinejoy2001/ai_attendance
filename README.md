# AI Attendance Tracking System
### CCTV-Powered Face Recognition Attendance via RTSP

---

## Project Structure

```
ai_attendance_system/
├── main.py                     # Flask REST API & entry point
├── camera_service.py           # Multi-threaded RTSP camera manager
├── face_recognition_service.py # DeepFace recognition engine
├── database.py                 # SQLite / MySQL data layer
├── config.py                   # Central configuration
├── requirements.txt
├── known_faces/                # Employee reference images (auto-created)
├── unknown_faces/              # Unrecognised face crops (auto-created)
├── attendance.db               # SQLite database (auto-created)
└── attendance_system.log       # Log file (auto-created)
```

---

## Database Schema

```sql
-- Employees table
CREATE TABLE employees (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id      TEXT    UNIQUE NOT NULL,
    name        TEXT    NOT NULL,
    department  TEXT    DEFAULT 'General',
    image_path  TEXT    NOT NULL,
    embedding   TEXT,           -- JSON float array (face vector)
    created_at  TEXT    DEFAULT (datetime('now'))
);

-- Attendance records (one row per person per day)
CREATE TABLE attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id      TEXT    NOT NULL,
    name        TEXT    NOT NULL,
    camera_id   TEXT    NOT NULL DEFAULT 'unknown',
    date        TEXT    NOT NULL,   -- YYYY-MM-DD
    time_in     TEXT    NOT NULL,   -- HH:MM:SS
    marked_at   TEXT    DEFAULT (datetime('now')),
    UNIQUE(emp_id, date)
);

-- Unknown faces log
CREATE TABLE unknown_faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path  TEXT    NOT NULL,
    camera_id   TEXT    DEFAULT 'unknown',
    detected_at TEXT    DEFAULT (datetime('now'))
);
```

---

## Installation Guide

### 1. Prerequisites
- Python 3.10 or 3.11 (recommended)
- pip 23+
- Git (optional)

### 2. Clone / download the project
```bash
git clone https://github.com/your-repo/ai_attendance_system.git
cd ai_attendance_system
```

### 3. Create a virtual environment
```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** DeepFace will automatically download the VGG-Face model (~500 MB)
> on first use. Ensure you have internet access the first time you run the system.

### 5. (Optional) MySQL setup
If you prefer MySQL over the default SQLite:
```bash
pip install mysql-connector-python
```
Then edit `config.py`:
```python
DATABASE_TYPE = "mysql"
MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "your_user",
    "password": "your_password",
    "database": "attendance_db",
}
```
Create the DB in MySQL first:
```sql
CREATE DATABASE attendance_db;
```

### 6. Configure your cameras
Edit `config.py` → `DEFAULT_CAMERAS`:
```python
DEFAULT_CAMERAS = [
    {
        "id": "cam_01",
        "name": "Main Entrance",
        "url": "rtsp://admin:password@192.168.1.64:554/stream1",
    },
    {
        "id": "cam_02",
        "name": "Side Door",
        "url": "rtsp://admin:password@192.168.1.65:554/stream1",
    },
]
```

### 7. Run the system
```bash
python main.py
```

The API will be available at: **http://localhost:5000**

---

## Sample RTSP URL Formats

| Brand       | URL Pattern |
|-------------|-------------|
| Hikvision   | `rtsp://admin:password@192.168.1.64:554/Streaming/Channels/101` |
| Dahua       | `rtsp://admin:password@192.168.1.64:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink     | `rtsp://admin:password@192.168.1.64:554//h264Preview_01_main` |
| Axis        | `rtsp://root:password@192.168.1.64/axis-media/media.amp` |
| Generic     | `rtsp://192.168.1.64:8554/live.sdp` |
| Local Webcam| `0`  (or `1`, `2` for additional USB cams) |

---

## REST API Reference

### Register Employee
```bash
curl -X POST http://localhost:5000/register_employee \
  -F "emp_id=EMP001" \
  -F "name=John Smith" \
  -F "department=Engineering" \
  -F "image=@/path/to/john_smith.jpg"
```

### Start Camera(s)
```bash
# Start all default cameras (from config.py)
curl -X POST http://localhost:5000/start_camera

# Start a specific camera
curl -X POST http://localhost:5000/start_camera \
  -H "Content-Type: application/json" \
  -d '{"camera_id":"cam_01","name":"Main Door","url":"rtsp://admin:pass@192.168.1.64/stream1"}'
```

### Stop Camera
```bash
# Stop a specific camera
curl -X POST http://localhost:5000/stop_camera \
  -H "Content-Type: application/json" \
  -d '{"camera_id":"cam_01"}'

# Stop all cameras
curl -X POST http://localhost:5000/stop_camera \
  -H "Content-Type: application/json" \
  -d '{"all": true}'
```

### View Today's Attendance
```bash
curl http://localhost:5000/attendance_today
```

### View Attendance by Date
```bash
curl http://localhost:5000/attendance/2024-06-15
```

### List All Employees
```bash
curl http://localhost:5000/employees
```

### Health Check
```bash
curl http://localhost:5000/health
```

---

## Live Log Output

When cameras are running you will see real-time logs:
```
2024-06-15 09:15:03  INFO      ✅  Detected: John Smith          | Marked Present  | Camera: cam_01 | Time: 09:15 AM | Dist: 0.241
2024-06-15 09:17:44  INFO      ✅  Detected: Priya Sharma        | Marked Present  | Camera: cam_01 | Time: 09:17 AM | Dist: 0.198
2024-06-15 09:22:11  INFO      ✅  Detected: John Smith          | Already Marked  | Camera: cam_01 | Time: 09:22 AM | Dist: 0.255
2024-06-15 09:25:59  WARNING   ❓  Unknown face detected on camera cam_01 | dist=0.821 | saved: unknown_faces/unknown_cam_01_20240615_092559.jpg
```

---

## Configuration Reference (`config.py`)

| Key | Default | Description |
|-----|---------|-------------|
| `DATABASE_TYPE` | `"sqlite"` | `"sqlite"` or `"mysql"` |
| `FRAME_SKIP` | `5` | Process every Nth frame |
| `FACE_DISTANCE_THRESHOLD` | `0.6` | Match threshold (lower = stricter) |
| `FACE_RECOGNITION_MODEL` | `"VGG-Face"` | DeepFace model name |
| `RECONNECT_DELAY_SECONDS` | `5` | Wait before camera reconnect |
| `FLASK_PORT` | `5000` | API server port |

---

## Troubleshooting

**Camera won't connect:**
- Test the RTSP URL in VLC first: `Media → Open Network Stream`
- Check firewall / network access
- Try adding `?tcp` to the URL for TCP transport

**No face detected during registration:**
- Use a well-lit, front-facing photo
- Ensure the face occupies at least 20% of the image

**High CPU usage:**
- Increase `FRAME_SKIP` in `config.py` (e.g. `10` or `15`)
- Use a lighter DeepFace backend: change `FACE_RECOGNITION_BACKEND` to `"ssd"` or `"mtcnn"`

**First run is slow:**
- DeepFace downloads model weights (~500 MB) on first use — this is normal
