"""
main.py - Flask REST API for AI Attendance Tracking System

Endpoints:
  POST /register_employee   - Register a new employee
  POST /start_camera        - Start one or all cameras
  POST /stop_camera         - Stop a specific camera
  GET  /attendance_today    - Today's attendance records
  GET  /attendance/<date>   - Attendance for a specific date (YYYY-MM-DD)
  GET  /employees           - List all employees
  GET  /cameras             - List running cameras + status
  GET  /health              - Health check
"""

import os
import logging
import uuid
from datetime import datetime

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

# ── Local imports ────────────────────────────────────────────────────────────
import config
import database as db
import face_recognition_service as frs
from camera_service import camera_manager

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def _ok(data: dict = None, message: str = "Success", code: int = 200):
    payload = {"success": True, "message": message}
    if data:
        payload.update(data)
    return jsonify(payload), code


def _err(message: str, code: int = 400):
    return jsonify({"success": False, "message": message}), code


# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return _ok({"timestamp": datetime.now().isoformat()}, "System healthy")


# ── Employee management ───────────────────────────────────────────────────────

@app.route("/register_employee", methods=["POST"])
def register_employee():
    """
    Register a new employee.

    Form-data fields:
      emp_id      (required) - unique employee ID
      name        (required) - full name
      department  (optional) - department name
      image       (required) - face image file
    """
    # Validate fields
    emp_id = request.form.get("emp_id", "").strip()
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "General").strip()

    if not emp_id:
        return _err("emp_id is required")
    if not name:
        return _err("name is required")
    if "image" not in request.files:
        return _err("image file is required")

    image_file = request.files["image"]
    if image_file.filename == "":
        return _err("No image file selected")
    if not _allowed_file(image_file.filename):
        return _err(f"Unsupported file type. Allowed: {ALLOWED_IMAGE_EXTENSIONS}")

    # Save image to known_faces/
    ext = image_file.filename.rsplit(".", 1)[1].lower()
    filename = secure_filename(f"{emp_id}_{uuid.uuid4().hex[:8]}.{ext}")
    image_path = os.path.join(config.KNOWN_FACES_DIR, filename)
    image_file.save(image_path)

    # Register in face recognition service (extracts embedding + writes to DB)
    result = frs.register_employee_with_image(emp_id, name, image_path, department)
    if not result["success"]:
        os.remove(image_path)   # clean up saved image on failure
        return _err(result["message"])

    return _ok(
        {"emp_id": emp_id, "name": name, "department": department},
        result["message"],
        201,
    )


@app.route("/employees", methods=["GET"])
def list_employees():
    employees = db.get_all_employees()
    # Strip raw embedding from response (large + not useful to clients)
    for emp in employees:
        emp.pop("embedding", None)
    return _ok({"employees": employees, "count": len(employees)})


# ── Camera management ─────────────────────────────────────────────────────────

@app.route("/start_camera", methods=["POST"])
def start_camera():
    """
    Start one or all configured cameras.

    JSON body (optional - if omitted, starts all default cameras):
      camera_id   - unique identifier for this camera
      name        - human-readable name
      url         - RTSP stream URL (or 0/1/2 for local webcam)

    Example:
      {"camera_id": "cam_01", "name": "Main Door", "url": "rtsp://admin:pass@192.168.1.64/stream1"}
    """
    data = request.get_json(silent=True) or {}

    cameras_to_start = []

    if data.get("url"):
        # Single camera from request body
        cameras_to_start.append({
            "id": data.get("camera_id", f"cam_{uuid.uuid4().hex[:6]}"),
            "name": data.get("name", "Camera"),
            "url": data["url"],
        })
    else:
        # Start all default cameras from config
        cameras_to_start = config.DEFAULT_CAMERAS

    results = []
    for cam in cameras_to_start:
        res = camera_manager.start_camera(cam["id"], cam["name"], cam["url"])
        results.append({**res, "camera_id": cam["id"]})

    all_ok = all(r["success"] for r in results)
    return _ok({"results": results}, "Cameras started" if all_ok else "Some cameras failed to start")


@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    """
    Stop a camera.

    JSON body:
      camera_id (required) - ID of camera to stop
      OR
      all: true            - stop all cameras
    """
    data = request.get_json(silent=True) or {}

    if data.get("all"):
        camera_manager.stop_all()
        return _ok(message="All cameras stopped")

    camera_id = data.get("camera_id", "").strip()
    if not camera_id:
        return _err("camera_id is required (or pass {\"all\": true})")

    result = camera_manager.stop_camera(camera_id)
    if not result["success"]:
        return _err(result["message"], 404)
    return _ok(message=result["message"])


@app.route("/cameras", methods=["GET"])
def list_cameras():
    cameras = camera_manager.list_cameras()
    return _ok({"cameras": cameras, "count": len(cameras)})


# ── Attendance ────────────────────────────────────────────────────────────────

@app.route("/attendance_today", methods=["GET"])
def attendance_today():
    records = db.get_attendance_today()
    stats = db.get_attendance_stats_today()
    return _ok({"attendance": records, "stats": stats})


@app.route("/attendance/<target_date>", methods=["GET"])
def attendance_by_date(target_date: str):
    try:
        datetime.strptime(target_date, "%Y-%m-%d")
    except ValueError:
        return _err("Invalid date format. Use YYYY-MM-DD")
    records = db.get_attendance_by_date(target_date)
    return _ok({
        "date": target_date,
        "attendance": records,
        "count": len(records),
    })


# ── Startup / teardown ────────────────────────────────────────────────────────

def initialise():
    """Run at startup."""
    logger.info("=" * 60)
    logger.info("  AI Attendance Tracking System starting …")
    logger.info("=" * 60)
    db.init_db()
    frs.reload_cache()
    logger.info("Startup complete. API ready on %s:%d",
                config.FLASK_HOST, config.FLASK_PORT)


@app.teardown_appcontext
def _teardown(_exc):
    pass  # connection-per-request pattern; nothing to close here


if __name__ == "__main__":
    initialise()
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True,
        use_reloader=False,   # prevents double-init in debug mode
    )
