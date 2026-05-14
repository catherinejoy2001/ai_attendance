"""
face_recognition_service.py - Face detection & recognition engine
Uses DeepFace with a local embedding cache for fast lookups.
"""

import os
import uuid
import logging
import numpy as np
from datetime import datetime
from typing import Optional, Tuple, List, Dict

import cv2

from config import (
    KNOWN_FACES_DIR,
    UNKNOWN_FACES_DIR,
    FACE_RECOGNITION_MODEL,
    FACE_RECOGNITION_BACKEND,
    FACE_DISTANCE_THRESHOLD,
)
import database as db

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
#  Lazy DeepFace import (heavy; only loaded when recognition starts)
# ──────────────────────────────────────────────────────────────────────────────

_deepface = None

def _get_deepface():
    global _deepface
    if _deepface is None:
        try:
            from deepface import DeepFace
            _deepface = DeepFace
            logger.info("DeepFace loaded (model=%s, backend=%s)",
                        FACE_RECOGNITION_MODEL, FACE_RECOGNITION_BACKEND)
        except ImportError:
            raise RuntimeError(
                "DeepFace not installed. Run: pip install deepface"
            )
    return _deepface


# ──────────────────────────────────────────────────────────────────────────────
#  Embedding cache  (in-memory for speed)
# ──────────────────────────────────────────────────────────────────────────────

class EmbeddingCache:
    """Thread-safe in-memory cache of employee embeddings."""

    def __init__(self):
        self._cache: Dict[str, Dict] = {}   # emp_id -> {name, embedding (np.ndarray)}

    def load_from_db(self) -> None:
        """Load / reload all employee embeddings from DB."""
        employees = db.get_all_employees()
        loaded = 0
        for emp in employees:
            if emp.get("embedding"):
                self._cache[emp["emp_id"]] = {
                    "name": emp["name"],
                    "embedding": np.array(emp["embedding"], dtype=np.float32),
                }
                loaded += 1
        logger.info("Embedding cache loaded: %d / %d employees have embeddings",
                    loaded, len(employees))

    def add(self, emp_id: str, name: str, embedding: np.ndarray) -> None:
        self._cache[emp_id] = {"name": name, "embedding": embedding}

    def all(self) -> Dict[str, Dict]:
        return self._cache

    def size(self) -> int:
        return len(self._cache)


_cache = EmbeddingCache()


def reload_cache() -> None:
    _cache.load_from_db()


# ──────────────────────────────────────────────────────────────────────────────
#  Embedding extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_embedding(image_path: str) -> Optional[np.ndarray]:
    """
    Extract face embedding from an image file.
    Returns numpy array or None if no face detected.
    """
    DeepFace = _get_deepface()
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name=FACE_RECOGNITION_MODEL,
            detector_backend=FACE_RECOGNITION_BACKEND,
            enforce_detection=True,
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.warning("extract_embedding failed for %s: %s", image_path, e)
    return None


def extract_embedding_from_frame(frame: np.ndarray) -> Optional[np.ndarray]:
    """Extract face embedding directly from an OpenCV frame (BGR)."""
    DeepFace = _get_deepface()
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = DeepFace.represent(
            img_path=rgb,
            model_name=FACE_RECOGNITION_MODEL,
            detector_backend=FACE_RECOGNITION_BACKEND,
            enforce_detection=True,
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.debug("extract_embedding_from_frame: %s", e)
    return None


# ──────────────────────────────────────────────────────────────────────────────
#  Cosine distance
# ──────────────────────────────────────────────────────────────────────────────

def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Lower = more similar (0 = identical)."""
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(1.0 - np.dot(a, b))


# ──────────────────────────────────────────────────────────────────────────────
#  Recognition
# ──────────────────────────────────────────────────────────────────────────────

def recognize_face(embedding: np.ndarray) -> Tuple[Optional[str], Optional[str], float]:
    """
    Find the best match for a face embedding in the cache.

    Returns: (emp_id, name, distance)
      - If no match found (distance > threshold): (None, None, best_distance)
    """
    if _cache.size() == 0:
        return None, None, 1.0

    best_id, best_name, best_dist = None, None, float("inf")
    for emp_id, data in _cache.all().items():
        dist = _cosine_distance(embedding, data["embedding"])
        if dist < best_dist:
            best_dist = dist
            best_id = emp_id
            best_name = data["name"]

    if best_dist <= FACE_DISTANCE_THRESHOLD:
        return best_id, best_name, best_dist
    return None, None, best_dist


# ──────────────────────────────────────────────────────────────────────────────
#  Detect faces in frame (bounding boxes only)
# ──────────────────────────────────────────────────────────────────────────────

def detect_faces(frame: np.ndarray) -> List[Dict]:
    """
    Detect faces and return bounding boxes.
    Returns list of dicts: {x, y, w, h, face_crop (ndarray)}
    """
    DeepFace = _get_deepface()
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = DeepFace.extract_faces(
            img_path=rgb,
            detector_backend=FACE_RECOGNITION_BACKEND,
            enforce_detection=False,
            align=True,
        )
        faces = []
        for r in results:
            if r.get("confidence", 0) < 0.5:
                continue
            fa = r.get("facial_area", {})
            x, y, w, h = fa.get("x", 0), fa.get("y", 0), fa.get("w", 0), fa.get("h", 0)
            if w == 0 or h == 0:
                continue
            crop = frame[y:y + h, x:x + w]
            faces.append({"x": x, "y": y, "w": w, "h": h, "face_crop": crop})
        return faces
    except Exception as e:
        logger.debug("detect_faces: %s", e)
        return []


# ──────────────────────────────────────────────────────────────────────────────
#  Process a single camera frame end-to-end
# ──────────────────────────────────────────────────────────────────────────────

def process_frame(frame: np.ndarray, camera_id: str) -> List[Dict]:
    """
    Detect + recognise all faces in frame, mark attendance, save unknowns.

    Returns list of result dicts per detected face:
      {emp_id, name, status, distance, bbox}
    """
    results = []
    faces = detect_faces(frame)

    for face in faces:
        crop = face["face_crop"]
        emb = extract_embedding_from_frame(crop)
        if emb is None:
            continue

        emp_id, name, distance = recognize_face(emb)
        bbox = (face["x"], face["y"], face["w"], face["h"])

        if emp_id:
            newly_marked = db.mark_attendance(emp_id, name, camera_id)
            status = "Marked Present" if newly_marked else "Already Marked"
            time_str = datetime.now().strftime("%I:%M %p")
            logger.info(
                "✅  Detected: %-20s | %-16s | Camera: %s | Time: %s | Dist: %.3f",
                name, status, camera_id, time_str, distance,
            )
            results.append({
                "emp_id": emp_id,
                "name": name,
                "status": status,
                "distance": distance,
                "bbox": bbox,
            })
        else:
            # Save unknown face image
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            unknown_path = os.path.join(UNKNOWN_FACES_DIR, f"unknown_{camera_id}_{ts}.jpg")
            cv2.imwrite(unknown_path, crop)
            db.log_unknown_face(unknown_path, camera_id)
            logger.warning("❓  Unknown face detected on camera %s | dist=%.3f | saved: %s",
                           camera_id, distance, unknown_path)
            results.append({
                "emp_id": None,
                "name": "Unknown",
                "status": "Unknown",
                "distance": distance,
                "bbox": bbox,
            })

    return results


# ──────────────────────────────────────────────────────────────────────────────
#  Employee registration helper
# ──────────────────────────────────────────────────────────────────────────────

def register_employee_with_image(emp_id: str, name: str, image_path: str,
                                  department: str = "General") -> Dict:
    """
    Extract embedding from image and persist employee to DB + cache.
    Returns dict with success flag and message.
    """
    if not os.path.exists(image_path):
        return {"success": False, "message": f"Image not found: {image_path}"}

    if db.employee_exists(emp_id):
        return {"success": False, "message": f"Employee ID '{emp_id}' already exists"}

    embedding = extract_embedding(image_path)
    if embedding is None:
        return {"success": False, "message": "No face detected in the provided image"}

    db.add_employee(emp_id, name, image_path, department, embedding.tolist())
    _cache.add(emp_id, name, embedding)
    logger.info("Employee registered: %s (%s)", name, emp_id)
    return {"success": True, "message": f"Employee '{name}' registered successfully"}
