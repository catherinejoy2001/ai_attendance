"""
demo_test.py - Quick smoke-test that uses a local webcam (no RTSP needed).

Usage:
  python demo_test.py

This will:
  1. Init the database
  2. Register a dummy employee from a saved photo (if provided)
  3. Start the API server in the background
  4. Demonstrate API calls via requests
"""

import os
import sys
import time
import json
import threading
import requests

# Patch config to use local webcam
import config
config.DEFAULT_CAMERAS = [{"id": "cam_00", "name": "Webcam", "url": "0"}]

# Import after patching
from main import app, initialise

BASE = "http://127.0.0.1:5000"


def run_server():
    initialise()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)


def wait_for_server(retries=20):
    for _ in range(retries):
        try:
            requests.get(f"{BASE}/health", timeout=1)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    print("\n" + "=" * 60)
    print("  AI Attendance System – Demo Test")
    print("=" * 60)

    # Start Flask in background thread
    t = threading.Thread(target=run_server, daemon=True)
    t.start()

    if not wait_for_server():
        print("❌  Server did not start in time. Exiting.")
        sys.exit(1)
    print("✅  Server is up\n")

    # ── Health ────────────────────────────────────────────────
    r = requests.get(f"{BASE}/health")
    print(f"[GET /health] {r.status_code}")
    print(json.dumps(r.json(), indent=2))

    # ── List employees ────────────────────────────────────────
    r = requests.get(f"{BASE}/employees")
    print(f"\n[GET /employees] count={r.json().get('count', 0)}")

    # ── Start webcam ──────────────────────────────────────────
    print("\n[POST /start_camera] Starting local webcam …")
    r = requests.post(f"{BASE}/start_camera")
    print(json.dumps(r.json(), indent=2))

    # ── Let it run for 30 seconds ─────────────────────────────
    print("\n⏳  Running face detection for 30 seconds (point webcam at a registered face)…")
    print("   Press Ctrl+C to stop early.\n")
    try:
        for i in range(30, 0, -1):
            time.sleep(1)
            if i % 5 == 0:
                r = requests.get(f"{BASE}/attendance_today")
                stats = r.json().get("stats", {})
                print(f"   [{30-i:02d}s] Present today: {stats.get('present', 0)} / {stats.get('total_employees', 0)}")
    except KeyboardInterrupt:
        pass

    # ── Today's attendance ────────────────────────────────────
    r = requests.get(f"{BASE}/attendance_today")
    data = r.json()
    print(f"\n[GET /attendance_today]")
    print(f"  Date   : {data['stats']['date']}")
    print(f"  Present: {data['stats']['present']} / {data['stats']['total_employees']}")
    for rec in data.get("attendance", []):
        print(f"  ✅  {rec['name']} ({rec['emp_id']}) – in at {rec['time_in']}")

    # ── Stop cameras ──────────────────────────────────────────
    r = requests.post(f"{BASE}/stop_camera", json={"all": True})
    print(f"\n[POST /stop_camera] {r.json()['message']}")
    print("\n✅  Demo complete!")


if __name__ == "__main__":
    main()
