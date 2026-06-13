"""
Raspberry Pi GPIO Button Listener — Fruit Detector
====================================================
Runs on boot via systemd. Manages the detector stack.

Wiring:
    GPIO 17 ──[Button 1]── GND   →  Send current detection to API
    GPIO 27 ──[Button 2]── GND   →  Start / stop detect.py

Setup (run once on Pi):
    sudo cp fruit-detector.service /etc/systemd/system/
    sudo systemctl enable fruit-detector.service
    sudo systemctl start fruit-detector.service

Requirements (Pi):
    pip3 install gpiozero requests
"""

import json
import subprocess
import time
from pathlib import Path

import requests

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR  = Path(__file__).parent
API_URL      = "http://localhost:8000"
STATE_FILE   = Path("/tmp/fruit_detection.json")   # written by detect.py
PYTHON       = str(PROJECT_DIR / "venv" / "bin" / "python3")   # Pi venv path
CAMERA_INDEX = 0
# ──────────────────────────────────────────────────────────────────────────────

detect_process = None
api_process    = None


def start_api_server():
    global api_process
    if api_process and api_process.poll() is None:
        return  # already running
    print("[launcher] Starting API server...")
    api_process = subprocess.Popen(
        [PYTHON, str(PROJECT_DIR / "api_server.py")],
        cwd=str(PROJECT_DIR),
    )
    time.sleep(2)
    print("[launcher] API server ready.")


def start_model():
    global detect_process
    if detect_process and detect_process.poll() is None:
        print("[launcher] Model already running.")
        return
    print("[launcher] Starting model...")
    detect_process = subprocess.Popen(
        [PYTHON, str(PROJECT_DIR / "detect.py"),
         "--scale", "--camera", str(CAMERA_INDEX)],
        cwd=str(PROJECT_DIR),
    )
    print("[launcher] Model started.")


def stop_model():
    global detect_process
    if detect_process and detect_process.poll() is None:
        print("[launcher] Stopping model...")
        detect_process.terminate()
        try:
            detect_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            detect_process.kill()
        print("[launcher] Model stopped.")


def toggle_model():
    """Button 2: start if not running, stop if running."""
    global detect_process
    if detect_process and detect_process.poll() is None:
        stop_model()
    else:
        start_model()


def send_detection():
    """Button 1: send latest detection state to API."""
    if not STATE_FILE.exists():
        print("[launcher] No detection yet — run the model first.")
        return
    try:
        with open(STATE_FILE) as f:
            payload = json.load(f)
        if not payload.get("item"):
            print("[launcher] Nothing detected to send.")
            return
        resp = requests.post(f"{API_URL}/detect", json=payload, timeout=2)
        print(f"[launcher] Sent: {payload['item']} | {payload['weight']}g "
              f"| conf {payload['confidence']} → {resp.json()}")
    except requests.exceptions.ConnectionError:
        print("[launcher] API server not reachable.")
    except Exception as e:
        print(f"[launcher] Send error: {e}")


def main():
    start_api_server()

    try:
        from gpiozero import Button
        from signal import pause

        btn_send   = Button(17, pull_up=True, bounce_time=0.1)
        btn_toggle = Button(27, pull_up=True, bounce_time=0.1)

        btn_send.when_pressed   = send_detection
        btn_toggle.when_pressed = toggle_model

        print("[launcher] GPIO ready.")
        print("  Button 1 (GPIO 17) → send detection")
        print("  Button 2 (GPIO 27) → start / stop model")
        pause()

    except (ImportError, Exception) as e:
        print(f"[launcher] GPIO unavailable ({e}) — API server running, use detect.py manually.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
