# AI-IoT Smart Inventory Management System — Backend & ML Pipeline

**Final-year B.Tech Capstone Project**
Group 13 · B.Tech CSBS · Bharati Vidyapeeth Deemed University

*Authors: Ashvini Gaonkar & Tsailung Chen*

> This repository contains the backend ML pipeline and IoT firmware for the system.
> The companion Flutter mobile app (Android/iOS) is in a separate repository — link to be added.

---

## Overview

A real-time AI-powered inventory management system designed for fruit and vegetable vendors. A camera mounted above the vendor's weighing scale identifies the produce using a fine-tuned YOLOv8 model and simultaneously reads the weight from the digital scale display using OCR. The result is sent to a FastAPI server and surfaced to the vendor's mobile app.

The entire inference stack runs on a **Raspberry Pi 4B** — no cloud dependency for real-time detection. Two GPIO buttons allow the vendor to trigger a detection send or toggle the camera feed without touching a screen.

```
[Camera] ──► [detect.py: YOLOv8 + EasyOCR]
                        │
                        ▼
             [api_server.py: FastAPI]
                        │
              ┌─────────┴──────────┐
              ▼                    ▼
     [Flutter Mobile App]   [GPIO Buttons + OLED]
        (separate repo)      (button_listener.py)
```

---

## Features

- **Real-time produce detection** — YOLOv8 model identifies fruits and vegetables from a live webcam feed at ~30 FPS (on Pi 4B at reduced resolution)
- **Automated weight reading** — EasyOCR reads the digital scale (SF-400A) display directly from the camera frame; no separate scale sensor needed
- **Stable weight output** — sliding-window majority vote across 18 frames eliminates flickering OCR readings
- **REST API for mobile** — FastAPI endpoints let the Flutter app poll the latest detection and fetch full history
- **Inventory logging** — every confirmed detection is timestamped and persisted to `detections.json`
- **GPIO button control** — Button 1 sends the current detection to the API; Button 2 starts/stops the detection process
- **Runs on boot** — systemd service (`fruit-detector.service`) auto-starts the listener on Pi power-up
- **Auto-labeling tool** — `auto_label.py` uses the trained model to pseudo-label new images, accelerating dataset expansion

---

## Tech Stack

| Component | Technology |
|---|---|
| Object detection | [YOLOv8](https://github.com/ultralytics/ultralytics) (Ultralytics) |
| Scale OCR | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| Computer vision | OpenCV |
| REST API | FastAPI + Uvicorn |
| Hardware | Raspberry Pi 4B, Waveshare OLED HAT |
| GPIO | gpiozero |
| Dataset management | [Roboflow](https://roboflow.com) |
| Training hardware | NVIDIA RTX 4060 8 GB (Windows, CUDA) |
| Language | Python 3.10+ |

---

## Project Structure

```
FruitDetection_Fresh/
│
├── api_server.py           # FastAPI server — /detect (POST), /latest (GET), /history (GET)
├── detect.py               # Real-time webcam inference: YOLOv8 + EasyOCR; SPACE sends to API
├── weight_reader.py        # EasyOCR scale reader — auto-detects LCD panel, ROI selection, majority vote
├── button_listener.py      # Raspberry Pi GPIO handler — manages detect.py subprocess; systemd entry point
│
├── train.py                # YOLOv8 fine-tuning script (tuned for RTX 4060 8 GB)
├── auto_label.py           # Pseudo-labeling: runs trained model on raw images → YOLO .txt labels
├── split_data.py           # Splits flat images/labels into train/val/test folder structure
│
├── test_scale.py           # Standalone scale OCR test (no YOLO) — useful for calibrating ROI
├── test_photos.py          # Batch offline test: YOLO + OCR on a folder of static photos
│
├── scale_roi.json          # Saved pixel coordinates of the scale display in the camera frame
├── fruit-detector.service  # systemd unit — auto-starts button_listener.py on Pi boot
├── requirements.txt        # Python dependencies
│
├── dataset/                # Roboflow dataset config (images excluded — see note below)
│   └── data.yaml           # Class definitions and split paths (4 classes: apple, banana, ginger, onion)
│
├── yolov8n.pt              # YOLOv8-nano pretrained weights (Ultralytics, 6 MB)
├── yolov8s.pt              # YOLOv8-small pretrained weights (Ultralytics, 22 MB)
├── yolo26n.pt              # Custom fine-tuned weights from this project's training pipeline
│
├── phone_photos/           # Sample phone photos used for offline model validation
└── setup_photos/           # Hardware setup reference photos (Pi + camera + scale rig)
```

> **Dataset images not included** — the full dataset (~11 GB of images) is hosted on Roboflow.
> See `dataset/data.yaml` for the project URL.
> Trained weights (`yolo26n.pt`) are included so you can run inference without retraining.

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- (For training) NVIDIA GPU with CUDA 12.1+ — see PyTorch install note below
- (For Pi deployment) Raspberry Pi 4B with a USB camera

### 1. Clone and create a virtual environment

```bash
git clone <repo-url>
cd FruitDetection_Fresh
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / Pi
source .venv/bin/activate
```

### 2. Install PyTorch (GPU — skip if CPU-only or on Pi)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

On Raspberry Pi, also install the GPIO packages:

```bash
pip install gpiozero RPi.GPIO
```

### 4. Run the API server

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

### 5. Run real-time detection (in a second terminal)

```bash
# Using the included custom-trained weights with scale OCR enabled
python detect.py --model yolo26n.pt --scale --camera 0
```

On first run with `--scale`, you will be prompted to draw a rectangle around the scale display in the camera feed. The ROI is saved to `scale_roi.json` automatically for subsequent runs.

Controls while detect.py is running:

| Key | Action |
|---|---|
| `SPACE` | Send current detection to API |
| `q` | Quit |
| `p` | Pause / resume |
| `s` | Save screenshot |
| `r` | Re-select scale ROI |

### 6. Pi deployment (auto-start on boot)

```bash
sudo cp fruit-detector.service /etc/systemd/system/
sudo systemctl enable fruit-detector
sudo systemctl start fruit-detector
```

GPIO wiring:
- `GPIO 17` → Button 1 → GND — *send detection to API*
- `GPIO 27` → Button 2 → GND — *toggle detect.py on/off*

---

## Training Your Own Model

```bash
# Download your dataset from Roboflow into dataset/
python train.py --model n --epochs 100 --batch 32 --data dataset/data.yaml
```

The `--model` flag accepts `n`, `s`, `m`, `l`, `x` (YOLOv8 sizes, smallest to largest).
Training outputs are saved to `runs/train/fruit_veg_detector/`.

To expand the dataset with new images using the existing model:

```bash
python auto_label.py --model yolo26n.pt --source new_images/ --output dataset_converted/
python split_data.py --source dataset_converted/ --dest dataset_final/
```

---

## Mobile App

The vendor-facing Flutter mobile app (Android/iOS) is in a separate repository.
It polls `/latest` and `/history` from the FastAPI server to display real-time detection results and inventory history.

*Repository link: (to be added)*

---

## Authors

| Name | Role |
|---|---|
| Ashvini Gaonkar | ML pipeline, dataset curation, model training |
| Tsailung Chen | IoT firmware, API server, Flutter integration |

**Group 13 Capstone Project**
B.Tech Computer Science & Business Systems (CSBS)
Bharati Vidyapeeth Deemed University

---

## License

This project is submitted as an academic capstone. The dataset (`dataset/data.yaml`) is sourced from Roboflow under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
YOLOv8 pretrained weights are from [Ultralytics](https://github.com/ultralytics/ultralytics) under AGPL-3.0.
