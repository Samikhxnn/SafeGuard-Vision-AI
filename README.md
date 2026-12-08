# 🛡️ SafeGuard Vision AI
### Real-Time Industrial PPE Compliance & Danger-Zone Monitoring System

SafeGuard Vision AI is a computer vision-based industrial safety monitoring system built with Python, YOLO11, and OpenCV. It detects workers, monitors helmet compliance, identifies restricted-zone breaches, and provides real-time safety alerts through a web dashboard.

## 🖥️ Demo

<!-- Add your dashboard screenshot below -->

![SafeGuard Vision AI Dashboard](assets/demo.png)

## ✨ Features

- **Helmet Compliance Detection:** Identifies workers wearing or not wearing safety helmets.
- **Human Detection & Tracking:** Tracks detected workers and maintains individual tracking IDs.
- **Danger-Zone Monitoring:** Detects workers entering user-defined restricted areas.
- **Real-Time Alerts:** Highlights helmet violations and danger-zone breaches.
- **Interactive Zone Configuration:** Define and manage restricted zones using polygon coordinates.
- **Multiple Video Sources:** Supports webcams, uploaded videos, and RTSP camera streams.
- **Live Dashboard:** Web-based monitoring with real-time video visualization and system status.
- **Performance Monitoring:** Displays live FPS and compute-device information.

## 🛠️ Tech Stack

- Python
- YOLO11
- PyTorch
- OpenCV
- NumPy
- HTML, CSS & JavaScript
- HTTP Server & REST APIs
- Server-Sent Events (SSE)

## 📂 Project Structure

```text
SafeGuard-Vision-AI/
│
├── main.py
├── detector_engine.py
├── renderer.py
├── danger_zone.py
├── server.py
│
├── static/
│   └── index.html
│
├── config/
│   └── zones.json
│
├── uploads/
├── assets/
│   └── demo.png
│
└── requirements.txt
```

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
cd SafeGuard-Vision-AI
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

## 🚀 Usage

**Start the dashboard**

```bash
python main.py
```

**Start with webcam**

```bash
python main.py --source webcam
```

**Start with a video file**

```bash
python main.py --source video.mp4
```

**Start with an RTSP camera**

```bash
python main.py --source "rtsp://your-camera-url"
```

Open the dashboard:

```text
http://127.0.0.1:8080
```

## 🏗️ System Capabilities

The system processes incoming video frames through a detection engine, evaluates worker safety conditions, and renders visual indicators for:

- Helmet compliance status
- Individual worker tracking IDs
- Restricted-zone entry events
- Active safety alerts
- Live processing performance

Danger zones are configurable and use normalized polygon coordinates to support different video resolutions.

## 🎯 Project Objective

To develop an intelligent industrial safety monitoring solution that automates PPE compliance checks and restricted-area monitoring using real-time computer vision, helping improve workplace safety and hazard awareness.

## 👨‍💻 Author

**Samikh Khan**

