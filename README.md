# 🤖 RoboFest Healthcare Autonomous Robot

## AI-Powered Navigation System with YOLOv8 + Computer Vision

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green.svg)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLOv8-Ultralytics-red.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Navigation Logic](#-navigation-logic)
- [Performance](#-performance)
- [Troubleshooting](#-troubleshooting)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

**RoboFest Healthcare Autonomous Robot** is an intelligent navigation system designed for healthcare environments. It combines **YOLOv8 AI object detection** with traditional computer vision techniques to create a robust, real-time navigation solution for autonomous robots.

The system is optimized for **Raspberry Pi** and other low-power embedded devices, making it perfect for:
- 🏥 **Hospital navigation** (delivery robots, cleaning robots)
- 🏠 **Assistive robotics** (elderly care, patient assistance)
- 📦 **Logistics** (autonomous delivery in healthcare facilities)
- 🧹 **Sanitization** (UV disinfection robots)

---

## ✨ Features

### 🧠 Smart Navigation
- **Real-time path following** with color-agnostic detection
- **Intelligent obstacle avoidance** with dynamic replanning
- **Emergency stop** on person detection (healthcare safety priority)
- **Arrow recognition** for directional commands
- **Systematic search** when path is lost

### 👁️ Advanced Vision
- **YOLOv8 Nano** for accurate object detection (6MB model)
- **Multi-scale arrow detection** (↑ ← →)
- **Fallback detection** when YOLO not available
- **Background subtraction** for moving object detection

### 🚀 Optimized Performance
- **10-15 FPS** on Raspberry Pi 4
- **Lightweight** (only 6MB model size)
- **TensorFlow Lite** compatible
- **Coral USB Accelerator** support

### 🛡️ Safety First
- **Healthcare-grade safety** - immediate stop on person detection
- **Obstacle clearance calculation**
- **Confidence-based decision making**
- **Path validation** to prevent false positives

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Camera Input                             │
│                    (640x480 @ 15fps)                         │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Region of Interest                        │
│                   (Bottom 45% of frame)                      │
└────────────────────┬────────────────────────────────────────┘
                     │
         ┌───────────┼───────────┬────────────────┐
         ▼           ▼           ▼                ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  YOLO Detector  │ │  Path Detector  │ │ Arrow Detector  │
│  (AI Objects)   │ │   (CV Lines)    │ │  (Template)     │
│   People,       │ │   Hough Lines   │ │  Multi-scale    │
│   Chairs,       │ │   Contours      │ │  Shape analysis │
│   Bottles       │ │   Centers       │ │                 │
└─────────────────┘ └─────────────────┘ └─────────────────┘
         │                │                │
         └───────────┬────┴───────────────┘
                     ▼
         ┌─────────────────────────────────┐
         │    Navigation Planner           │
         │    1. Emergency Check           │
         │    2. Obstacle Analysis         │
         │    3. Arrow Commands            │
         │    4. Path Following            │
         │    5. Search Mode               │
         └─────────────────────────────────┘
                     │
                     ▼
         ┌─────────────────────────────────┐
         │    Motor Commands               │
         │   FORWARD | LEFT | RIGHT | STOP │
         └─────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites
- **Python 3.8+** installed
- **OpenCV** with Python bindings
- **Camera** (USB webcam or Raspberry Pi Camera)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/roboFest-healthcare-robot.git
cd roboFest-healthcare-robot
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
# Core dependencies
pip install opencv-python numpy

# AI Object Detection (YOLOv8) - Optional but recommended
pip install ultralytics

# For better performance on Raspberry Pi
pip install tensorflow  # For TFLite conversion
```

### Step 4: Download YOLO Model (Auto-downloads)
```python
# The system automatically downloads yolov8n.pt (6MB) on first run
# Or manually download:
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
```

---

## 🚀 Usage

### Basic Run
```bash
python main.py
```

### Controls
| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `S` | Save screenshot |
| `D` | Print debug information |
| `ESC` | Emergency quit |

### Command Line Options
```bash
# Use different camera
python main.py --camera 1

# Use smaller resolution for faster FPS
python main.py --width 320 --height 240

# Disable YOLO (fallback mode)
python main.py --no-yolo

# Enable GPU acceleration
python main.py --gpu
```

---

## 🧭 Navigation Logic

### Decision Priority Chain

```
1️⃣ EMERGENCY CHECK
   └─ Person detected close? → STOP IMMEDIATELY 🛑
   
2️⃣ OBSTACLE CHECK
   └─ Object blocking path? → Calculate free space → Go around
   
3️⃣ ARROW COMMANDS
   └─ Arrow visible? → Follow arrow direction ➡️
   
4️⃣ PATH FOLLOWING
   └─ Path detected? → Calculate deviation → Correct
   
5️⃣ SEARCH MODE
   └─ Path lost? → Systematic search pattern 🔍
```

### Path Validation Criteria
The system validates paths using **5 checks**:
1. **Area** > 500 pixels (not noise)
2. **Aspect ratio** > 0.3 (elongated shape)
3. **Width** > 30% of ROI (spans across)
4. **Position** > 60% of ROI (on floor)
5. **Confidence** > 0.4 (minimum threshold)

### Arrow Recognition
```
Detected Arrow → Command
    ↑         → FORWARD
    ←         → LEFT
    →         → RIGHT
    ↓         → STOP (emergency)
```

---

## 📊 Performance

### Benchmarks

| Platform | FPS | Model Size | Memory Usage |
|----------|-----|------------|--------------|
| **Raspberry Pi 4** (CPU) | 10-15 | 6 MB | ~500 MB |
| **Raspberry Pi 4** + Coral USB | 25-30 | 6 MB | ~450 MB |
| **Desktop (GPU)** | 30-45 | 6 MB | ~800 MB |
| **Desktop (CPU)** | 15-20 | 6 MB | ~500 MB |

### Optimization Tips

#### 1. For Raspberry Pi
```python
# Reduce frame size
FRAME_WIDTH = 320  # Default: 640
FRAME_HEIGHT = 240  # Default: 480

# Process every 2nd frame
if frame_count % 2 == 0:
    process_frame()
```

#### 2. Use TensorFlow Lite
```bash
# Convert model to TFLite
pip install tensorflow
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='tflite')
"
```

#### 3. Enable Coral USB Accelerator
```bash
# Install Coral runtime
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt-get update
sudo apt-get install libedgetpu1-std
```

---

## 🔧 Troubleshooting

### Common Issues

#### ❌ "Camera not found"
```python
# Solution: Check camera index
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera found at index {i}")
        cap.release()
```

#### ❌ "YOLO not installed"
```bash
pip install ultralytics
# Or run with fallback detection (lower accuracy but works)
python main.py --no-yolo
```

#### ❌ "Slow performance on Raspberry Pi"
```python
# Solution: Reduce processing
FRAME_WIDTH = 320  # Reduce resolution
PROCESS_EVERY_N_FRAMES = 2  # Process every other frame
```

#### ❌ "False path detection"
```python
# Solution: Adjust thresholds
MIN_PATH_AREA = 1000  # Increase minimum area
MIN_PATH_CONFIDENCE = 0.6  # Increase confidence threshold
```

#### ❌ "Arrow not detected"
```python
# Solution: Lower arrow threshold
ARROW_CONFIDENCE_THRESHOLD = 0.2  # Default: 0.3
```

---

## 🚀 Future Enhancements

- [ ] **Voice commands** integration
- [ ] **Graphical UI** for monitoring
- [ ] **Web dashboard** with real-time video stream
- [ ] **SLAM integration** for mapping
- [ ] **Multi-robot coordination**
- [ ] **Machine learning** for path prediction
- [ ] **Emergency response** protocols
- [ ] **Obstacle classification** (medical equipment)
- [ ] **Patient tracking** capability
- [ ] **Automatic recharging** system

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** changes (`git commit -m 'Add amazing feature'`)
4. **Push** to branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Check code style
flake8 main.py
black main.py
```

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **OpenCV** for computer vision tools
- **RoboFest** for the competition inspiration
- **Healthcare Robotics** community

---

## 📞 Contact

- **Project Maintainer**: [Your Name](mailto:your.email@example.com)
- **GitHub Issues**: [Report Bug](https://github.com/yourusername/roboFest-healthcare-robot/issues)
- **Documentation**: [Wiki](https://github.com/yourusername/roboFest-healthcare-robot/wiki)

---

## 📸 Screenshots

### Main Interface
```
┌─────────────────────────────────────────────────────────────┐
│ ┌────────────────────────────────────────────────────────┐ │
│ │                  Camera View                            │ │
│ │   [--------------------------]                          │ │
│ │   [    Person detected!     ]                          │ │
│ │   [    🚶 STOP!           ]                          │ │
│ │   [--------------------------]                          │ │
│ └────────────────────────────────────────────────────────┘ │
│ ┌────────────────────────────────────────────────────────┐ │
│ │ >>> STOP <<<                                           │ │
│ │ ⚠ PERSON DETECTED - EMERGENCY STOP                     │ │
│ │ Path: ✓ VALID (conf: 0.85)                            │ │
│ │ Objects: 1  | Arrow: NONE  | FPS: 15                  │ │
│ └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Debug Output
```
============================================================
DECISION: FORWARD (0.82)
REASON: ✅ Following path straight
PATH VALID: True (conf: 0.72)
PATH CENTER: 320
OBJECTS: 2
  - person at (280, 150) (conf: 0.95)
  - chair at (400, 200) (conf: 0.78)
ARROW: none (0.00)
============================================================
```

---

## ⭐ Support

If you find this project helpful, please give it a ⭐ on GitHub!

---

**Built with ❤️ for Healthcare Robotics** 🤖🏥