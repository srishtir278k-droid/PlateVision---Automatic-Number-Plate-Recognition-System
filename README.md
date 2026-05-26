# 🔍 PlateVision — Automatic Number Plate Recognition System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-ff6b35?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=flat-square&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Vision-green?style=flat-square&logo=opencv)

A real-time Automatic Number Plate Recognition (ANPR) system built with YOLOv8 object detection and EasyOCR text extraction, wrapped in a modern Streamlit web interface.

---

## ✨ Features

- 📷 **Image Detection** — Upload any vehicle image and extract plate numbers instantly
- 🎬 **Video Detection** — Process full video files frame by frame
- 📡 **Live Webcam** — Real-time detection from webcam feed (local only)
- 📋 **Detection History** — Track all detections with confidence scores
- ⬇️ **Export** — Download annotated images, videos, and CSV history

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| YOLOv8 (Ultralytics) | Number plate detection |
| EasyOCR | Text extraction from plates |
| OpenCV | Image preprocessing |
| Streamlit | Web UI |
| Python 3.10+ | Core language |

---

## 📁 Project Structure

```
PlateVision/
├── app.py                  # Main Streamlit application
├── train.py                # YOLOv8 training script
├── requirements.txt        # Dependencies
├── utils/
│   ├── __init__.py
│   └── anpr_engine.py      # Detection + OCR engine
└── YOLO_dataset/
    ├── data.yaml           # Dataset config
    ├── images/             # Training images
    └── labels/             # YOLO format labels
```

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/srishtir278k-droid/PlateVision---Automatic-Number-Plate-Recognition-System.git
cd PlateVision---Automatic-Number-Plate-Recognition-System
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🏋️ Train the Model

> Make sure your dataset is placed in `YOLO_dataset/` folder with correct `data.yaml` paths.

```bash
python train.py
```

Trained weights will be saved at:
```
runs/detect/anpr_v1/weights/best.pt
```

---

## 🚀 Run the App

```bash
streamlit run app.py
```

Open browser at: **http://localhost:8501**

---

## 📸 How to Use

1. Run the app with `streamlit run app.py`
2. Select input mode from sidebar — **Image / Video / Webcam**
3. Adjust confidence threshold as needed
4. Upload image or video
5. View detected plates and extracted text
6. Download results or export history as CSV

---

## 📦 Requirements

```
streamlit
ultralytics
easyocr
opencv-python
Pillow
pandas
numpy
torch
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Notes

- Model weights (`best.pt`) are not included — run `train.py` first
- Webcam mode works only when running locally
- GPU recommended for faster inference (CPU also supported)

---

## 👩‍💻 Made with ❤️ using YOLOv8 + EasyOCR + Streamlit
