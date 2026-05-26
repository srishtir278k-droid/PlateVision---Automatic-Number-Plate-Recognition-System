import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import pandas as pd
import tempfile
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils.anpr_engine import detect_plates

st.set_page_config(
    page_title="ANPR System",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; font-size: 1rem; margin: 5px 0 0; }

    .plate-card {
        background: linear-gradient(135deg, #0f3460, #16213e);
        border: 2px solid #e94560;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        text-align: center;
    }
    .plate-text {
        font-size: 2rem;
        font-weight: 900;
        color: #ffd700;
        letter-spacing: 6px;
        font-family: 'Courier New', monospace;
    }
    .plate-conf { color: #a8b2d8; font-size: 0.85rem; margin-top: 8px; }

    .metric-card {
        background: #16213e;
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #e94560; }
    .metric-label { color: #a8b2d8; font-size: 0.85rem; }

    #MainMenu {visibility: hidden;}
    footer     {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

WEIGHTS_PATH = "runs/detect/runs/anpr_v1-3/weights/best.pt"


def pil_to_bgr(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def run_detection(bgr_img, conf, filename="upload"):
    result = detect_plates(bgr_img, weights_path=WEIGHTS_PATH, conf_threshold=conf)
    for p in result["plates"]:
        st.session_state.history.append({
            "File":       filename,
            "Plate Text": p["text"] or "-",
            "Confidence": f"{p['confidence']:.2%}",
            "Time":       time.strftime("%H:%M:%S"),
        })
    return result


def img_to_bytes(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


with st.sidebar:
    st.markdown("## Settings")
    conf_threshold = st.slider(
        "Detection Confidence",
        min_value=0.1, max_value=0.95,
        value=0.40, step=0.05,
    )
    st.markdown("---")
    st.markdown("## Source Mode")
    mode = st.radio(
        "Select input type",
        ["Image Upload", "Video Upload", "Webcam (Live)"],
        index=0,
    )
    st.markdown("---")
    st.markdown("## About")
    st.markdown("""
Automatic Number Plate Recognition System

Technologies:
- YOLOv8
- OpenCV
- EasyOCR
- Streamlit
    """)
    if st.button("Clear History"):
        st.session_state.history = []
        st.success("History cleared.")

st.markdown("""
<div class="main-header">
    <h1>Automatic Number Plate Recognition System</h1>
    <p>Detects vehicle number plates and extracts text using YOLOv8, EasyOCR, and OpenCV</p>
</div>
""", unsafe_allow_html=True)

if not Path(WEIGHTS_PATH).exists():
    st.error(
        f"Model weights not found at {WEIGHTS_PATH}\n\n"
        "Run this command first:\n"
        "python train.py"
    )
    st.stop()

if "Image" in mode:
    st.subheader("Image Detection")

    uploaded = st.file_uploader(
        "Upload a vehicle image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded:
        pil_img = Image.open(uploaded)
        bgr_img = pil_to_bgr(pil_img)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Original Image")
            st.image(pil_img, width=600)

        with st.spinner("Detecting number plates..."):
            result = run_detection(bgr_img, conf_threshold, filename=uploaded.name)

        ann_pil = bgr_to_pil(result["annotated_image"])

        with col2:
            st.markdown("### Detected Plates")
            st.image(ann_pil, width=600)

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(result['plates'])}</div>
                <div class="metric-label">Plates Detected</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{result['inference_ms']:.0f} ms</div>
                <div class="metric-label">Inference Time</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            avg_conf = (
                sum(p["confidence"] for p in result["plates"]) / len(result["plates"])
                if result["plates"] else 0
            )
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_conf:.0%}</div>
                <div class="metric-label">Avg Confidence</div>
            </div>""", unsafe_allow_html=True)

        if result["plates"]:
            st.markdown("### Extracted Plate Numbers")
            for i, p in enumerate(result["plates"], 1):
                plate_display = p["text"] if p["text"] else "Text not readable"
                st.markdown(f"""
                <div class="plate-card">
                    <div class="plate-text">{plate_display}</div>
                    <div class="plate-conf">
                        Plate {i} | Confidence: {p['confidence']:.2%} | BBox: {p['bbox']}
                    </div>
                </div>""", unsafe_allow_html=True)

            with st.expander("View Pre-processed Plate Crops"):
                cols = st.columns(min(len(result["plates"]), 4))
                for i, (p, col) in enumerate(zip(result["plates"], cols)):
                    with col:
                        st.markdown(f"**Crop {i+1}**")
                        st.image(p["crop"][:, :, ::-1], caption="Raw crop", width=200)
                        st.image(p["processed"], caption="Pre-processed", width=200)
        else:
            st.warning("No plates detected. Try lowering the confidence threshold.")

        st.download_button(
            label="Download Annotated Image",
            data=img_to_bytes(ann_pil),
            file_name=f"anpr_{uploaded.name}",
            mime="image/png",
        )

elif "Video" in mode:
    st.subheader("Video Detection")
    st.info("Upload a video file. Each frame will be processed.")

    uploaded_vid = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_vid:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())
        tfile.flush()
        tfile.close()

        cap   = cv2.VideoCapture(tfile.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps   = cap.get(cv2.CAP_PROP_FPS) or 25
        w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_tmp.close()

        writer = cv2.VideoWriter(
            out_tmp.name,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (w, h)
        )

        progress_bar    = st.progress(0, text="Processing video...")
        preview_slot    = st.empty()
        stats_slot      = st.empty()
        all_plate_texts = []
        frame_idx       = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            result = detect_plates(frame, weights_path=WEIGHTS_PATH, conf_threshold=conf_threshold)
            ann    = result["annotated_image"]
            writer.write(ann)

            for p in result["plates"]:
                if p["text"]:
                    all_plate_texts.append(p["text"])
                    st.session_state.history.append({
                        "File":       uploaded_vid.name,
                        "Plate Text": p["text"],
                        "Confidence": f"{p['confidence']:.2%}",
                        "Time":       time.strftime("%H:%M:%S"),
                    })

            pct = frame_idx / total
            progress_bar.progress(min(pct, 1.0), text=f"Frame {frame_idx}/{total}")

            if frame_idx % 10 == 0:
                preview_slot.image(
                    cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                    caption=f"Frame {frame_idx}",
                    width=700,
                )
            stats_slot.markdown(
                f"Plates found: {len(all_plate_texts)} | Unique: {len(set(all_plate_texts))}"
            )

        cap.release()
        writer.release()
        os.unlink(tfile.name)

        progress_bar.progress(1.0, text="Processing complete.")
        st.success(f"Done. {frame_idx} frames processed. {len(all_plate_texts)} plate detections.")

        if all_plate_texts:
            st.markdown("### Detected Plate Numbers")
            for txt in set(all_plate_texts):
                st.markdown(f"""
                <div class="plate-card">
                    <div class="plate-text">{txt}</div>
                </div>""", unsafe_allow_html=True)

        with open(out_tmp.name, "rb") as f:
            st.download_button(
                label="Download Annotated Video",
                data=f.read(),
                file_name=f"anpr_{uploaded_vid.name}",
                mime="video/mp4",
            )
        os.unlink(out_tmp.name)

elif "Webcam" in mode:
    st.subheader("Live Webcam Detection")
    st.warning("Webcam mode works only when running locally.")

    start_btn  = st.button("Start Webcam", type="primary")
    stop_btn   = st.button("Stop")
    frame_slot = st.empty()
    info_slot  = st.empty()

    if start_btn:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot open webcam. Check that it is connected.")
        else:
            st.info("Webcam started. Click Stop to end.")
            while not stop_btn:
                ret, frame = cap.read()
                if not ret:
                    break

                result = detect_plates(frame, weights_path=WEIGHTS_PATH, conf_threshold=conf_threshold)
                ann    = result["annotated_image"]
                pil    = Image.fromarray(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
                frame_slot.image(pil, caption="Live feed", width=700)

                texts = [p["text"] for p in result["plates"] if p["text"]]
                if texts:
                    info_slot.markdown(f"Detected: {' | '.join(texts)}")

            cap.release()

st.markdown("---")
st.subheader("Detection History")

if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)

    st.download_button(
        label="Download History as CSV",
        data=df.to_csv(index=False).encode(),
        file_name="anpr_history.csv",
        mime="text/csv",
    )
else:
    st.info("No detections yet. Upload an image or video to start.")
