"""Optional Streamlit image inspector. Run: streamlit run app.py"""
import cv2
import numpy as np
import streamlit as st
from dip.config import PreprocessConfig, ThresholdConfig, MorphologyConfig, ShapeConfig
from dip.pipeline import HumanShapePipeline
from dip.visualization import show_diagnostics
import matplotlib.pyplot as plt

st.set_page_config(page_title="Human Shape Detection | DIP", layout="wide")
st.title("Human Shape Detection Using Binary Image Processing")
st.caption("Classical, inspectable DIP pipeline — not a deep-learning detector.")
upload = st.file_uploader("Upload JPG, PNG, or BMP", type=["jpg", "jpeg", "png", "bmp"])
with st.sidebar:
    st.header("Preprocessing")
    blur = st.selectbox("Denoising", ["gaussian", "median", "bilateral", "none"])
    blur_k = st.slider("Denoising kernel", 1, 15, 5, step=2)
    bg = st.selectbox("Background subtraction", ["none", "mog2", "running"])
    st.header("Thresholding")
    mode = st.selectbox("Mode", ["otsu", "manual", "adaptive_mean", "adaptive_gaussian"])
    threshold = st.slider("Manual threshold", 0, 255, 100)
    invert = st.checkbox("Invert mask")
    st.header("Morphology")
    morph = st.selectbox("Operation", ["open_close", "open", "close", "erode", "dilate", "none"])
    element = st.selectbox("Structuring element", ["ellipse", "rect", "cross"])
    morph_k = st.slider("Morphology kernel", 1, 21, 3, step=2)
    iterations = st.slider("Iterations", 1, 5, 1)
    fill = st.checkbox("Fill enclosed holes", True)
    st.header("Shape filtering")
    min_area = st.number_input("Minimum area", min_value=0, value=500)
    min_aspect = st.slider("Minimum height/width", 0.1, 8.0, 1.2)
    max_aspect = st.slider("Maximum height/width", 1.0, 12.0, 6.0)
    min_solidity = st.slider("Minimum solidity", 0.0, 1.0, 0.45)

if upload:
    raw = np.frombuffer(upload.read(), np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("The uploaded file could not be decoded.")
    else:
        cfg = HumanShapePipeline(
            PreprocessConfig(blur=blur, kernel_size=blur_k, background=bg),
            ThresholdConfig(mode=mode, value=threshold, invert=invert),
            MorphologyConfig(operation=morph, shape=element, kernel_size=morph_k,
                             iterations=iterations, fill_holes=fill),
            ShapeConfig(min_area=int(min_area), min_aspect_ratio=min_aspect,
                        max_aspect_ratio=max_aspect, min_solidity=min_solidity)
        )
        result = cfg.process(frame)
        cols = st.columns(5)
        panels = [("Original", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                  ("Denoised", result["gray"]), ("Binary", result["binary"]),
                  ("Cleaned", result["cleaned"]),
                  ("Detections", cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB))]
        for col, (label, img) in zip(cols, panels):
            col.image(img, caption=label, use_container_width=True, clamp=True)
        accepted = [o for o in result["objects"] if o["accepted"]]
        st.metric("Accepted human-shape candidates", len(accepted))
        rows = [{k: v for k, v in o.items() if k not in ("contour", "hull")} for o in result["objects"]]
        st.dataframe(rows, use_container_width=True)
        csv_bytes = __import__("pandas").DataFrame(rows).to_csv(index=False).encode()
        st.download_button("Download metrics CSV", csv_bytes, "shape_metrics.csv", "text/csv")
else:
    st.info("Upload an image to inspect all five DIP stages.")
