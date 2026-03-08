import io
from typing import Dict, List, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

UNIFORM_LABEL_FONT_SIZE = 56


# -----------------------------
# Page config (must be first)
# -----------------------------
st.set_page_config(
    page_title="YOLOv8 Premium Vision Dashboard",
    page_icon="🚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# UI Styling
# -----------------------------
st.markdown(
    """
    <style>
    :root {
        --bg: #eef3f9;
        --card: #ffffff;
        --border: #dbe5f0;
        --ink: #0f172a;
        --muted: #475569;
        --accent: #1f6feb;
        --accent-soft: rgba(31, 111, 235, 0.10);
        --shadow: 0 10px 30px rgba(16, 32, 51, 0.08);
        --radius: 18px;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(31,111,235,0.10), transparent 45%),
            radial-gradient(circle at 95% 10%, rgba(15,184,173,0.08), transparent 40%),
            var(--bg);
        color: var(--ink);
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.2rem;
        max-width: 1400px;
    }

    .hero-card {
        background: #ffffff;
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        border-radius: 22px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 0.8rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.1;
        color: var(--ink);
        margin: 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        margin-top: 0.45rem;
        color: var(--muted);
        font-size: 0.98rem;
    }

    .soft-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(16,32,51,0.10), transparent);
        margin: 0.85rem 0 1rem 0;
    }

    .section-label {
        font-weight: 650;
        color: var(--ink);
        font-size: 1.02rem;
        margin-bottom: 0.35rem;
    }

    .card-shell {
        background: var(--card);
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        border-radius: var(--radius);
        padding: 0.85rem 0.9rem;
        margin-bottom: 1rem;
    }

    .mini-label {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 0.1rem 0 0.4rem 0;
    }

    .filename-pill {
        display: inline-block;
        background: var(--accent-soft);
        color: var(--accent);
        border: 1px solid rgba(31,111,235,0.14);
        border-radius: 999px;
        padding: 0.18rem 0.55rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.65rem 0.85rem;
        box-shadow: 0 8px 24px rgba(16, 32, 51, 0.05);
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(16,32,51,0.06);
        background: #f8fbff;
    }

    /* Force readable contrast for text, but avoid overriding widget internals globally */
    .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
        color: var(--ink);
    }

    .stApp span, .stApp small {
        color: var(--muted);
    }

    [data-testid="stSidebar"] * {
        color: #1a2a3d !important;
    }

    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #5d6e84 !important;
    }

    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.35rem;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        background: #f3f7ff !important;
        border: 1px dashed rgba(31,111,235,0.35) !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] * {
        color: #1a2a3d !important;
        opacity: 1 !important;
    }

    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] div {
        color: #1f2f45 !important;
    }

    /* Uploaded file row (filename / size / remove icon) */
    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFileName"] *,
    [data-testid="stFileUploaderDeleteBtn"],
    [data-testid="stFileUploaderDeleteBtn"] * {
        color: #0f172a !important;
        fill: #0f172a !important;
        opacity: 1 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
        color: #0f172a !important;
    }

    [data-baseweb="select"] > div,
    .stSlider [data-baseweb="slider"] {
        background-color: transparent;
    }

    button[kind="secondary"],
    button[kind="primary"] {
        border-radius: 12px !important;
    }

    /* Streamlit buttons / download buttons */
    .stButton button,
    .stDownloadButton button {
        background: linear-gradient(180deg, #103a7a, #0b2c5c) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        font-weight: 600 !important;
    }

    .stButton button *,
    .stDownloadButton button * {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        background: linear-gradient(180deg, #144892, #103a7a) !important;
        border-color: rgba(255,255,255,0.18) !important;
    }

    /* Make code pills in sidebar readable */
    [data-testid="stSidebar"] code {
        background: #edf3fb !important;
        color: #28415d !important;
        border: 1px solid #dbe6f3 !important;
        border-radius: 8px !important;
        padding: 0.08rem 0.25rem !important;
    }

    [data-testid="stImage"] img {
        border-radius: 14px;
    }

    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }

    /* Sliders / radios / toggles labels + values */
    [data-testid="stSidebar"] .stSlider * ,
    [data-testid="stSidebar"] .stRadio * ,
    [data-testid="stSidebar"] .stToggle * {
        color: #1a2a3d !important;
        opacity: 1 !important;
    }

    /* Metrics text was too faint */
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] * {
        color: #0f172a !important;
        opacity: 1 !important;
    }

    [data-testid="stMetricLabel"] {
        color: #475569 !important;
    }

    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Model loading (cached)
# -----------------------------
@st.cache_resource
def load_models() -> Tuple[YOLO, YOLO]:
    detect_model = YOLO("models/yolov8n-toilet-3class-detect.pt")
    seg_model = YOLO("models/yolov8n-toilet-3class-seg.pt")
    return detect_model, seg_model


# -----------------------------
# Helpers
# -----------------------------
def pil_to_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def parse_metrics(result) -> Tuple[int, float, float]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0, 0.0, 0.0
    confs = boxes.conf.detach().cpu().numpy().astype(float)
    return int(len(confs)), float(np.mean(confs)), float(np.sum(confs))


def parse_detections(result) -> List[Dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy().astype(float)
    classes = (
        boxes.cls.detach().cpu().numpy().astype(int)
        if boxes.cls is not None
        else np.zeros(len(xyxy), dtype=int)
    )
    names = result.names if isinstance(result.names, dict) else {}

    detections = []
    for coords, conf, cls_id in zip(xyxy, confs, classes):
        x1, y1, x2, y2 = coords.tolist()
        detections.append(
            {
                "class_id": int(cls_id),
                "class_name": str(names.get(int(cls_id), int(cls_id))),
                "confidence": float(conf),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            }
        )
    return detections


def draw_gradient_label(
    image: Image.Image,
    text: str,
    x: int,
    y: int,
    font: ImageFont.ImageFont,
) -> None:
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])
    text_off_x = -bbox[0]
    text_off_y = -bbox[1]

    pad_x, pad_y = 12, 8
    chip = (
        x - pad_x,
        y - pad_y,
        x + text_w + pad_x,
        y + text_h + pad_y,
    )
    draw.rounded_rectangle(chip, radius=10, fill=(8, 16, 22), outline=(185, 255, 245), width=2)

    mask = Image.new("L", (text_w, text_h), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.text((text_off_x, text_off_y), text, font=font, fill=255)

    # Soft shadow behind text to improve readability on bright masks.
    shadow = Image.new("L", (text_w, text_h), 0)
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_draw.text((text_off_x, text_off_y), text, font=font, fill=220)
    shadow_rgb = Image.new("RGB", (text_w, text_h), (0, 0, 0))
    image.paste(shadow_rgb, (x + 2, y + 2), shadow)

    start = np.array([0, 255, 220], dtype=np.float32)
    end = np.array([255, 255, 80], dtype=np.float32)
    grad = np.zeros((text_h, text_w, 3), dtype=np.uint8)
    for i in range(text_w):
        t = i / max(1, text_w - 1)
        grad[:, i, :] = (start * (1.0 - t) + end * t).astype(np.uint8)

    grad_img = Image.fromarray(grad, mode="RGB")
    image.paste(grad_img, (x, y), mask)


def load_readable_font(size: int) -> ImageFont.ImageFont:
    font_candidates = [
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def class_font_size(class_name: str) -> int:
    class_key = class_name.strip().lower()
    scale_map = {
        "aquapro": 1.7,
        "montecarlo": 1.0,
        "smart": 0.82,
    }
    scale = scale_map.get(class_key, 1.0)
    return max(24, int(UNIFORM_LABEL_FONT_SIZE * scale))


def draw_custom_labels(
    rendered: Image.Image,
    result,
    show_labels: bool,
    show_conf: bool,
) -> None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy().astype(float)
    classes = (
        boxes.cls.detach().cpu().numpy().astype(int)
        if boxes.cls is not None
        else np.zeros(len(xyxy), dtype=int)
    )
    names = result.names if isinstance(result.names, dict) else {}
    img_w, img_h = rendered.size
    draw = ImageDraw.Draw(rendered)

    for coords, conf, cls_id in zip(xyxy, confs, classes):
        x1, y1, _, _ = coords.tolist()
        class_name = str(names.get(int(cls_id), int(cls_id)))
        label_parts = []
        if show_labels:
            label_parts.append(class_name)
        if show_conf:
            label_parts.append(f"{float(conf):.2f}")
        label_text = " ".join(label_parts).strip()
        if not label_text:
            continue

        font = load_readable_font(class_font_size(class_name))
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = max(1, text_bbox[2] - text_bbox[0])
        text_h = max(1, text_bbox[3] - text_bbox[1])
        tx = max(6, min(int(x1), img_w - text_w - 14))
        ty = int(y1) - (text_h + 18) if int(y1) > (text_h + 26) else int(y1) + 6
        ty = max(6, min(ty, img_h - text_h - 12))
        draw_gradient_label(rendered, label_text, tx, ty, font)


def render_overlay(
    base_image: Image.Image,
    result,
    task_type: str,
    show_overlay: bool,
    mask_opacity: float,
    show_labels: bool,
    show_conf: bool,
    show_boxes: bool,
) -> Image.Image:
    if not show_overlay:
        return base_image.copy()

    if task_type == "Detection":
        plotted = result.plot(
            boxes=True,
            labels=False,
            conf=False,
            line_width=3,
            font_size=UNIFORM_LABEL_FONT_SIZE,
        )
    else:
        plotted = result.plot(
            boxes=show_boxes,
            labels=False,
            conf=False,
            masks=True,
            line_width=2,
            font_size=20,
            color_mode="instance",
        )
    rendered = Image.fromarray(plotted[:, :, ::-1]).convert("RGB")

    # Keep segmentation mask opacity control while preserving labels/conf overlays.
    if task_type == "Segmentation":
        alpha = float(np.clip(mask_opacity, 0.1, 1.0))
        rendered = Image.blend(base_image.convert("RGB"), rendered, alpha)

    if show_labels or show_conf:
        draw_custom_labels(
            rendered=rendered,
            result=result,
            show_labels=show_labels,
            show_conf=show_conf,
        )

    return rendered


def infer_images(
    images: List[Image.Image],
    model: YOLO,
    task_type: str,
    conf_thresh: float,
    show_overlay: bool,
    mask_opacity: float,
    show_labels: bool,
    show_conf: bool,
    show_boxes: bool,
):
    if not images:
        return []

    results = model(images, conf=conf_thresh, verbose=False)
    outputs = []

    for img, result in zip(images, results):
        count, avg_conf, conf_sum = parse_metrics(result)
        rendered = render_overlay(
            base_image=img,
            result=result,
            task_type=task_type,
            show_overlay=show_overlay,
            mask_opacity=mask_opacity,
            show_labels=show_labels,
            show_conf=show_conf,
            show_boxes=show_boxes,
        )
        detections = parse_detections(result)
        outputs.append(
            {
                "result": result,
                "input_image": img,
                "output_image": rendered,
                "count": count,
                "avg_conf": avg_conf,
                "conf_sum": conf_sum,
                "detections": detections,
            }
        )
    return outputs


def section_card_start() -> None:
    st.markdown('<div class="card-shell">', unsafe_allow_html=True)


def section_card_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Load models
# -----------------------------
detect_model, seg_model = load_models()


# -----------------------------
# Sidebar controls
# -----------------------------
with st.sidebar:
    st.markdown("## Controls")
    model_choice = st.radio("Model", ["Detection", "Segmentation"], index=0)
    mode_choice = st.radio("Mode", ["Single Image", "Batch Upload"], index=0)
    conf_thresh = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
    show_overlay = st.toggle("Show overlay", value=True)
    show_boxes = True
    mask_opacity = 0.55
    if model_choice == "Segmentation":
        show_boxes = st.checkbox("Show Boxes", value=False)
        mask_opacity = st.slider("Mask opacity", 0.1, 1.0, 0.55, 0.05)

    st.markdown("---")
    st.caption("Models")
    st.caption("Detection: `yolov8n-toilet-3class-detect.pt`")
    st.caption("Segmentation: `yolov8n-toilet-3class-seg.pt`")


# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="hero-card">
        <p class="hero-title">YOLOv8 Toilet Vision Dashboard</p>
        <div class="hero-subtitle">
            Interactive detection and segmentation workspace with single-image and batch analysis.
        </div>
    </div>
    <div class="soft-divider"></div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Single image mode
# -----------------------------
if mode_choice == "Single Image":
    uploaded = st.file_uploader(
        "Upload a single image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if uploaded is None:
        st.info("Upload one image to run inference.")
    else:
        input_image = Image.open(uploaded).convert("RGB")
        active_model = detect_model if model_choice == "Detection" else seg_model
        outputs = infer_images(
            images=[input_image],
            model=active_model,
            task_type=model_choice,
            conf_thresh=conf_thresh,
            show_overlay=show_overlay,
            mask_opacity=mask_opacity,
            show_labels=True,
            show_conf=True,
            show_boxes=show_boxes,
        )
        item = outputs[0]

        with st.container():
            col_left, col_right = st.columns(2, gap="large")

            with col_left:
                section_card_start()
                st.markdown('<div class="section-label">Input Preview</div>', unsafe_allow_html=True)
                st.image(item["input_image"], use_container_width=True)
                section_card_end()

            with col_right:
                section_card_start()
                st.markdown('<div class="section-label">Result Preview</div>', unsafe_allow_html=True)
                st.image(item["output_image"], use_container_width=True)
                st.download_button(
                    "Download annotated result",
                    data=pil_to_bytes(item["output_image"]),
                    file_name=f"{uploaded.name.rsplit('.', 1)[0]}_result.png",
                    mime="image/png",
                    use_container_width=True,
                )
                section_card_end()

        st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Total detections", item["count"])
        with m2:
            st.metric("Average confidence", f"{item['avg_conf']:.3f}")

        st.markdown("### Predictions")
        if item["detections"]:
            for det in item["detections"]:
                st.write(f"{det['class_name']} — {det['confidence']:.3f}")
        else:
            st.caption("No detections found for this image.")


# -----------------------------
# Batch upload mode
# -----------------------------
else:
    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Upload multiple images to run batch inference.")
    else:
        images = [Image.open(file).convert("RGB") for file in uploaded_files]
        active_model = detect_model if model_choice == "Detection" else seg_model
        outputs = infer_images(
            images=images,
            model=active_model,
            task_type=model_choice,
            conf_thresh=conf_thresh,
            show_overlay=show_overlay,
            mask_opacity=mask_opacity,
            show_labels=True,
            show_conf=True,
            show_boxes=show_boxes,
        )

        for row_start in range(0, len(outputs), 3):
            with st.container():
                cols = st.columns(3, gap="medium")
                for col, idx in zip(cols, range(row_start, min(row_start + 3, len(outputs)))):
                    item = outputs[idx]
                    file = uploaded_files[idx]
                    with col:
                        section_card_start()
                        st.markdown(
                            f'<div class="filename-pill">{file.name}</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown('<div class="mini-label">Input</div>', unsafe_allow_html=True)
                        st.image(item["input_image"], use_container_width=True)
                        st.markdown('<div class="mini-label">Result</div>', unsafe_allow_html=True)
                        st.image(item["output_image"], use_container_width=True)
                        c1, c2 = st.columns(2)
                        with c1:
                            st.caption(f"Detections: {item['count']}")
                        with c2:
                            st.caption(f"Avg conf: {item['avg_conf']:.3f}")
                        if item["detections"]:
                            for det in item["detections"]:
                                st.caption(f"{det['class_name']} — {det['confidence']:.3f}")
                        else:
                            st.caption("No detections.")
                        st.download_button(
                            "Download result",
                            data=pil_to_bytes(item["output_image"]),
                            file_name=f"{file.name.rsplit('.', 1)[0]}_result.png",
                            mime="image/png",
                            key=f"download_{idx}_{file.name}",
                            use_container_width=True,
                        )
                        section_card_end()

        total_detections = int(sum(item["count"] for item in outputs))
        total_conf_sum = float(sum(item["conf_sum"] for item in outputs))
        batch_avg_conf = (total_conf_sum / total_detections) if total_detections else 0.0

        st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Aggregate total detections", total_detections)
        with m2:
            st.metric("Average confidence (batch)", f"{batch_avg_conf:.3f}")
