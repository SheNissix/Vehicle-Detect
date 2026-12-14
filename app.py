"""Philippine vehicle detector: Streamlit app for Model 1 (YOLO11s)."""
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()  # lets PIL open .heic/.heif files

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "best.pt"
SAMPLE_DIR = ROOT / "sample_images"
DEFAULT_CONF = 0.423      # best overall F1 on the valid split
IMG_SIZES = [640, 960, 1280]  # 640 is the size used in training and evaluation
MAX_SIDE = 1280           # shrink big photos before inference to save memory
MAX_UPLOAD_MB = 25

st.set_page_config(page_title="Philippine vehicle detector", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return YOLO(str(WEIGHTS))


def open_image(source):
    """Open an uploaded file or a sample path, fix phone rotation, shrink it."""
    img = Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


if not WEIGHTS.exists():
    st.error("best.pt was not found next to app.py. Add the trained weights to the repository root.")
    st.stop()

model = load_model()
class_names = [model.names[i] for i in sorted(model.names)]

st.title("Philippine vehicle detector")
st.write(
    "Upload a street photo or pick a sample. The model looks for "
    + ", ".join(n.lower() for n in class_names[:-1])
    + f" and {class_names[-1].lower()}."
)

with st.sidebar:
    st.header("Detection settings")
    conf = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONF,
        step=0.01,
        help="0.423 gave the best overall F1 on the validation split. "
        "Lower values find more vehicles but add more false detections.",
    )
    imgsz = st.selectbox(
        "Detection size (pixels)",
        IMG_SIZES,
        index=0,
        help="The model was trained and tested at 640. Larger sizes can pick up smaller, "
        "more distant vehicles but run slower, and their accuracy was not measured.",
    )

upload = st.file_uploader(
    "Upload a photo",
    type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
)

samples = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if SAMPLE_DIR.exists() else []
sample_choice = None
if samples:
    sample_choice = st.selectbox(
        "Or try a sample photo",
        samples,
        format_func=lambda p: p.stem.replace("_", " ").replace("-", " "),
        help="Ignored while a photo is uploaded.",
    )

source, label = None, ""
if upload is not None:
    if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"That file is larger than {MAX_UPLOAD_MB} MB. Upload a smaller photo.")
        st.stop()
    source, label = upload, "your upload"
elif sample_choice is not None:
    source, label = sample_choice, "sample photo"

if source is None:
    st.info("Upload a photo to start." if not samples else "Upload a photo or choose a sample to start.")
else:
    try:
        image = open_image(source)
    except Exception:
        st.error("That file could not be read as an image. Try a JPG or PNG.")
        st.stop()

    with st.spinner("Detecting vehicles..."):
        t0 = time.perf_counter()
        result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
        elapsed = time.perf_counter() - t0

    annotated = result.plot()[..., ::-1]  # BGR to RGB
    found = [model.names[int(c)] for c in result.boxes.cls.tolist()]

    left, right = st.columns([3, 1])
    with left:
        st.image(annotated, caption=f"Detections on {label} (confidence {conf:.2f} or higher)")
    with right:
        st.metric("Vehicles found", len(found))
        if found:
            counts = pd.Series(found).value_counts().rename_axis("Vehicle").reset_index(name="Count")
            st.dataframe(counts, hide_index=True)
        else:
            st.write("No vehicles at this threshold. Try lowering it in the sidebar.")
        st.caption(f"Inference took {elapsed:.1f} s on a shared CPU.")

with st.expander("About this model"):
    st.write(
        "YOLO11s fine-tuned on the MAYONDON 7K vehicle dataset (Roboflow Universe, CC BY 4.0) "
        "after removing augmented copies and images that appeared in more than one split."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Class": ["All", "Bus", "Car", "Jeepney", "Motorcycle", "Tricycle", "Truck", "Van"],
                "mAP@50 (test)": [0.853, 0.956, 0.803, 0.880, 0.833, 0.753, 0.803, 0.940],
            }
        ),
        hide_index=True,
    )
    st.write("Known limits:")
    st.markdown(
        "- Tricycle is the weakest class. Many of its detections match no label, and some labels may be missing or misplaced. This is not verified.\n"
        "- Near-identical frames from the same video clip can sit in both train and test, so scores may be optimistic.\n"
        "- The model has not been tested on independent Philippine street footage.\n"
        "- Scenes in the data are mostly sparse, so dense traffic is not well measured."
    )
