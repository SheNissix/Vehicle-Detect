"""Philippine vehicle detector: Streamlit app for Model 1 (YOLO11s)."""
import io
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()  # lets PIL open .heic/.heif files

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).parent
WEIGHTS = ROOT / "best.pt"
SAMPLE_DIR = ROOT / "sample_images"

DEFAULT_CONF = 0.423          # best overall F1 on the valid split
MIN_CONF = 0.05               # model runs once at this floor; the slider filters afterward
IMG_SIZES = [640, 960, 1280]  # 640 is the size used in training and evaluation
DEFAULT_IOU = 0.7             # Ultralytics default NMS IoU
MAX_SIDE = 1280               # shrink big photos before inference to save memory
MAX_UPLOAD_MB = 25            # keep in sync with .streamlit/config.toml

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "heic", "heif"]
EXTS = {f".{t}" for t in IMAGE_TYPES}

# mAP@50 on the test split. Update these when the model changes.
METRICS = {
    "All": 0.853,
    "Bus": 0.956,
    "Car": 0.803,
    "Jeepney": 0.880,
    "Motorcycle": 0.833,
    "Tricycle": 0.753,
    "Truck": 0.803,
    "Van": 0.940,
}

st.set_page_config(page_title="Philippine vehicle detector", layout="wide")

_predict_lock = threading.Lock()  # the cached model is shared across user sessions


# ---------------------------------------------------------------- model + inference
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return YOLO(str(WEIGHTS))


def open_image(source):
    """Open a file-like object or path, fix phone rotation, shrink it."""
    img = Image.open(source)
    img.draft("RGB", (MAX_SIDE, MAX_SIDE))  # cheaper JPEG decode; no-op for other formats
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


@st.cache_resource(max_entries=8, show_spinner="Detecting vehicles...")
def detect(image_bytes: bytes, imgsz: int, iou: float):
    """Run the model once per (image, size, IoU). Moving the confidence slider reuses this."""
    model = load_model()
    image = open_image(io.BytesIO(image_bytes))
    with _predict_lock:
        t0 = time.perf_counter()
        result = model.predict(image, conf=MIN_CONF, iou=iou, imgsz=imgsz, verbose=False)[0]
        elapsed = time.perf_counter() - t0
    return result, elapsed


# ---------------------------------------------------------------- UI pieces
def choose_source(samples):
    """Return (bytes, label, size_in_bytes) for the chosen photo, or None."""
    options = ["Upload", "Camera"] + (["Sample"] if samples else [])
    mode = st.radio("Photo source", options, horizontal=True)

    if mode == "Upload":
        f = st.file_uploader("Upload a photo", type=IMAGE_TYPES)
        if f is not None:
            return f.getvalue(), "your upload", f.size
    elif mode == "Camera":
        f = st.camera_input("Take a photo")
        if f is not None:
            data = f.getvalue()
            return data, "your camera photo", len(data)
    else:
        choice = st.selectbox(
            "Sample photo",
            samples,
            format_func=lambda p: p.stem.replace("_", " ").replace("-", " "),
        )
        if choice is not None:
            data = choice.read_bytes()
            return data, "sample photo", len(data)
    return None


def show_results(result, elapsed, label, conf, selected, class_names):
    names = result.names
    confs = result.boxes.conf.tolist()
    clss = [int(c) for c in result.boxes.cls.tolist()]
    keep = [
        i for i, (c, k) in enumerate(zip(confs, clss))
        if c >= conf and names[k] in selected
    ]

    if keep:
        shown = result[keep]
        annotated = shown.plot()[..., ::-1]  # BGR to RGB
    else:
        shown = None
        annotated = result.orig_img[..., ::-1]
    found = [names[clss[i]] for i in keep]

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
        st.caption(f"Model run took {elapsed:.1f} s (reused when you move the slider).")

    if shown is not None:
        buf = io.BytesIO()
        Image.fromarray(annotated).save(buf, format="PNG")
        boxes = shown.boxes.xyxy.tolist()
        table = pd.DataFrame(
            {
                "class": found,
                "confidence": [round(confs[i], 3) for i in keep],
                "x1": [round(b[0]) for b in boxes],
                "y1": [round(b[1]) for b in boxes],
                "x2": [round(b[2]) for b in boxes],
                "y2": [round(b[3]) for b in boxes],
            }
        )
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Download annotated image", buf.getvalue(), "detections.png", "image/png")
        d2.download_button("Download detections (CSV)", table.to_csv(index=False), "detections.csv", "text/csv")
        with st.expander("Detection details"):
            st.dataframe(table, hide_index=True)


def show_about(class_names):
    with st.expander("About this model"):
        st.write(
            "YOLO11s fine-tuned on the MAYONDON 7K vehicle dataset (Roboflow Universe, CC BY 4.0) "
            "after removing augmented copies and images that appeared in more than one split."
        )
        expected = {c.lower() for c in METRICS if c != "All"}
        if {n.lower() for n in class_names} != expected:
            st.warning(
                "The classes in best.pt do not match the metrics table below. "
                "Update METRICS in app.py for the new model."
            )
        st.dataframe(
            pd.DataFrame({"Class": list(METRICS), "mAP@50 (test)": list(METRICS.values())}),
            hide_index=True,
        )
        st.write("Known limits:")
        st.markdown(
            "- Tricycle is the weakest class. Many of its detections match no label, and some labels may be missing or misplaced. This is not verified.\n"
            "- Near-identical frames from the same video clip can sit in both train and test, so scores may be optimistic.\n"
            "- The model has not been tested on independent Philippine street footage.\n"
            "- Scenes in the data are mostly sparse, so dense traffic is not well measured."
        )


# ---------------------------------------------------------------- main
def main():
    if not WEIGHTS.exists():
        st.error("best.pt was not found next to app.py. Add the trained weights to the repository root.")
        st.stop()

    model = load_model()
    class_names = [model.names[i] for i in sorted(model.names)]

    st.title("Philippine vehicle detector")
    st.write(
        "Upload a street photo, take one, or pick a sample. The model looks for "
        + ", ".join(n.lower() for n in class_names[:-1])
        + f" and {class_names[-1].lower()}."
    )

    with st.sidebar:
        st.header("Detection settings")
        conf = st.slider(
            "Confidence threshold",
            min_value=MIN_CONF,
            max_value=0.95,
            value=DEFAULT_CONF,
            step=0.01,
            help="0.423 gave the best overall F1 on the validation split. "
            "Lower values find more vehicles but add more false detections.",
        )
        picked_classes = st.multiselect(
            "Only show these classes",
            class_names,
            default=[],
            placeholder="All classes",
        )
        selected = picked_classes or class_names  # empty means no filter
        imgsz = st.selectbox(
            "Detection size (pixels)",
            IMG_SIZES,
            index=0,
            help="The model was trained and tested at 640. Larger sizes can pick up smaller, "
            "more distant vehicles but run slower, and their accuracy was not measured.",
        )
        with st.expander("Advanced"):
            iou = st.slider(
                "Overlap limit (NMS IoU)",
                min_value=0.3,
                max_value=0.9,
                value=DEFAULT_IOU,
                step=0.05,
                help="Lower values merge overlapping boxes more aggressively. "
                "Raise it in crowded traffic if vehicles are being merged. "
                "Changing this reruns the model.",
            )

    samples = (
        sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in EXTS)
        if SAMPLE_DIR.exists()
        else []
    )

    picked = choose_source(samples)
    if picked is None:
        st.info("Choose a photo to start.")
    else:
        data, label, size = picked
        if size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"That file is larger than {MAX_UPLOAD_MB} MB. Use a smaller photo.")
        else:
            try:
                result, elapsed = detect(data, imgsz, iou)
            except Exception as e:
                st.error("That file could not be read as an image. Try a different photo.")
                st.caption(f"Details: {type(e).__name__}")
            else:
                show_results(result, elapsed, label, conf, selected, class_names)

    show_about(class_names)


if __name__ == "__main__":
    main()"""Philippine vehicle detector: Streamlit app for Model 1 (YOLO11s)."""
import io
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()  # lets PIL open .heic/.heif files

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).parent
WEIGHTS = ROOT / "best.pt"
SAMPLE_DIR = ROOT / "sample_images"

DEFAULT_CONF = 0.423          # best overall F1 on the valid split
MIN_CONF = 0.05               # model runs once at this floor; the slider filters afterward
IMG_SIZES = [640, 960, 1280]  # 640 is the size used in training and evaluation
DEFAULT_IOU = 0.7             # Ultralytics default NMS IoU
MAX_SIDE = 1280               # shrink big photos before inference to save memory
MAX_UPLOAD_MB = 25            # keep in sync with .streamlit/config.toml

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "heic", "heif"]
EXTS = {f".{t}" for t in IMAGE_TYPES}

# mAP@50 on the test split. Update these when the model changes.
METRICS = {
    "All": 0.853,
    "Bus": 0.956,
    "Car": 0.803,
    "Jeepney": 0.880,
    "Motorcycle": 0.833,
    "Tricycle": 0.753,
    "Truck": 0.803,
    "Van": 0.940,
}

st.set_page_config(page_title="Philippine vehicle detector", layout="wide")

_predict_lock = threading.Lock()  # the cached model is shared across user sessions


# ---------------------------------------------------------------- model + inference
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return YOLO(str(WEIGHTS))


def open_image(source):
    """Open a file-like object or path, fix phone rotation, shrink it."""
    img = Image.open(source)
    img.draft("RGB", (MAX_SIDE, MAX_SIDE))  # cheaper JPEG decode; no-op for other formats
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


@st.cache_resource(max_entries=8, show_spinner="Detecting vehicles...")
def detect(image_bytes: bytes, imgsz: int, iou: float):
    """Run the model once per (image, size, IoU). Moving the confidence slider reuses this."""
    model = load_model()
    image = open_image(io.BytesIO(image_bytes))
    with _predict_lock:
        t0 = time.perf_counter()
        result = model.predict(image, conf=MIN_CONF, iou=iou, imgsz=imgsz, verbose=False)[0]
        elapsed = time.perf_counter() - t0
    return result, elapsed


# ---------------------------------------------------------------- UI pieces
def choose_source(samples):
    """Return (bytes, label, size_in_bytes) for the chosen photo, or None."""
    options = ["Upload", "Camera"] + (["Sample"] if samples else [])
    mode = st.radio("Photo source", options, horizontal=True)

    if mode == "Upload":
        f = st.file_uploader("Upload a photo", type=IMAGE_TYPES)
        if f is not None:
            return f.getvalue(), "your upload", f.size
    elif mode == "Camera":
        f = st.camera_input("Take a photo")
        if f is not None:
            data = f.getvalue()
            return data, "your camera photo", len(data)
    else:
        choice = st.selectbox(
            "Sample photo",
            samples,
            format_func=lambda p: p.stem.replace("_", " ").replace("-", " "),
        )
        if choice is not None:
            data = choice.read_bytes()
            return data, "sample photo", len(data)
    return None


def show_results(result, elapsed, label, conf, selected, class_names):
    names = result.names
    confs = result.boxes.conf.tolist()
    clss = [int(c) for c in result.boxes.cls.tolist()]
    keep = [
        i for i, (c, k) in enumerate(zip(confs, clss))
        if c >= conf and names[k] in selected
    ]

    if keep:
        shown = result[keep]
        annotated = shown.plot()[..., ::-1]  # BGR to RGB
    else:
        shown = None
        annotated = result.orig_img[..., ::-1]
    found = [names[clss[i]] for i in keep]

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
        st.caption(f"Model run took {elapsed:.1f} s (reused when you move the slider).")

    if shown is not None:
        buf = io.BytesIO()
        Image.fromarray(annotated).save(buf, format="PNG")
        boxes = shown.boxes.xyxy.tolist()
        table = pd.DataFrame(
            {
                "class": found,
                "confidence": [round(confs[i], 3) for i in keep],
                "x1": [round(b[0]) for b in boxes],
                "y1": [round(b[1]) for b in boxes],
                "x2": [round(b[2]) for b in boxes],
                "y2": [round(b[3]) for b in boxes],
            }
        )
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Download annotated image", buf.getvalue(), "detections.png", "image/png")
        d2.download_button("Download detections (CSV)", table.to_csv(index=False), "detections.csv", "text/csv")
        with st.expander("Detection details"):
            st.dataframe(table, hide_index=True)


def show_about(class_names):
    with st.expander("About this model"):
        st.write(
            "YOLO11s fine-tuned on the MAYONDON 7K vehicle dataset (Roboflow Universe, CC BY 4.0) "
            "after removing augmented copies and images that appeared in more than one split."
        )
        expected = {c.lower() for c in METRICS if c != "All"}
        if {n.lower() for n in class_names} != expected:
            st.warning(
                "The classes in best.pt do not match the metrics table below. "
                "Update METRICS in app.py for the new model."
            )
        st.dataframe(
            pd.DataFrame({"Class": list(METRICS), "mAP@50 (test)": list(METRICS.values())}),
            hide_index=True,
        )
        st.write("Known limits:")
        st.markdown(
            "- Tricycle is the weakest class. Many of its detections match no label, and some labels may be missing or misplaced. This is not verified.\n"
            "- Near-identical frames from the same video clip can sit in both train and test, so scores may be optimistic.\n"
            "- The model has not been tested on independent Philippine street footage.\n"
            "- Scenes in the data are mostly sparse, so dense traffic is not well measured."
        )


# ---------------------------------------------------------------- main
def main():
    if not WEIGHTS.exists():
        st.error("best.pt was not found next to app.py. Add the trained weights to the repository root.")
        st.stop()

    model = load_model()
    class_names = [model.names[i] for i in sorted(model.names)]

    st.title("Philippine vehicle detector")
    st.write(
        "Upload a street photo, take one, or pick a sample. The model looks for "
        + ", ".join(n.lower() for n in class_names[:-1])
        + f" and {class_names[-1].lower()}."
    )

    with st.sidebar:
        st.header("Detection settings")
        conf = st.slider(
            "Confidence threshold",
            min_value=MIN_CONF,
            max_value=0.95,
            value=DEFAULT_CONF,
            step=0.01,
            help="0.423 gave the best overall F1 on the validation split. "
            "Lower values find more vehicles but add more false detections.",
        )
        picked_classes = st.multiselect(
            "Only show these classes",
            class_names,
            default=[],
            placeholder="All classes",
        )
        selected = picked_classes or class_names  # empty means no filter
        imgsz = st.selectbox(
            "Detection size (pixels)",
            IMG_SIZES,
            index=0,
            help="The model was trained and tested at 640. Larger sizes can pick up smaller, "
            "more distant vehicles but run slower, and their accuracy was not measured.",
        )
        with st.expander("Advanced"):
            iou = st.slider(
                "Overlap limit (NMS IoU)",
                min_value=0.3,
                max_value=0.9,
                value=DEFAULT_IOU,
                step=0.05,
                help="Lower values merge overlapping boxes more aggressively. "
                "Raise it in crowded traffic if vehicles are being merged. "
                "Changing this reruns the model.",
            )

    samples = (
        sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in EXTS)
        if SAMPLE_DIR.exists()
        else []
    )

    picked = choose_source(samples)
    if picked is None:
        st.info("Choose a photo to start.")
    else:
        data, label, size = picked
        if size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"That file is larger than {MAX_UPLOAD_MB} MB. Use a smaller photo.")
        else:
            try:
                result, elapsed = detect(data, imgsz, iou)
            except Exception as e:
                st.error("That file could not be read as an image. Try a different photo.")
                st.caption(f"Details: {type(e).__name__}")
            else:
                show_results(result, elapsed, label, conf, selected, class_names)

    show_about(class_names)


if __name__ == "__main__":
    main()
