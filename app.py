
import cv2
import streamlit as st
import torch
from pathlib import Path

from src.inference import load_checkpoint, predict
from src.models import CLASS_NAMES


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    BASE_DIR
    / "checkpoints"
    / "EfficientNetB0_lr0.0001_best.pth"
)

MODEL_NAME = "EfficientNetB0"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CAMERA_INDEX = 0



# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_detection_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {CHECKPOINT_PATH}"
        )

    model, report = load_checkpoint(
        model_name=MODEL_NAME,
        checkpoint_path=CHECKPOINT_PATH,
        device=DEVICE,
        dropout=0.3,
        num_classes=3
    )

    if not report.get("complete", False):
        raise RuntimeError(
            "Checkpoint gagal dimuat secara lengkap."
        )

    return model


# =====================================================
# LAPTOP CAMERA
# =====================================================

class LaptopCamera:

    def __init__(self, camera_index=0):

        self.cap = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW
        )

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                "Kamera laptop tidak dapat dibuka."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):

        if self.cap is None or not self.cap.isOpened():
            return None

        success, frame = self.cap.read()

        if not success:
            return None

        return frame

    def release(self):

        if self.cap is not None:
            self.cap.release()
            self.cap = None


# =====================================================
# DRAW PREDICTION
# =====================================================

def draw_prediction(frame, result):

    display = frame.copy()

    label = result["label"]
    confidence = result["confidence"]
    box = result["box"]
    face_detected = result["face_detected"]

    if label == "Real":
        color = (0, 255, 0)

    elif label in ["Print Spoof", "Digital Screen Spoof"]:
        color = (0, 0, 255)

    else:
        color = (0, 255, 255)

    if face_detected and box is not None:

        x, y, w, h = map(int, box)

        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            color,
            3
        )

        text = f"{label}: {confidence:.2f}%"

        text_y = max(y - 10, 25)

        cv2.putText(
            display,
            text,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return display


# =====================================================
# DISPLAY PREDICTION RESULT
# =====================================================

def show_prediction(result):

    st.subheader("Prediction Result")

    label = result["label"]
    confidence = result["confidence"]

    if label == "Real":
        st.success(f"Prediction: {label}")

    elif label in ["Print Spoof", "Digital Screen Spoof"]:
        st.error(f"Prediction: {label}")

    else:
        st.warning(f"Prediction: {label}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    with col2:
        st.metric(
            "Inference Time",
            f"{result['infer_ms']:.2f} ms"
        )

    st.markdown("**Class Probabilities**")

    for i, class_name in enumerate(CLASS_NAMES):

        probability = float(result["probs"][i])

        st.write(
            f"{class_name}: {probability:.2f}%"
        )

        st.progress(
            max(0.0, min(probability / 100, 1.0))
        )


# =====================================================
# LIVE DETECTION
# =====================================================

@st.fragment(run_every=0.3)
def live_detection():

    camera = st.session_state.get("camera")

    if camera is None:
        st.info("Klik Start Camera untuk memulai kamera.")
        return

    frame = camera.read()

    if frame is None:
        st.warning("Gagal membaca frame dari kamera.")
        return

    try:

        with torch.inference_mode():
            result = predict(
                model=st.session_state.model,
                image_bgr=frame,
                model_name=MODEL_NAME,
                device=DEVICE
            )

        display = draw_prediction(frame, result)

        col1, col2 = st.columns([3, 2])

        with col1:
            st.image(
                cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )

        with col2:
            show_prediction(result)

    except Exception as e:
        st.error(f"Inference error: {e}")


# =====================================================
# TAKE PHOTO
# =====================================================

@st.fragment(run_every=0.3)
def take_photo():

    camera = st.session_state.get("camera")

    if camera is None:
        st.info("Klik Start Camera untuk membuka kamera.")
        return

    frame = camera.read()

    if frame is None:
        st.warning("Gagal membaca frame dari kamera.")
        return

    col1, col2 = st.columns([3, 2])

    with col1:

        st.subheader("Camera Preview")

        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True
        )

        if st.button(
            "Take Photo",
            type="primary",
            use_container_width=True
        ):

            captured_frame = frame.copy()

            try:

                with torch.inference_mode():
                    result = predict(
                        model=st.session_state.model,
                        image_bgr=captured_frame,
                        model_name=MODEL_NAME,
                        device=DEVICE
                    )

                st.session_state.photo_frame = captured_frame
                st.session_state.photo_result = result

            except Exception as e:
                st.error(f"Prediction error: {e}")

    with col2:

        st.subheader("Prediction Result")

        result = st.session_state.get("photo_result")
        captured_frame = st.session_state.get("photo_frame")

        if result is not None:

            display = draw_prediction(
                captured_frame,
                result
            )

            st.image(
                cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )

            show_prediction(result)

        else:
            st.info("Tekan Take Photo untuk mengambil gambar dan melakukan prediksi.")


# =====================================================
# STREAMLIT INTERFACE
# =====================================================

st.set_page_config(
    page_title="Face Anti-Spoofing",
    page_icon="🔐",
    layout="wide"
)

st.title("Face Anti-Spoofing Detection")

st.caption(
    "Deep Learning-based Face Presentation Attack Detection"
)

# Initialize session state

if "camera" not in st.session_state:
    st.session_state.camera = None

if "photo_result" not in st.session_state:
    st.session_state.photo_result = None

if "photo_frame" not in st.session_state:
    st.session_state.photo_frame = None


# Load model

try:

    if "model" not in st.session_state:
        with st.spinner("Loading EfficientNetB0 model..."):
            st.session_state.model = load_detection_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# Model information

st.markdown(
    f"**Model:** {MODEL_NAME}  |  "
    f"**Device:** {DEVICE.upper()}"
)

st.divider()


# Select detection mode

mode = st.radio(
    "Select Detection Mode",
    ["Live Detection", "Take Photo"],
    horizontal=True
)


# Start and stop camera

col1, col2 = st.columns(2)

with col1:

    if st.button(
        "Start Camera",
        type="primary",
        use_container_width=True
    ):

        if st.session_state.camera is None:

            try:
                st.session_state.camera = LaptopCamera(
                    CAMERA_INDEX
                )

                st.session_state.photo_result = None
                st.session_state.photo_frame = None

                st.success("Camera started.")

            except Exception as e:
                st.error(str(e))

with col2:

    if st.button(
        "Stop Camera",
        use_container_width=True
    ):

        if st.session_state.camera is not None:

            st.session_state.camera.release()
            st.session_state.camera = None

        st.session_state.photo_result = None
        st.session_state.photo_frame = None

        st.success("Camera stopped.")


st.divider()


# Display selected mode

if mode == "Live Detection":

    st.subheader("Live Detection")

    live_detection()

elif mode == "Take Photo":

    st.subheader("Take Photo")

    take_photo()
