import time
import cv2
import av
import streamlit as st
import streamlit.components.v1 as components
import torch
import numpy as np
from pathlib import Path
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from src.inference import load_checkpoint, predict
from src.models import CLASS_NAMES


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Face Anti-Spoofing",
    page_icon="🔐",
    layout="wide"
)

st.markdown(
    """
    <style>

    /* Detection mode options */
    div[data-testid="stRadio"] label[data-baseweb="radio"] {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }

    div[data-testid="stRadio"] label[data-baseweb="radio"] p {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    BASE_DIR
    / "models"
    / "EfficientNetB0_lr0.0001_best.pth"
)

MODEL_NAME = "EfficientNetB0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# METERED TURN CONFIGURATION
# =====================================================

def get_metered_ice_servers():

    username = st.secrets["METERED_TURN_USERNAME"]
    credential = st.secrets["METERED_TURN_CREDENTIAL"]

    return [
        {
            "urls": "stun:stun.relay.metered.ca:80"
        },
        {
            "urls": "turn:global.relay.metered.ca:80",
            "username": username,
            "credential": credential
        },
        {
            "urls": "turn:global.relay.metered.ca:80?transport=tcp",
            "username": username,
            "credential": credential
        },
        {
            "urls": "turn:global.relay.metered.ca:443",
            "username": username,
            "credential": credential
        },
        {
            "urls": "turns:global.relay.metered.ca:443?transport=tcp",
            "username": username,
            "credential": credential
        }
    ]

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
# DRAW PREDICTION
# =====================================================

def draw_prediction(frame, result):

    display = frame.copy()

    label = result["label"]
    confidence = float(result["confidence"]) * 100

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

        cv2.putText(
            display,
            text,
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return display


# =====================================================
# DISPLAY PREDICTION
# =====================================================

def show_prediction(result):

    label = result["label"]
    confidence = float(result["confidence"]) * 100

    st.subheader("Prediction Result")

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

        probability = float(result["probs"][i]) * 100

        st.write(
            f"{class_name}: {probability:.2f}%"
        )

        st.progress(
            max(0.0, min(probability / 100, 1.0))
        )


# =====================================================
# WEBRTC VIDEO PROCESSOR
# =====================================================

class FaceAntiSpoofProcessor(VideoProcessorBase):

    def __init__(self, model):

        self.model = model
        self.latest_result = None
        self.latest_error = None
        self.last_infer_time = 0.0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        current_time = time.monotonic()

        # Limit inference frequency to reduce server workload
        if current_time - self.last_infer_time >= 0.2:

            self.last_infer_time = current_time

            try:

                with torch.inference_mode():

                    result = predict(
                        model=self.model,
                        image_bgr=image,
                        model_name=MODEL_NAME,
                        device=DEVICE
                    )

                self.latest_result = result
                self.latest_error = None

            except Exception as e:

                self.latest_error = str(e)

        if self.latest_result is not None:

            image = draw_prediction(
                image,
                self.latest_result
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# LIVE DETECTION
# =====================================================

def live_detection(model):

    col_video, col_prediction = st.columns(
        [1, 1],
        gap="large"
    )

    # ================================================
    # LEFT: CAMERA
    # ================================================

    with col_video:

        st.subheader("Live Camera")

        ctx = webrtc_streamer(
            key="face-anti-spoofing",

            video_processor_factory=lambda: FaceAntiSpoofProcessor(
                model
            ),

            media_stream_constraints={
                "video": {
                    "width": {
                        "ideal": 1280,
                        "max": 1920
                    },
                    "height": {
                        "ideal": 720,
                        "max": 1080
                    },
                    "frameRate": {
                        "ideal": 24,
                        "max": 30
                    }
                },
                "audio": False
            },

            video_html_attrs={
                "style": {
                    "width": "100%",
                    "height": "auto"
                },
                "controls": False
            },

            rtc_configuration={
                "iceServers": get_metered_ice_servers()
            },

            async_processing=True
        )

    # ================================================
    # RIGHT: PREDICTION
    # ================================================

    with col_prediction:

        st.subheader("Prediction Result")

        @st.fragment(run_every=0.5)
        def prediction_panel():

            processor = ctx.video_processor

            if processor is None:

                st.info("Click START to activate your camera.")

            elif processor.latest_error is not None:

                st.error(
                    f"Inference error: {processor.latest_error}"
                )

            elif processor.latest_result is not None:

                show_prediction(
                    processor.latest_result
                )

            else:

                st.info("Waiting for face detection...")

        prediction_panel()


# =====================================================
# TAKE PHOTO
# =====================================================


# =====================================================
# TAKE PHOTO
# =====================================================

def take_photo(model):

    col_photo, col_prediction = st.columns(
        [1, 1],
        gap="large"
    )

    # ================================================
    # LEFT: CAMERA / CAPTURED IMAGE
    # ================================================

    with col_photo:

        st.subheader("Camera")

        captured_frame = st.session_state.get(
            "photo_frame"
        )

        # Show camera only before taking a photo
        if captured_frame is None:

            photo = st.camera_input(
                "Take a photo using your device camera",
                key="face_photo_camera",
                resolution="1080p"
            )

            if photo is not None:

                image_array = cv2.imdecode(
                    np.frombuffer(
                        photo.getvalue(),
                        dtype=np.uint8
                    ),
                    cv2.IMREAD_COLOR
                )

                if image_array is None:

                    st.session_state.photo_error = (
                        "Unable to read captured image."
                    )

                    st.rerun()

                try:

                    with torch.inference_mode():

                        result = predict(
                            model=model,
                            image_bgr=image_array,
                            model_name=MODEL_NAME,
                            device=DEVICE
                        )

                    display = draw_prediction(
                        image_array,
                        result
                    )

                    st.session_state.photo_frame = display
                    st.session_state.photo_result = result
                    st.session_state.photo_error = None

                except Exception as e:

                    # Keep original photo available
                    st.session_state.photo_frame = image_array
                    st.session_state.photo_result = None
                    st.session_state.photo_error = str(e)

                # Hide camera widget and show captured image
                st.rerun()

        else:

            # Display captured image only once
            st.image(
                cv2.cvtColor(
                    captured_frame,
                    cv2.COLOR_BGR2RGB
                ),
                channels="RGB",
                use_container_width=True
            )

            if st.button(
                "Retake Photo",
                use_container_width=True
            ):

                st.session_state.pop("photo_frame", None)
                st.session_state.pop("photo_result", None)
                st.session_state.pop("photo_error", None)

                st.rerun()

    # ================================================
    # RIGHT: PREDICTION RESULT
    # ================================================

    with col_prediction:

        st.subheader("Prediction Result")

        result = st.session_state.get(
            "photo_result"
        )

        photo_error = st.session_state.get(
            "photo_error"
        )

        if result is not None:

            show_prediction(result)

        elif photo_error is not None:

            st.error(
                f"Prediction error: {photo_error}"
            )

        else:

            st.info(
                "Take a photo to see the prediction result."
            )



# =====================================================
# MAIN INTERFACE
# =====================================================

st.title("Face Anti-Spoofing Detection")

st.caption(
    "Deep Learning-based Face Presentation Attack Detection"
)

# Load model

try:

    with st.spinner("Loading EfficientNetB0 model..."):
        model = load_detection_model()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# Model information

st.markdown(
    f"**Model:** {MODEL_NAME}  |  "
    f"**Device:** {DEVICE.upper()}"
)

st.divider()


# Select mode

st.markdown("### Select Detection Mode")

mode = st.radio(
    "Detection Mode",
    ["Live Detection", "Take Photo"],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# Display selected mode

if mode == "Live Detection":

    live_detection(model)

elif mode == "Take Photo":

    take_photo(model)
