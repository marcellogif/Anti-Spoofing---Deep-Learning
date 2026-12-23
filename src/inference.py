
import time
from pathlib import Path

import numpy as np
import torch

from .models import (
    CLASS_NAMES,
    build_model,
    NORMALIZATION,
    count_parameters,
    model_size_mb,
)

from .preprocessing import (
    detect_and_crop,
    to_tensor,
)


# =====================================================
# CONFIGURATION
# =====================================================

DEFAULT_MODEL = "EfficientNetB0"
DEFAULT_DROPOUT = 0.3
NUM_CLASSES = 3


# =====================================================
# CHECKPOINT UTILITIES
# =====================================================

def find_checkpoints(checkpoint_dir):

    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.exists():
        return {}

    checkpoints = {}

    for path in checkpoint_dir.glob("*.pth"):

        name = path.stem.replace("_best", "")

        checkpoints[name] = path

    return checkpoints


def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise TypeError("Invalid checkpoint format.")

    possible_keys = [
        "model_state_dict",
        "state_dict",
        "model",
        "weights",
    ]

    for key in possible_keys:

        if key in checkpoint:
            return checkpoint[key]

    return checkpoint


# =====================================================
# LOAD CHECKPOINT
# =====================================================

def load_checkpoint(
    model_name,
    checkpoint_path,
    device="cpu",
    dropout=DEFAULT_DROPOUT,
    num_classes=NUM_CLASSES,
):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(device)

    model = build_model(
        model_name,
        pretrained=False,
        dropout=dropout,
        num_classes=num_classes,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = extract_state_dict(checkpoint)

    # Remove DataParallel prefix if present.
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state_dict[key] = value

    # Strict loading to ensure full compatibility.
    model.load_state_dict(
        cleaned_state_dict,
        strict=True,
    )

    model.to(device)
    model.eval()

    total_params = count_parameters(model)

    report = {
        "checkpoint": str(checkpoint_path),
        "complete": True,
        "parameters": total_params,
        "size_mb": model_size_mb(model),
    }

    return model, report


# =====================================================
# FACE ANTI-SPOOFING PREDICTION
# =====================================================

def predict(
    model,
    image_bgr,
    model_name=DEFAULT_MODEL,
    device="cpu",
):

    if image_bgr is None:
        raise ValueError("Input image is empty.")

    device = torch.device(device)

    # -------------------------------------------------
    # 1. FACE DETECTION AND CROPPING
    # -------------------------------------------------

    rgb, box, face_detected = detect_and_crop(
        image_bgr
    )

    # -------------------------------------------------
    # 2. RETURN IF FACE NOT DETECTED
    # -------------------------------------------------

    if not face_detected:

        return {
            "label": "No Face Detected",
            "index": None,
            "confidence": 0.0,
            "probs": np.zeros(
                len(CLASS_NAMES),
                dtype=np.float32
            ),
            "infer_ms": 0.0,
            "box": None,
            "face_detected": False,
        }

    # -------------------------------------------------
    # 3. IMAGE TO TENSOR
    # -------------------------------------------------

    normalization = NORMALIZATION[model_name]

    input_tensor = to_tensor(
        rgb,
        normalization=normalization,
    )

    input_tensor = input_tensor.unsqueeze(0)

    input_tensor = input_tensor.to(device)

    # -------------------------------------------------
    # 4. MODEL INFERENCE
    # -------------------------------------------------

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    infer_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # -------------------------------------------------
    # 5. CONVERT OUTPUT
    # -------------------------------------------------

    predicted_index = int(
        predicted_index.item()
    )

    confidence = float(
        confidence.item()
    )

    probs = (
        probabilities[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    label = CLASS_NAMES[predicted_index]

    # -------------------------------------------------
    # 6. RETURN RESULT
    # -------------------------------------------------

    return {
        "label": label,
        "index": predicted_index,
        "confidence": confidence,
        "probs": probs,
        "infer_ms": infer_ms,
        "box": box,
        "face_detected": True,
    }


# =====================================================
# DECISION HELPER
# =====================================================

def decision_for(
    label,
    confidence,
    threshold=0.70
):

    if confidence < threshold:
        return "UNCERTAIN"

    if label == "Real":
        return "GRANTED"

    return "DENIED"


# =====================================================
# MODEL INFORMATION
# =====================================================

def get_model_info(model):

    return {
        "parameters": count_parameters(model),
        "size_mb": round(
            model_size_mb(model),
            2
        ),
    }


# =====================================================
# BENCHMARK
# =====================================================

def benchmark(
    model,
    image_bgr,
    model_name=DEFAULT_MODEL,
    device="cpu",
    warmup=3,
    iterations=10,
):

    for _ in range(warmup):

        predict(
            model,
            image_bgr,
            model_name=model_name,
            device=device,
        )

    times = []

    for _ in range(iterations):

        result = predict(
            model,
            image_bgr,
            model_name=model_name,
            device=device,
        )

        if result["face_detected"]:
            times.append(result["infer_ms"])

    if not times:

        return {
            "average_ms": 0.0,
            "fps": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }

    avg_ms = float(np.mean(times))

    return {
        "average_ms": avg_ms,
        "fps": 1000.0 / avg_ms if avg_ms > 0 else 0,
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
    }
