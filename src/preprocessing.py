
import cv2
import numpy as np
import torch

from .models import IMG_SIZE


# =====================================================
# FACE DETECTION CONFIGURATION
# =====================================================

CASCADE_FILES = [
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml"
]

cascades = [
    cv2.CascadeClassifier(
        cv2.data.haarcascades + filename
    )
    for filename in CASCADE_FILES
]

# Pastikan cascade berhasil dimuat
for cascade in cascades:
    if cascade.empty():
        raise RuntimeError("Gagal memuat Haar Cascade.")

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


# =====================================================
# FACE DETECTION
# =====================================================

def detect_face(bgr):

    if bgr is None or bgr.size == 0:
        return None

    gray = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2GRAY
    )

    gray = clahe.apply(gray)

    H, W = gray.shape

    min_side = max(
        50,
        int(0.10 * min(H, W))
    )

    candidates = []

    for cascade in cascades:

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(min_side, min_side),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        for face in faces:

            x, y, w, h = map(int, face)

            if w <= 0 or h <= 0:
                continue

            # Filter rasio wajah
            ratio = w / float(h)

            if not 0.60 <= ratio <= 1.30:
                continue

            # Filter ukuran minimum
            if w < min_side or h < min_side:
                continue

            # Pastikan koordinat berada dalam frame
            if x < 0 or y < 0:
                continue

            if x + w > W or y + h > H:
                continue

            candidates.append((x, y, w, h))

    if not candidates:
        return None

    # Pilih kandidat dengan area terbesar
    best_face = max(
        candidates,
        key=lambda face: face[2] * face[3]
    )

    return best_face


# =====================================================
# FACE CROPPING
# =====================================================

def crop_square(img, box, margin_scale=1.6):

    H, W = img.shape[:2]

    x, y, w, h = box

    cx = x + w / 2
    cy = y + h / 2

    side = int(
        round(max(w, h) * margin_scale)
    )

    side = min(side, H, W)

    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))

    x0 = min(max(x0, 0), W - side)
    y0 = min(max(y0, 0), H - side)

    return img[
        y0:y0 + side,
        x0:x0 + side
    ]


def center_square(img):

    H, W = img.shape[:2]

    side = min(H, W)

    y0 = (H - side) // 2
    x0 = (W - side) // 2

    return img[
        y0:y0 + side,
        x0:x0 + side
    ]


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def resize_face(crop):

    interpolation = (
        cv2.INTER_AREA
        if crop.shape[0] > IMG_SIZE
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        crop,
        (IMG_SIZE, IMG_SIZE),
        interpolation=interpolation
    )


def preprocess_face(bgr):

    box = detect_face(bgr)

    detected = box is not None

    if detected:
        crop = crop_square(bgr, box)
    else:
        crop = center_square(bgr)

    crop = resize_face(crop)

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    return rgb, detected


def detect_and_crop(bgr):

    box = detect_face(bgr)

    detected = box is not None

    if detected:

        crop = crop_square(bgr, box)

        box = tuple(
            int(v) for v in box
        )

    else:

        crop = center_square(bgr)

        box = None

    crop = resize_face(crop)

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    return rgb, box, detected


# =====================================================
# TENSOR CONVERSION
# =====================================================

def to_tensor(rgb, normalization="imagenet"):

    image = rgb.astype(
        np.float32
    ) / 255.0

    tensor = torch.from_numpy(image)

    tensor = tensor.permute(
        2, 0, 1
    ).contiguous()

    if normalization == "imagenet":

        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32
        ).view(3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32
        ).view(3, 1, 1)

        tensor = (tensor - mean) / std

    elif normalization == "minus1_1":

        tensor = tensor * 2.0 - 1.0

    else:

        raise ValueError(
            f"Unknown normalization: {normalization}"
        )

    return tensor


# =====================================================
# DRAW FACE BOUNDING BOX
# =====================================================

def draw_face_box(frame, box):

    display = frame.copy()

    if box is None:
        return display

    x, y, w, h = map(int, box)

    cv2.rectangle(
        display,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    return display


# =====================================================
# DIFFERENCE HASH
# =====================================================

def dhash_arr(rgb, n=8):

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    gray = cv2.resize(
        gray,
        (n + 1, n),
        interpolation=cv2.INTER_AREA
    ).astype(np.int16)

    bits = (
        gray[:, 1:] > gray[:, :-1]
    ).flatten()

    return int(
        np.packbits(bits).view(">u8")[0]
    )
