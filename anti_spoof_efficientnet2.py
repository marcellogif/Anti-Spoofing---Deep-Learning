import glob
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models

MODEL_GLOB = "models/EfficientNetB0_lr*_best.pth"
CLASS_NAMES = ["Real", "Print", "Digital"]
IMG_SIZE, DROPOUT = 224, 0.3

# ---------- Preprocessing (identik dengan training) ----------
_cascades = [cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
             cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")]
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def detect_face(bgr):
    gray = _clahe.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape
    ms = max(30, int(0.10 * min(h, w)))
    for casc in _cascades:
        for mn in (5, 3):
            faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=mn, minSize=(ms, ms))
            if len(faces):
                return max(faces, key=lambda f: f[2] * f[3])   # wajah terbesar
    return None

def crop_square(img, box, margin_scale=1.6):
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = min(int(round(max(w, h) * margin_scale)), H, W)
    x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), W - side); y0 = min(max(y0, 0), H - side)   # selalu di dalam gambar
    return img[y0:y0 + side, x0:x0 + side]

def preprocess_face(bgr, box):
    crop = crop_square(bgr, box)
    interp = cv2.INTER_AREA if crop.shape[0] > IMG_SIZE else cv2.INTER_LINEAR
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=interp)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

# ---------- Model ----------
def build_model(dropout=DROPOUT, num_classes=3):
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_classes))
    return m

def load_model(path=None, device="cpu"):
    if path is None:
        found = sorted(glob.glob(MODEL_GLOB))
        if not found:
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {MODEL_GLOB}")
        path = found[0]
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = build_model()
    model.load_state_dict(state)
    model.to(device).eval()
    print("Model dimuat:", path)
    return model

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

@torch.no_grad()
def predict_face(model, rgb, device="cpu"):
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return torch.softmax(model(x), 1)[0].cpu().numpy()      # [P(Real), P(Print), P(Digital)]