# realtime_compare.py  -  uji real-time 4 model sekaligus (CPU, Windows)
# pip install torch torchvision opencv-python pandas numpy
import os, glob, time, threading, collections
import urllib.request
import numpy as np
import cv2
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models

# ================== KONFIGURASI ==================
SOURCE = 0   # 0 = webcam laptop, atau URL IP Webcam: "http://192.168.1.10:8080/video"
MODEL_DIR = "models"                                   # folder berisi *_best.pth
MODEL_NAMES = ["CustomCNN", "MobileNetV2", "EfficientNetB0", "ResNet18"]
NORM = {"CustomCNN": "minus1_1", "MobileNetV2": "imagenet",
        "EfficientNetB0": "imagenet", "ResNet18": "imagenet"}
CLASS_NAMES = ["Real", "Print", "Digital"]
IMG_SIZE, DROPOUT, UNCERTAIN_T, SMOOTH_N = 224, 0.3, 0.70, 5
LOG_PATH = "results/realtime_log.csv"
os.makedirs("results", exist_ok=True); os.makedirs("debug", exist_ok=True)

# ================== PREPROCESSING (identik dengan training) ==================
cascades = [cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")]
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def detect_face(bgr):
    gray = clahe.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape
    ms = max(30, int(0.10 * min(h, w)))
    for casc in cascades:
        for mn in (5, 3):
            faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=mn, minSize=(ms, ms))
            if len(faces):
                return max(faces, key=lambda f: f[2] * f[3])
    return None

def crop_square(img, box, margin_scale=1.6):
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = min(int(round(max(w, h) * margin_scale)), H, W)
    x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), W - side); y0 = min(max(y0, 0), H - side)
    return img[y0:y0 + side, x0:x0 + side]

def preprocess_face(bgr, box):
    crop = crop_square(bgr, box)
    interp = cv2.INTER_AREA if crop.shape[0] > IMG_SIZE else cv2.INTER_LINEAR
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=interp)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

IM_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IM_STD = np.array([0.229, 0.224, 0.225], np.float32)

def to_tensor(rgb, norm):
    x = rgb.astype(np.float32) / 255.0
    x = (x - IM_MEAN) / IM_STD if norm == "imagenet" else (x - 0.5) / 0.5
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)

# ================== MODEL (identik dengan notebook) ==================
class CustomCNN(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(256, num_classes))
    def forward(self, x):
        return self.head(self.features(x))

def build_model(name, dropout=0.3, num_classes=3):
    if name == "EfficientNetB0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_classes))
    elif name == "MobileNetV2":
        m = models.mobilenet_v2(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, num_classes))
    elif name == "ResNet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    else:
        m = CustomCNN(num_classes, dropout)
    return m

def load_all_models():
    nets = {}
    for name in MODEL_NAMES:
        found = glob.glob(f"{MODEL_DIR}/{name}_lr*_best.pth")
        if not found:
            print(f"[!] checkpoint {name} tidak ditemukan, dilewati"); continue
        ck = torch.load(found[0], map_location="cpu")
        sd = ck.get("model_state_dict", ck.get("state_dict", ck))
        net = build_model(name, DROPOUT, 3); net.load_state_dict(sd); net.eval()
        nets[name] = net
        print(f"[OK] {name} <- {os.path.basename(found[0])}")
    return nets

# ================== SUMBER KAMERA ==================
class MJPEGCapture:
    def __init__(self, url):
        self.url, self.frame, self.running = url, None, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()
    def _loop(self):
        while self.running:
            try:
                stream, buf = urllib.request.urlopen(self.url, timeout=10), b""
                while self.running:
                    buf += stream.read(4096)
                    a, b = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
                    if a != -1 and b != -1 and b < a:
                        buf = buf[a:]; continue
                    if a != -1 and b > a:
                        img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                        buf = buf[b + 2:]
                        if img is not None:
                            with self.lock: self.frame = img
                    if len(buf) > 2_000_000: buf = buf[-100000:]
            except Exception:
                time.sleep(1)
    def read(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
        return f is not None, f
    def release(self):
        self.running = False

def open_source(src):
    if isinstance(src, str) and src.startswith("http"):
        return MJPEGCapture(src)
    return cv2.VideoCapture(src, cv2.CAP_DSHOW)

# ================== INFERENSI DI THREAD TERPISAH ==================
class Inferencer(threading.Thread):
    def __init__(self, nets):
        super().__init__(daemon=True)
        self.nets, self.lock = nets, threading.Lock()
        self.crop, self.new, self.results, self.stamp, self.running = None, False, {}, 0, True
    def submit(self, rgb):
        with self.lock:
            self.crop, self.new = rgb, True
    def run(self):
        while self.running:
            with self.lock:
                rgb = self.crop if self.new else None
                self.new = False
            if rgb is None:
                time.sleep(0.01); continue
            xs = {"imagenet": to_tensor(rgb, "imagenet"), "minus1_1": to_tensor(rgb, "minus1_1")}
            out = {}
            with torch.no_grad():
                for name, net in self.nets.items():
                    out[name] = torch.softmax(net(xs[NORM[name]]), 1)[0].numpy()
            with self.lock:
                self.results, self.stamp = out, self.stamp + 1

# ================== RINGKASAN HASIL PER KELAS ==================
def summarize_log(path=LOG_PATH):
    if not os.path.exists(path):
        print("Belum ada log."); return
    d = pd.read_csv(path)
    d["benar"] = d["pred"] == d["gt"]
    d["uncertain"] = d["conf"] < UNCERTAIN_T
    t = d.groupby(["gt", "model"]).agg(n=("benar", "size"), akurasi=("benar", "mean"),
                                       uncertain=("uncertain", "mean")).round(3).reset_index()
    print("\n=== RINGKASAN UJI REAL-TIME (akurasi per kelas asli per model) ===")
    print(t.pivot(index="gt", columns="model", values="akurasi"))
    print("\nJumlah frame:\n", t.pivot(index="gt", columns="model", values="n"))
    t.to_csv("results/realtime_summary.csv", index=False)

# ================== MAIN ==================
def main():
    nets = load_all_models()
    if not nets:
        print("Tidak ada model yang dimuat."); return
    inf = Inferencer(nets); inf.start()
    cap = open_source(SOURCE)
    hist = {n: collections.deque(maxlen=SMOOTH_N) for n in nets}
    gt, logging, rows, last_stamp, last_crop = None, False, [], 0, None
    print("Tombol: r=Real  p=Print  d=Digital (label asli)  n=hapus label  SPASI=mulai/stop catat  s=simpan frame  q=keluar")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
            continue
        # deteksi di salinan kecil (cepat), crop dari frame asli
        scale = 480 / max(frame.shape[:2]) if max(frame.shape[:2]) > 480 else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        box = detect_face(small)
        if box is not None:
            box = (np.array(box) / scale).astype(int)
            rgb = preprocess_face(frame, box)
            last_crop = rgb
            inf.submit(rgb)
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)

        with inf.lock:
            stamp, res = inf.stamp, dict(inf.results)
        if stamp != last_stamp and res:
            last_stamp = stamp
            for n, p in res.items():
                hist[n].append(p)
                if logging and gt is not None:
                    rows.append(dict(time=time.time(), gt=gt, model=n, pred=CLASS_NAMES[int(p.argmax())],
                                     conf=float(p.max()), p_real=float(p[0]), p_print=float(p[1]), p_digital=float(p[2])))

        y0 = 25
        for n in nets:
            if hist[n] and box is not None:
                p = np.mean(hist[n], axis=0); k = int(p.argmax())
                label = "UNCERTAIN" if p[k] < UNCERTAIN_T else CLASS_NAMES[k]
                color = (0, 255, 255) if label == "UNCERTAIN" else ((0, 200, 0) if k == 0 else (0, 0, 255))
                text = f"{n}: {label} {p[k]*100:.0f}%  [R{p[0]*100:.0f} P{p[1]*100:.0f} D{p[2]*100:.0f}]"
            else:
                text, color = f"{n}: -", (200, 200, 200)
            cv2.putText(frame, text, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2); y0 += 24
        status = f"GT={gt}  CATAT={'ON' if logging else 'off'}  baris={len(rows)}"
        cv2.putText(frame, status, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Uji real-time 4 model", frame)
        if last_crop is not None:
            cv2.imshow("Input model (224x224)", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        elif k == ord("r"): gt = "Real"
        elif k == ord("p"): gt = "Print"
        elif k == ord("d"): gt = "Digital"
        elif k == ord("n"): gt = None
        elif k == ord(" "): logging = not logging
        elif k == ord("s") and last_crop is not None:
            cv2.imwrite(f"debug/frame_{int(time.time())}.png", frame)
            cv2.imwrite(f"debug/crop_{int(time.time())}.png", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))

    inf.running = False; cap.release(); cv2.destroyAllWindows()
    if rows:
        new = pd.DataFrame(rows)
        if os.path.exists(LOG_PATH):
            new = pd.concat([pd.read_csv(LOG_PATH), new], ignore_index=True)
        new.to_csv(LOG_PATH, index=False)
    summarize_log()

if __name__ == "__main__":
    main()