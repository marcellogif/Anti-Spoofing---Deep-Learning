# # realtime_efficientnet.py  (versi lengkap, kamera laptop)
# realtime_efficientnet_hp.py  (kamera HP lewat aplikasi IP Webcam; berbasis versi laptop Anda)
import sys, time, threading, collections, urllib.request
T0 = time.time()
def log(msg): print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)

import numpy as np
import cv2
log("import numpy + cv2 selesai")
from anti_spoof_efficientnet2 import (CLASS_NAMES, load_model, detect_face,
                                      preprocess_face, predict_face)
log("import torch + modul model selesai")

# ---------------- KONFIGURASI ----------------
#SOURCE = "http://10.34.146.216:8080/video"   # alamat di layar IP Webcam + /video (IP bisa berubah)
SOURCE = 0                                   # webcam laptop
if len(sys.argv) > 1:                          # atau: python realtime_efficientnet_hp.py http://192.168.x.x:8080/video
    SOURCE = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

ROTATE = None                # jika gambar HP miring: cv2.ROTATE_90_CLOCKWISE / cv2.ROTATE_90_COUNTERCLOCKWISE / cv2.ROTATE_180
PROC_W, PROC_H = 1280, 720   # batas ukuran frame yang diproses (crop wajah diambil dari frame ini)
DISPLAY_W = 960              # lebar jendela tampilan (hanya untuk dilihat)
UNCERTAIN_T, SMOOTH_N, DETECT_MAX = 0.70, 5, 480
CONNECT_TIMEOUT = 15         # detik menunggu gambar pertama
WIN = "EfficientNet-B0 real-time (HP)"


class MJPEGCapture:
    """Baca stream MJPEG (IP Webcam /video) lewat HTTP; hanya frame TERBARU yang disimpan dan di-decode."""
    def __init__(self, url):
        self.url, self.frame, self.count, self.running = url, None, 0, True
        threading.Thread(target=self._reader, daemon=True).start()
        log(f"menyambung ke {url} ...")

    def _reader(self):
        try:
            stream = urllib.request.urlopen(self.url, timeout=5)
            log("terhubung ke stream HP")
            buf = b""
            while self.running:
                chunk = stream.read(4096)
                if not chunk:
                    break
                buf += chunk

                last = None                                   # simpan hanya JPEG lengkap TERBARU
                while True:
                    a = buf.find(b"\xff\xd8")                 # awal JPEG
                    if a == -1:
                        buf = buf[-2:]
                        break
                    b = buf.find(b"\xff\xd9", a + 2)          # akhir JPEG
                    if b == -1:
                        buf = buf[a:]
                        if len(buf) > 8_000_000:
                            buf = b""
                        break
                    last = buf[a:b + 2]
                    buf = buf[b + 2:]

                if last is not None:
                    img = cv2.imdecode(np.frombuffer(last, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.frame, self.count = img, self.count + 1
        except Exception as e:
            log(f"stream error: {e}")
        self.running = False

    def read(self):
        f = self.frame
        return self.count, (f.copy() if f is not None else None)

    def release(self):
        self.running = False


class CVCapture:
    """Webcam laptop (cadangan, jika SOURCE berupa angka)."""
    def __init__(self, src, width=1280, height=720):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.count = 0
        log(f"kamera dibuka: {self.cap.isOpened()}")
    def read(self):
        ok, f = self.cap.read()
        if ok: self.count += 1
        return self.count, (f if ok else None)
    def release(self):
        self.cap.release()


def open_camera(src):
    return MJPEGCapture(src) if isinstance(src, str) else CVCapture(src)


def fit(frame, max_w=PROC_W, max_h=PROC_H):
    """Kecilkan frame agar muat di kotak max_w x max_h (rasio tetap, tidak pernah diperbesar)."""
    h, w = frame.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else frame


class Inferencer(threading.Thread):
    """Model berjalan di thread sendiri agar video tidak patah."""
    def __init__(self, model):
        super().__init__(daemon=True)
        self.model, self.lock = model, threading.Lock()
        self.crop, self.new, self.probs, self.stamp, self.running = None, False, None, 0, True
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
            p = predict_face(self.model, rgb)
            with self.lock:
                self.probs, self.stamp = p, self.stamp + 1


def main():
    cap = open_camera(SOURCE)
    model = load_model(); log("model dimuat")
    predict_face(model, np.zeros((224, 224, 3), np.uint8)); log("warm-up model selesai")
    inf = Inferencer(model); inf.start()

    hist = collections.deque(maxlen=SMOOTH_N)
    last_stamp, last_crop, last_count = 0, None, -1
    t_start, res_logged = time.time(), False
    wait_img = np.zeros((240, 640, 3), np.uint8)
    cv2.putText(wait_img, "Menunggu gambar dari HP...", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    print("Tombol: s=simpan frame (debug)  q=keluar")

    while True:
        count, frame = cap.read()
        if frame is None:
            if not getattr(cap, "running", True) or time.time() - t_start > CONNECT_TIMEOUT:
                log("Tidak ada gambar dari kamera. Cek: server IP Webcam aktif, satu WiFi, "
                    "alamat IP di layar aplikasi masih sama, URL berakhiran /video")
                break
            cv2.imshow(WIN, wait_img)
            if cv2.waitKey(30) & 0xFF == ord("q"): break
            continue
        if count == last_count:
            if not getattr(cap, "running", True):
                log("Stream terputus."); break
            if cv2.waitKey(5) & 0xFF == ord("q"): break
            continue
        last_count = count

        if ROTATE is not None:
            frame = cv2.rotate(frame, ROTATE)
        frame = fit(frame)
        if not res_logged:
            log(f"frame diproses: {frame.shape[1]}x{frame.shape[0]}"); res_logged = True

        # tampilan diperkecil (ringan); koordinat kotak ikut diskalakan
        ds = min(1.0, DISPLAY_W / frame.shape[1])
        show = cv2.resize(frame, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA) if ds < 1 else frame.copy()

        scale = DETECT_MAX / max(frame.shape[:2]) if max(frame.shape[:2]) > DETECT_MAX else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        box = detect_face(small)
        if box is not None:
            box = (np.array(box) / scale).astype(int)
            last_crop = preprocess_face(frame, box)          # crop dari frame resolusi penuh
            inf.submit(last_crop)
            x, y, w, h = [int(v * ds) for v in box]
            cv2.rectangle(show, (x, y), (x + w, y + h), (255, 200, 0), 2)
        else:
            hist.clear()

        with inf.lock:
            stamp, probs = inf.stamp, inf.probs
        if stamp != last_stamp and probs is not None and box is not None:
            last_stamp = stamp
            hist.append(probs)

        if hist and box is not None:
            p = np.mean(hist, axis=0); k = int(p.argmax())
            label = "UNCERTAIN" if p[k] < UNCERTAIN_T else CLASS_NAMES[k]
            color = (0, 255, 255) if label == "UNCERTAIN" else ((0, 200, 0) if k == 0 else (0, 0, 255))
            cv2.putText(show, f"{label}  {p[k]*100:.0f}%", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(show, f"Real {p[0]*100:.0f}  Print {p[1]*100:.0f}  Digital {p[2]*100:.0f}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.putText(show, "Tidak ada wajah", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

        cv2.imshow(WIN, show)
        if last_crop is not None:
            cv2.imshow("Input model (224x224)", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        elif k == ord("s") and last_crop is not None:
            t = int(time.time())
            cv2.imwrite(f"frame_{t}.png", frame)             # frame mentah (tanpa kotak/teks)
            cv2.imwrite(f"crop_{t}.png", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))
            log(f"disimpan: frame_{t}.png dan crop_{t}.png")

    inf.running = False; cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


# import time, threading, collections
# T0 = time.time()
# def log(msg): print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)

# import numpy as np
# import cv2
# log("import numpy + cv2 selesai")
# from anti_spoof_efficientnet2 import (CLASS_NAMES, load_model, detect_face,
#                                       preprocess_face, predict_face)
# log("import torch + modul model selesai")

# SOURCE = 0          # 0 = webcam laptop (coba 1 jika 0 tidak terbuka)
# CAM_WIDTH, CAM_HEIGHT = 1280, 720
# UNCERTAIN_T, SMOOTH_N, DETECT_MAX = 0.70, 5, 480

# class CVCapture:
#     def __init__(self, src, width=CAM_WIDTH, height=CAM_HEIGHT):
#         self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
#         self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # hapus baris ini jika layar hitam
#         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
#         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
#         self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
#         self.count = 0
#         log(f"kamera dibuka: {self.cap.isOpened()} "
#             f"({int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
#     def read(self):
#         ok, f = self.cap.read()
#         if ok: self.count += 1
#         return self.count, (f if ok else None)
#     def release(self):
#         self.cap.release()

# class Inferencer(threading.Thread):
#     """Model berjalan di thread sendiri agar video tidak patah."""
#     def __init__(self, model):
#         super().__init__(daemon=True)
#         self.model, self.lock = model, threading.Lock()
#         self.crop, self.new, self.probs, self.stamp, self.running = None, False, None, 0, True
#     def submit(self, rgb):
#         with self.lock:
#             self.crop, self.new = rgb, True
#     def run(self):
#         while self.running:
#             with self.lock:
#                 rgb = self.crop if self.new else None
#                 self.new = False
#             if rgb is None:
#                 time.sleep(0.01); continue
#             p = predict_face(self.model, rgb)
#             with self.lock:
#                 self.probs, self.stamp = p, self.stamp + 1

# def main():
#     cap = CVCapture(SOURCE)
#     model = load_model(); log("model dimuat")
#     predict_face(model, np.zeros((224, 224, 3), np.uint8)); log("warm-up model selesai")
#     inf = Inferencer(model); inf.start()

#     hist = collections.deque(maxlen=SMOOTH_N)
#     last_stamp, last_crop, last_count = 0, None, -1
#     wait_img = np.zeros((240, 640, 3), np.uint8)
#     cv2.putText(wait_img, "Menunggu frame kamera...", (20, 130),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
#     print("Tombol: s=simpan frame (debug)  q=keluar")

#     while True:
#         count, frame = cap.read()
#         if frame is None:
#             cv2.imshow("EfficientNet-B0 real-time", wait_img)
#             if cv2.waitKey(30) & 0xFF == ord("q"): break
#             continue
#         if count == last_count:
#             if cv2.waitKey(5) & 0xFF == ord("q"): break
#             continue
#         last_count = count

#         scale = DETECT_MAX / max(frame.shape[:2]) if max(frame.shape[:2]) > DETECT_MAX else 1.0
#         small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
#         box = detect_face(small)
#         if box is not None:
#             box = (np.array(box) / scale).astype(int)
#             last_crop = preprocess_face(frame, box)
#             inf.submit(last_crop)
#             x, y, w, h = box
#             cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)
#         else:
#             hist.clear()

#         with inf.lock:
#             stamp, probs = inf.stamp, inf.probs
#         if stamp != last_stamp and probs is not None and box is not None:
#             last_stamp = stamp
#             hist.append(probs)

#         if hist and box is not None:
#             p = np.mean(hist, axis=0); k = int(p.argmax())
#             label = "UNCERTAIN" if p[k] < UNCERTAIN_T else CLASS_NAMES[k]
#             color = (0, 255, 255) if label == "UNCERTAIN" else ((0, 200, 0) if k == 0 else (0, 0, 255))
#             cv2.putText(frame, f"{label}  {p[k]*100:.0f}%", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
#             cv2.putText(frame, f"Real {p[0]*100:.0f}  Print {p[1]*100:.0f}  Digital {p[2]*100:.0f}",
#                         (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#         else:
#             cv2.putText(frame, "Tidak ada wajah", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

#         cv2.imshow("EfficientNet-B0 real-time", frame)
#         if last_crop is not None:
#             cv2.imshow("Input model (224x224)", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))

#         k = cv2.waitKey(1) & 0xFF
#         if k == ord("q"): break
#         elif k == ord("s") and last_crop is not None:
#             t = int(time.time())
#             cv2.imwrite(f"frame_{t}.png", frame)
#             cv2.imwrite(f"crop_{t}.png", cv2.cvtColor(last_crop, cv2.COLOR_RGB2BGR))

#     inf.running = False; cap.release(); cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()