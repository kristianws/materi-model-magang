"""
nyobain.py
Sama seperti test.py (tes webcam), tapi pakai model .pt.
Lebih lambat dari OpenVINO, cocok buat bandingin saja.

Jalankan:  python nyobain.py
Tekan q untuk keluar.
"""

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"best.pt"   # file .pt (PyTorch)
CAMERA_INDEX = 0
IMGSZ = 416
CONF = 0.5
WINDOW_NAME = "nyobain webcam .pt (q = keluar)"
# =====================================================================


def main():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Model nggak ketemu: {Path(MODEL_PATH).resolve()}")

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"ERROR: Webcam {CAMERA_INDEX} gagal dibuka!")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        hasil = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        gambar = hasil.plot()
        cv2.putText(gambar, f"{infer_ms:.1f} ms | {1000.0 / infer_ms:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, gambar)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
