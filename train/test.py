"""
test.py
Tes model OpenVINO pakai webcam.

Cara pakai:
    1. Ubah MODEL_PATH ke folder *_openvino_model.
    2. Jalankan:  python test.py
    3. Tekan q untuk keluar.
"""

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"model_openvino_model"   # folder *_openvino_model
CAMERA_INDEX = 0                       # 0 = webcam bawaan, 1/2 = kamera USB
IMGSZ = 416
CONF = 0.5
WINDOW_NAME = "test webcam (q = keluar)"
# =====================================================================


def main():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Model nggak ketemu: {Path(MODEL_PATH).resolve()}")

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"ERROR: Webcam {CAMERA_INDEX} gagal dibuka!\n"
            f"Coba CAMERA_INDEX = 1 atau 2, atau tutup aplikasi lain yang pakai kamera."
        )

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame webcam gagal dibaca.")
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
