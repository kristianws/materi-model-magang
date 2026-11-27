"""
video.py
Versi sederhana dari testing_inference.py: tes model di file video,
tampil FPS + waktu inference. Tanpa warm-up dan tanpa ringkasan benchmark.

Cara pakai:
    1. Ubah bagian KONFIGURASI di bawah.
    2. Jalankan:  python video.py
    3. Tekan q untuk berhenti.
"""

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"model_openvino_model"   # folder *_openvino_model atau file .pt
VIDEO_PATH = r"video_tes.mp4"
IMGSZ = 416
CONF = 0.5
WINDOW_NAME = "video (q = keluar)"
# =====================================================================


def main():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"Model nggak ketemu: {Path(MODEL_PATH).resolve()}")
    if not Path(VIDEO_PATH).exists():
        raise FileNotFoundError(f"Video nggak ketemu: {Path(VIDEO_PATH).resolve()}")

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"ERROR: Video gagal dibuka! {VIDEO_PATH}")

    frame_ke = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        hasil = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        gambar = hasil.plot()
        cv2.putText(gambar, f"Inference: {infer_ms:.1f} ms", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(gambar, f"FPS: {1000.0 / infer_ms:.1f}", (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, gambar)
        frame_ke += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai. {frame_ke} frame diproses.")


if __name__ == "__main__":
    main()
