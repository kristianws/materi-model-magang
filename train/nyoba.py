"""
nyoba.py
Tes model di video pakai TRACKING (ByteTrack).
Tiap objek dapat ID yang tetap antar frame, jadi robot bisa "ngunci" satu target.

Script ini juga menghitung Error X = jarak tengah objek ke tengah frame (pixel).
Angka ini yang nanti dipakai kontroler buat belok ke arah objek:
    Error X negatif -> objek di kiri frame
    Error X positif -> objek di kanan frame
    Error X ~ 0     -> objek tepat di tengah

Cara pakai:
    1. Ubah bagian KONFIGURASI di bawah.
    2. Jalankan:  python nyoba.py
    3. Tekan Esc untuk keluar.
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
TRACKER = "bytetrack.yaml"             # tracker bawaan Ultralytics
WINDOW_NAME = "nyoba tracking (Esc = keluar)"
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

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        tinggi, lebar = frame.shape[:2]
        tengah_x, tengah_y = lebar // 2, tinggi // 2

        t0 = time.perf_counter()
        hasil = model.track(
            frame,
            imgsz=IMGSZ,
            conf=CONF,
            tracker=TRACKER,
            persist=True,
            verbose=False,
        )[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        gambar = hasil.plot()
        kotak = hasil.boxes

        target = None
        if kotak is not None and len(kotak) > 0:
            # Pilih target dengan confidence paling tinggi
            idx = int(kotak.conf.argmax())
            x1, y1, x2, y2 = kotak.xyxy[idx].tolist()
            obj_x = (x1 + x2) / 2.0
            obj_y = (y1 + y2) / 2.0
            track_id = int(kotak.id[idx]) if kotak.id is not None else -1
            target = (obj_x, obj_y, track_id)

        # Titik tengah frame (crosshair)
        cv2.drawMarker(gambar, (tengah_x, tengah_y), (0, 255, 255),
                       cv2.MARKER_CROSS, 24, 2)

        if target is not None:
            obj_x, obj_y, track_id = target
            error_x = obj_x - tengah_x
            error_y = obj_y - tengah_y

            cv2.circle(gambar, (int(obj_x), int(obj_y)), 6, (0, 0, 255), -1)
            cv2.line(gambar, (tengah_x, tengah_y), (int(obj_x), int(obj_y)),
                     (0, 0, 255), 2)

            cv2.putText(gambar, f"ID: {track_id}", (int(obj_x) + 10, int(obj_y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(gambar, f"Error X: {error_x:+.1f} px", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(gambar, f"Error Y: {error_y:+.1f} px", (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(gambar, "Target: tidak ada", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.putText(gambar, f"{infer_ms:.1f} ms | {1000.0 / infer_ms:.1f} FPS",
                    (10, tinggi - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, gambar)
        if cv2.waitKey(1) & 0xFF == 27:   # Esc
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
