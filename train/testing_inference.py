"""
testing_inference.py
Tes model YOLO (OpenVINO atau .pt) di file video.
Menampilkan FPS + waktu inference per frame, lalu ringkasan benchmark di akhir.

Cara pakai:
    1. Ubah bagian KONFIGURASI di bawah.
    2. Jalankan dari folder ini:  python testing_inference.py
    3. Tekan q di jendela video untuk berhenti.
"""

import statistics
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"model_openvino_model"   # folder *_openvino_model atau file .pt
VIDEO_PATH = r"video_tes.mp4"          # video yang mau dites
IMGSZ = 416                            # samain dengan imgsz di metadata.yaml
CONF = 0.5                             # batas confidence
IOU = 0.45                             # batas NMS
CPU_LIMIT = 1.0                        # 1.0 = tanpa batas; 0.5 = simulasi CPU 50%
WARMUP_FRAMES = 20                     # frame awal buat "manasin" model
WINDOW_NAME = "testing_inference (q = keluar)"
# =====================================================================


def pastikan_ada(path, label):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{label} nggak ketemu: {p.resolve()}\n"
            f"Cek lagi path-nya (pakai r\"...\" biar backslash Windows aman)."
        )
    return str(p)


def main():
    model_path = pastikan_ada(MODEL_PATH, "Model")
    video_path = pastikan_ada(VIDEO_PATH, "Video")

    print(f"Model : {model_path}")
    print(f"Video : {video_path}")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"ERROR: Video gagal dibuka! {video_path}")

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"FPS video: {fps_video:.1f} | total frame: {total_frame or '?'}")

    waktu = []          # ms, hanya frame setelah warm-up
    frame_ke = 0
    frame_ada_deteksi = 0
    fps_halus = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        hasil = model(frame, imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        ada_deteksi = hasil.boxes is not None and len(hasil.boxes) > 0
        if ada_deteksi:
            frame_ada_deteksi += 1

        fps_sekarang = 1000.0 / infer_ms if infer_ms > 0 else 0.0
        if frame_ke >= WARMUP_FRAMES:
            waktu.append(infer_ms)
            fps_halus = fps_sekarang if fps_halus == 0 else (fps_halus * 0.9 + fps_sekarang * 0.1)
        else:
            fps_halus = fps_sekarang

        gambar = hasil.plot()
        cv2.putText(gambar, f"Inference: {infer_ms:.1f} ms", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(gambar, f"FPS: {fps_halus:.1f}", (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(gambar, f"Frame: {frame_ke + 1}/{total_frame or '?'}", (10, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, gambar)
        frame_ke += 1

        # Simulasi CPU yang cuma kebagian sebagian waktu (misal dipakai node lain)
        if CPU_LIMIT and CPU_LIMIT < 1.0:
            time.sleep(max(0.0, (1.0 / CPU_LIMIT - 1.0) * infer_ms / 1000.0))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if not waktu:
        print("Nggak ada frame yang diproses. Cek video-nya.")
        return

    print("\n================ RINGKASAN BENCHMARK ================")
    print(f"Frame diproses     : {frame_ke}")
    print(f"Frame ada deteksi  : {frame_ada_deteksi} ({100 * frame_ada_deteksi / frame_ke:.0f}%)")
    print(f"Average inference  : {statistics.mean(waktu):.2f} ms")
    print(f"Median inference   : {statistics.median(waktu):.2f} ms")
    print(f"Minimum / Maximum  : {min(waktu):.2f} / {max(waktu):.2f} ms")
    print(f"Inference FPS      : {1000.0 / statistics.median(waktu):.1f} FPS")
    print("=====================================================")


if __name__ == "__main__":
    main()
