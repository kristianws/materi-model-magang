"""
train.py
Export model .pt -> OpenVINO FP32.

Jalankan dari folder ini:
    python train.py

Hasil: folder <nama_model>_openvino_model/ berisi .xml, .bin, metadata.yaml
Catatan: script ini TIDAK melatih model, cuma meng-export. Training tetap di Colab.
"""

from pathlib import Path

from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"best.pt"   # ganti ke model lu, misal "flare_v1.pt"
IMGSZ = None              # None = ikut ukuran waktu training; atau 416 / [384, 640]
# =====================================================================


def main():
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model nggak ketemu: {model_path.resolve()}\n"
            f"Taruh file .pt di folder ini, lalu ganti MODEL_PATH."
        )

    model = YOLO(str(model_path))

    kwargs = {"format": "openvino"}
    if IMGSZ is not None:
        kwargs["imgsz"] = IMGSZ

    print(f"Export FP32: {model_path.name} -> OpenVINO ...")
    hasil = model.export(**kwargs)
    print(f"Selesai. Folder model OpenVINO: {hasil}")
    print("Pindahkan SELURUH folder itu (zip) ke NUC, jangan cuma file .xml-nya.")


if __name__ == "__main__":
    main()
