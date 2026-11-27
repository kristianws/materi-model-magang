"""
train_int8.py
Export model .pt -> OpenVINO INT8 (paling ringan, butuh data kalibrasi).

Jalankan dari folder ini:
    python train_int8.py

Syarat: file data.yaml + folder gambar dataset (train/valid) harus ada.
Pakai hasil ekstrak data.zip dari Roboflow (Bagian 3.6 materi).
"""

from pathlib import Path

import yaml
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"best.pt"     # ganti ke model lu, misal "flare_v1.pt"
DATA_YAML = r"data.yaml"    # data.yaml dari dataset yang dipakai training
IMGSZ = None                # None = ikut ukuran waktu training; atau 416 / [384, 640]
# =====================================================================


def cek_dataset(data_yaml):
    """Pastikan data.yaml dan folder split yang ditunjuk benar-benar ada."""
    p = Path(data_yaml)
    if not p.exists():
        raise FileNotFoundError(
            f"data.yaml nggak ketemu: {p.resolve()}\n"
            f"Ekstrak data.zip ke folder ini, atau tulis path lengkapnya."
        )

    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not cfg.get("names"):
        raise ValueError("data.yaml nggak punya key 'names'. Cek isinya.")

    for split in ("train", "val"):
        nilai = cfg.get(split)
        if not nilai:
            raise ValueError(f"data.yaml nggak punya key '{split}'.")
        folder = (p.parent / nilai).resolve()
        if not folder.exists():
            raise FileNotFoundError(
                f"Folder '{split}' nggak ketemu: {folder}\n"
                f"Cek path di {p.name}, atau ekstrak ulang data.zip."
            )

    print(f"Dataset OK. Kelas: {cfg['names']}")
    return str(p)


def main():
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model nggak ketemu: {model_path.resolve()}\n"
            f"Taruh file .pt di folder ini, lalu ganti MODEL_PATH."
        )

    data_path = cek_dataset(DATA_YAML)
    model = YOLO(str(model_path))

    kwargs = {
        "format": "openvino",
        "int8": True,
        "data": data_path,
    }
    if IMGSZ is not None:
        kwargs["imgsz"] = IMGSZ

    print(f"Export INT8: {model_path.name} -> OpenVINO ...")
    hasil = model.export(**kwargs)
    print(f"Selesai. Folder model OpenVINO: {hasil}")
    print("Pindahkan SELURUH folder itu (zip) ke NUC, jangan cuma file .xml-nya.")


if __name__ == "__main__":
    main()
