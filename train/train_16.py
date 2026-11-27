"""
train_16.py
CATATAN: walaupun namanya "16", isinya INT8 (bukan FP16).

Ini versi lama dari train_int8.py dengan path model yang dulu di-hardcode.
Sekarang path-nya dibuat konfigurasi di atas biar aman dipakai demo.

Kalau mau FP16, ganti int8=True menjadi half=True dan hapus data=...
(lihat train_fp16.py).
"""

from pathlib import Path

import yaml
from ultralytics import YOLO

# ============================ KONFIGURASI ============================
MODEL_PATH = r"brbgboxv5nu.pt"   # model lama yang dulu dipakai
DATA_YAML = r"data.yaml"
IMGSZ = None                     # None = ikut ukuran waktu training
# =====================================================================


def cek_dataset(data_yaml):
    p = Path(data_yaml)
    if not p.exists():
        raise FileNotFoundError(f"data.yaml nggak ketemu: {p.resolve()}")

    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    for split in ("train", "val"):
        nilai = cfg.get(split)
        if not nilai:
            raise ValueError(f"data.yaml nggak punya key '{split}'.")
        folder = (p.parent / nilai).resolve()
        if not folder.exists():
            raise FileNotFoundError(f"Folder '{split}' nggak ketemu: {folder}")

    print(f"Dataset OK. Kelas: {cfg.get('names')}")
    return str(p)


def main():
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model nggak ketemu: {model_path.resolve()}\n"
            f"Ganti MODEL_PATH ke model .pt yang ada di folder ini."
        )

    data_path = cek_dataset(DATA_YAML)
    model = YOLO(str(model_path))

    kwargs = {"format": "openvino", "int8": True, "data": data_path}
    if IMGSZ is not None:
        kwargs["imgsz"] = IMGSZ

    print(f"Export INT8: {model_path.name} -> OpenVINO ...")
    hasil = model.export(**kwargs)
    print(f"Selesai. Folder model OpenVINO: {hasil}")


if __name__ == "__main__":
    main()
