# Demo Training Model YOLO26

File program yang dibuat berdasarkan `Materi_Magang_Programming.md`.

## Isi folder

```
materi-model/
├── YOLO26_train-detect.ipynb   <- notebook Colab (Section 1-10 + tes video)
├── README_DEMO.md
└── train/                      <- script lokal (Bagian 8 materi)
    ├── train.py                Export .pt -> OpenVINO FP32
    ├── train_int8.py           Export .pt -> OpenVINO INT8 (butuh data.yaml)
    ├── train_fp16.py           Export .pt -> OpenVINO FP16
    ├── train_16.py             Versi lama, isinya INT8 (bukan FP16)
    ├── video.py                Tes model di file video (sederhana)
    ├── testing_inference.py    Tes video + warm-up + ringkasan benchmark
    ├── test.py                 Tes webcam pakai OpenVINO
    ├── nyobain.py              Tes webcam pakai .pt
    ├── nyoba.py                Tes video + tracking ByteTrack + Error X
    ├── data.yaml.example       Contoh data.yaml buat export INT8
    └── requirements.txt
```

## Alur demo

### 1. Training di Colab
1. Buka https://colab.research.google.com -> **File -> Upload notebook** -> pilih `YOLO26_train-detect.ipynb`.
2. **Runtime -> Change runtime type -> T4 GPU**.
3. Upload `data.zip` ke `MyDrive/RoboBoat-YOLO26/datasets/`.
4. Jalankan **Section 1 -> 2 -> 3** (isi `MISSION_NAME`, `DATASET_FILENAME`, `VERSION_TAG`).
5. Jalankan **Section 5** (training). Kalau putus, ulang 1-3 lalu **Section 6**.
6. **Section 7** untuk lihat mAP, confusion matrix, dan contoh prediksi.
7. **Section 8** untuk tes di gambar sendiri.
8. **Section 9** untuk export OpenVINO (pilih INT8 / FP16 / FP32).
9. **Section 10** untuk download model.
10. Cell **Bonus** untuk tes model di video dari Drive.

### 2. Tes di laptop / NUC
Install dependency sekali:

```powershell
cd train
pip install -r requirements.txt
```

Siapkan:
- file model: `best.pt` atau folder `*_openvino_model/`
- video tes: misal `video_tes.mp4`
- (khusus INT8) `data.yaml` + folder `train/valid` dari hasil ekstrak `data.zip`

Lalu edit bagian **KONFIGURASI** di atas script dan jalankan:

```powershell
python testing_inference.py   # ukur FPS + benchmark (rekomendasi)
python video.py               # versi sederhana
python nyoba.py               # tracking ByteTrack + Error X
python test.py                # webcam OpenVINO
python nyobain.py             # webcam .pt
```

Export model dari laptop:

```powershell
python train.py               # FP32
python train_int8.py          # INT8 (butuh data.yaml)
python train_fp16.py          # FP16
```

## Catatan penting

- **`IMGSZ` di script harus sama** dengan `imgsz` di `metadata.yaml` model. Kalau beda, deteksi bisa aneh / error.
- Path Windows sebaiknya pakai `r"..."`, misal `r"C:\Users\...\model_openvino_model"`.
- Folder `*_openvino_model` harus dipindah **utuh** (zip), jangan cuma `.xml`-nya.
- Script `train*.py` **tidak melatih model**, hanya export. Training tetap di Colab.
- `train_16.py` isinya INT8, bukan FP16. Untuk FP16 pakai `train_fp16.py`.
- File model, video, dan dataset **tidak disertakan** di repo ini; isi path-nya sesuai file yang ada.

## Mapping ke materi

| Materi | File |
|---|---|
| Bagian 5 (Section 1-10) | `YOLO26_train-detect.ipynb` |
| Bagian 7 (tes video di Colab) | cell **Bonus** di notebook |
| Bagian 8.1 (export OpenVINO) | `train/train.py`, `train_int8.py`, `train_fp16.py`, `train_16.py` |
| Bagian 8.2 (tes video + benchmark) | `train/testing_inference.py`, `train/video.py` |
| Bagian 8.3 (webcam) | `train/test.py`, `train/nyobain.py` |
| Bagian 8.4 (tracking) | `train/nyoba.py` |
