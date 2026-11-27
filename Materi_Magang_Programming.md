# Materi Magang Programming: Training Model YOLO26
### Dari ambil foto sampai model siap dipakai di NUC

Tutorial ini ngejelasin alur lengkap bikin model deteksi objek sendiri:

```
Ambil foto/video  →  Roboflow (upload + labeling + preprocessing + augmentation)
        →  Download dataset (.zip)  →  Upload ke Google Drive  →  Training di Google Colab
        →  Evaluasi  →  Export OpenVINO  →  Tes di video (Colab / laptop)  →  Pasang di NUC
```

Yang dipakai:
- **`YOLO26_train-detect.ipynb`** (folder `yolo26-colab`): training + export di Colab.
- Script di folder **`Documents\train`**: export `.pt` → OpenVINO dan tes model di video/webcam (Bagian 8).
- Folder Google Drive **`RoboBoat-YOLO26`**: dataset, hasil training, dan video tes (Bagian 4).

---

## 0. Yang perlu disiapin

- Akun **Roboflow** (gratis, login pakai Google juga bisa): https://roboflow.com
- Akun **Google** (buat Google Drive dan Google Colab)
- File notebook `YOLO26_train-detect.ipynb`
- Kamera/HP buat ambil gambar. Paling bagus pakai **kamera yang nanti dipakai di robot**, biar karakter gambarnya sama.
- Buat tes di laptop: Python + `pip install ultralytics openvino opencv-python`

---

## 1. Konsep dasar (baca dulu sebelum mulai)

Bagian ini ngejelasin istilah-istilah yang muncul di seluruh alur. Urutannya ngikutin urutan kerja.

### 1.1 Dataset
Kumpulan gambar + **label** (jawaban yang benar). Model belajar dengan nyocokin tebakannya ke label. Kalau labelnya salah atau datanya nggak mirip kondisi lapangan, modelnya juga bakal salah. Prinsipnya: *garbage in, garbage out*.

### 1.2 Labeling (anotasi)
Proses ngasih tahu model "objek apa ada di mana" di tiap gambar. Untuk **object detection**, caranya gambar **bounding box** (kotak) di sekeliling objek lalu kasih nama kelasnya.

- **Kelas (class)**: jenis objek, misal `red_flare`, `gate`, `drum_blue`. Tiap kelas dapat nomor (`id`) mulai dari 0.
- Hasil labeling disimpan sebagai file `.txt` per gambar (format YOLO, lihat Bagian 3).
- Kesalahan labeling (kotak longgar, objek kelewat, nama kelas beda-beda) langsung nurunin akurasi. Ini sumber masalah paling sering.

### 1.3 Split train / valid / test
Dataset dibagi tiga supaya kita bisa ngukur model secara jujur:
- **Train**: yang dipelajari model.
- **Valid**: dicek tiap epoch, buat milih `best.pt` dan ngedeteksi overfitting. Model nggak belajar dari sini.
- **Test**: ujian terakhir, nggak dilihat sama sekali selama training.

Kalau gambar yang hampir kembar (frame video berurutan) masuk ke train *dan* valid, nilai valid jadi kelihatan bagus padahal modelnya cuma hafal. Makanya frame video diambil jarang-jarang (1–2 fps).

### 1.4 Preprocessing
Pengolahan yang diterapkan ke **semua** gambar (train, valid, test) **sebelum** training, supaya formatnya seragam. Preprocessing **nggak nambah jumlah gambar**.

| Preprocessing | Fungsinya | Rekomendasi |
|---|---|---|
| **Auto-Orient** | Muter gambar sesuai data EXIF HP, biar nggak miring/kebalik | **Selalu nyalain** |
| **Resize** | Nyamain ukuran gambar | Boleh skip, ukuran diatur `IMGSZ` waktu training |
| **Grayscale** | Ubah jadi hitam putih | **Jangan** kalau warna nentuin kelas (merah vs hijau) |
| **Contrast / Histogram Equalization** | Naikin kontras | Hati-hati: kalau dipakai di training, **harus dipakai juga di robot** |

Aturan penting: **preprocessing apa pun yang dipakai waktu training harus dilakuin juga waktu inference di robot.** Kalau training pakai grayscale tapi kamera robot kirim gambar berwarna, model bakal ngaco.

### 1.5 Augmentation
Bikin variasi **baru** dari gambar train (diputar, dicerahin, di-blur, dll.) supaya model kebal sama kondisi yang berubah-ubah. Augmentation **cuma diterapkan ke data train**, bukan ke valid/test.

Ada dua tempat augmentation:

| | Roboflow (offline) | Ultralytics (online, otomatis waktu training) |
|---|---|---|
| Kapan | Waktu generate version, gambarnya beneran digandain (2x/3x) | Tiap epoch, gambar diubah acak di memori |
| Contoh | Flip, Brightness, Blur, Noise, Rotation, Crop | `mosaic`, `fliplr`, `hsv_h/s/v`, `scale`, `translate` (default udah nyala) |
| Catatan | Dataset jadi lebih besar | Nggak perlu disetting kalau default udah cocok |

Augmentation yang **aman** dan berguna:
- **Brightness / Exposure ±15–25%**: buat variasi cahaya.
- **Blur kecil (≤1.5 px)**: gerak kamera, air keruh.
- **Noise kecil (≤2–3%)**: sensor kamera.
- **Flip horizontal**: kalau objeknya simetris kiri-kanan.

Augmentation yang **bisa ngerusak makna**:
- **Hue / Grayscale** kalau warna itu kelasnya (flare merah vs kuning, pole merah vs hijau).
- **Flip vertical / rotasi besar** kalau objek di dunia nyata nggak pernah kebalik.
- **Crop terlalu agresif** yang bikin objek kepotong habis.

Aturan praktis: augmentation harus **meniru kondisi yang memang mungkin terjadi di lapangan**. Kalau kondisinya nggak mungkin terjadi, jangan dipakai.

### 1.6 Training
Model mulai dari bobot yang sudah pintar (**pretrained**, misal `yolo26n.pt` yang dilatih di dataset COCO), lalu disesuaikan ke dataset kita. Ini disebut **transfer learning**, makanya cukup ratusan gambar, bukan jutaan.

| Istilah | Artinya |
|---|---|
| **Epoch** | Satu putaran model ngelihat seluruh data train |
| **Batch** | Jumlah gambar yang diproses sekaligus per langkah |
| **IMGSZ** | Ukuran gambar input ke model. Makin besar makin detail tapi makin berat |
| **Loss** | Seberapa jauh tebakan model dari label. Harus turun |
| **Early stopping (`PATIENCE`)** | Berhenti otomatis kalau nilai valid nggak membaik lagi |
| **`best.pt`** | Bobot dengan nilai valid terbaik. Ini yang dipakai |

### 1.7 Overfitting dan underfitting
- **Overfitting**: model hafal data train tapi jelek di data baru. Tandanya loss train turun terus, tapi loss valid naik. Solusinya tambah data yang lebih variatif, tambah augmentation, atau stop lebih awal.
- **Underfitting**: model belum belajar cukup. Tandanya loss train dan valid sama-sama masih tinggi. Solusinya training lebih lama, model lebih besar (`n` → `s`), atau cek labelnya.

### 1.8 Evaluasi
Ngukur model pakai data valid/test (Precision, Recall, mAP, confusion matrix). Detail di Section 7 Bagian 6.

### 1.9 Inference, confidence, dan NMS
- **Inference**: pakai model buat nebak gambar baru (di robot atau di video tes).
- **Confidence (`conf`)**: seberapa yakin model sama satu deteksi (0–1). Deteksi di bawah `conf` dibuang.
- **NMS (Non-Maximum Suppression)**: kalau ada banyak kotak numpuk di objek yang sama, disisain satu yang paling yakin. Ultralytics udah ngelakuin ini otomatis.

### 1.10 Export dan quantization
Model `.pt` itu format PyTorch, berat buat CPU. Buat NUC (Intel), model dikonversi ke **OpenVINO** biar lebih cepat. Waktu export bisa sekalian **quantization**, yaitu angka bobot diperkecil presisinya:
- **FP32**: presisi penuh, paling berat.
- **FP16**: setengah presisi, akurasi hampir sama.
- **INT8**: angka bulat 8-bit, paling cepat. Butuh **data kalibrasi** (gambar contoh dari dataset) supaya akurasinya nggak jatuh.

### 1.11 Tracking
Detection cuma bilang "ada objek di frame ini". **Tracking** (misal ByteTrack) ngasih **ID** yang sama ke objek yang sama dari frame ke frame, jadi robot bisa ngunci satu target. Contohnya di `nyoba.py` (Bagian 8.4).

---

## 2. Pengambilan gambar (dataset)

Model cuma sebagus datanya. Bagian ini yang paling nentuin hasil.

**Tips ambil gambar:**

1. **Variasi jarak**: dekat, sedang, jauh. Objek yang kecil di gambar juga harus ada.
2. **Variasi sudut**: depan, samping, serong, agak dari atas.
3. **Variasi cahaya**: pagi, siang terik, mendung, sore, backlight / silau.
4. **Variasi background**: jangan semua di tempat yang sama.
5. **Kondisi "jelek" juga diambil**: objek kepotong di pinggir frame, ketutup sebagian, agak blur karena gerak. Kondisi lapangan nggak selalu bagus.
6. **Gambar tanpa objek (background/negatif)**: masukin sedikit (±5–10%) gambar yang nggak ada objek targetnya, biar model nggak asal nebak.
7. **Seimbangin jumlah per kelas**: kalau ada `red_pole` dan `green_pole`, jumlahnya usahain mirip.

**Pakai video?** Boleh dan lebih cepat. Rekam video sambil jalan/muter-muter, nanti di Roboflow video bisa dipecah jadi frame (atur frame rate-nya rendah, misal 1–2 frame/detik, biar gambarnya nggak kembar semua).

**Pisahin video buat training dan video buat tes.** Video yang dipakai buat ngetes model (Bagian 7) jangan ikut dipecah jadi dataset, biar hasil tesnya jujur.

**Berapa banyak?** Sebagai patokan awal: **±300–500 gambar per kelas**. Contoh dataset pole yang udah ada: ±525 gambar untuk 2 kelas, dan itu udah jalan. Lebih banyak dan lebih variatif = lebih bagus.

---

## 3. Upload, labeling, preprocessing, augmentation di Roboflow

### 3.1 Bikin project
1. Login Roboflow → **Create New Project**.
2. Project type: **Object Detection**.
3. Isi nama project (misal `pole`, `docking`, `flare`) dan nama objek yang dianotasi.

### 3.2 Upload gambar
1. Masuk tab **Upload** → drag & drop foto atau video.
2. Kalau video, pilih frame rate sampling-nya, lalu tunggu proses ekstrak frame.
3. Klik **Save and Continue**.

### 3.3 Anotasi (labeling)
1. Masuk tab **Annotate** → buka batch gambar yang tadi diupload.
2. Pilih tool **Bounding Box** (shortcut `B`).
3. Tarik kotak di **setiap** objek target, lalu pilih/ketik nama kelasnya.

**Aturan labeling yang wajib dipatuhi:**

- **Kotak harus pas**: ngepas ke tepi objek, jangan kegedean, jangan kepotong.
- **Semua objek dilabel**: kalau di satu gambar ada 3 pole, labelin ketiganya. Objek yang kelewat bakal "ngajarin" model kalau itu bukan objek.
- **Nama kelas harus konsisten**: huruf kecil semua, pakai underscore. `red_pole` ≠ `Red Pole` ≠ `redpole`. Sepakatin dulu sama tim sebelum mulai.
- Objek yang **kepotong di pinggir** atau **ketutup sebagian** tetap dilabel (kotakin bagian yang kelihatan).
- Gambar yang **nggak ada objeknya** tandain sebagai **Null** (bukan dihapus) supaya jadi data negatif.
- Kalau dikerjain bareng-bareng, bagi batch per orang lewat fitur **Assign** biar nggak dobel.

> Biar cepat: Roboflow punya **Label Assist / Auto Label** yang bisa nebak kotak otomatis. Boleh dipakai, tapi **hasilnya tetap dicek dan dibenerin satu-satu**.

4. Setelah selesai, klik **Add images to Dataset**.

### 3.4 Bagi data (train / valid / test)
Waktu add to dataset, Roboflow nanya pembagian data. Pakai kira-kira:

| Split | Persentase | Fungsinya |
|---|---|---|
| **Train** | ±70–85% | Data yang dipelajari model |
| **Valid** | ±10–20% | Ngecek progres tiap epoch (nentuin `best.pt`) |
| **Test** | ±5–10% | Ujian akhir, nggak pernah dilihat waktu training |

### 3.5 Generate version (preprocessing + augmentation)
Masuk tab **Versions → Create New Version**. Penjelasan konsepnya ada di Bagian 1.4 dan 1.5.

1. **Preprocessing**: cukup **Auto-Orient**. Resize boleh di-skip, nanti ukuran diatur di Colab.
2. **Augmentation** (opsional): misalnya Flip horizontal, Brightness ±15–25%, Blur kecil, Noise kecil. Output **2x atau 3x** udah cukup.
   - Kalau warna penting (merah vs hijau), **jangan** pakai Hue/Grayscale.
   - Ultralytics juga udah ngelakuin augmentation sendiri waktu training, jadi augmentation Roboflow nggak usah berlebihan.
3. Klik **Create**.

### 3.6 Download dataset jadi `data.zip`

1. Di version yang baru dibuat, klik **Download Dataset**.
2. Format: pilih **YOLO26** (atau **YOLOv11/YOLOv8**, formatnya sama: TXT + `data.yaml`).
3. Pilih **Download zip to computer**.
4. Rename file zip-nya jadi `data.zip` (atau nama lain yang jelas, misal `pole_v2.zip`).

**Cek isi zip-nya.** Struktur di dalam zip harus kayak gini (langsung di root, **nggak** di dalam folder lagi):

```
data.zip
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Isi `data.yaml` kurang lebih:

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images
nc: 2
names: ['green_pole', 'red_pole']
```

> Kalau lu sempat ekstrak lalu zip ulang sendiri, **zip isinya, bukan foldernya**. Blok `data.yaml`, `train`, `valid`, `test` → klik kanan → Compress to ZIP. Kalau yang di-zip foldernya, script nggak bakal nemu `data.yaml`.

Arti file label (`.txt`), satu baris = satu objek:
```
<id_kelas> <x_tengah> <y_tengah> <lebar> <tinggi>      ← semua nilai 0–1 (relatif ke ukuran gambar)
```
`id_kelas` ngikutin urutan di `names` (0 = `green_pole`, 1 = `red_pole`).

**Simpan juga hasil ekstrak zip-nya di laptop.** `data.yaml` + folder `train/valid` dibutuhin buat export INT8 di laptop (Bagian 8.1).

---

## 4. Siapin Google Drive dan Colab

### 4.1 Folder Google Drive
Folder ini **udah dibuat** di Drive (`MyDrive/RoboBoat-YOLO26`):
https://drive.google.com/drive/folders/1iiBhvufxPDfwxPf4hmCcSuLjantSbp8I

```
MyDrive/
└── RoboBoat-YOLO26/
    ├── datasets/       ← TARUH data.zip DI SINI
    ├── test_videos/    ← TARUH VIDEO BUAT NGETES MODEL DI SINI
    │   └── hasil/      (dibuat otomatis, video hasil deteksi)
    ├── configs/        (dibuat otomatis, isi data.yaml hasil olahan)
    └── runs/detect/    (dibuat otomatis, hasil training)
```

- `datasets/`: https://drive.google.com/drive/folders/1Ae7mu70oWktYEUpyckUvCLZFQwYNTRZA
- `test_videos/`: https://drive.google.com/drive/folders/1qlJOKB2KjnbHycD4Dsvbc6y6KrzUUAhm (baru ada `boxbiru.mp4`)

Video tes yang ada di laptop (`Documents\train`), bisa di-drag ke `test_videos/` lewat browser:

| Video | Durasi | Ukuran | Isi |
|---|---|---|---|
| `boxbiru.mp4` | 20 s | 6 MB | sudah di Drive |
| `tes_benda.mp4` | 47 s | 39 MB | 3 benda |
| `MODEL BOX.mp4` | 74 s | 71 MB | box |
| `DOCK LOMBA.mp4` | 124 s | 118 MB | docking |
| `RIVER LOMBA.mp4` | 122 s | 117 MB | river |
| `3_benda.mp4` | 243 s | 199 MB | 3 benda |
| `lastbox.mp4` / `lastdock.mp4` | 57 s / 22 s | 61 / 24 MB | box / dock |

Kalau ada video tes baru (misal rekaman kolam buat SAUVC), taruh di folder yang sama. Kasih nama yang jelas: `<objek>_<lokasi>_<tanggal>.mp4`, misal `flare_kolam_20261205.mp4`.

### 4.2 Buka notebook di Colab
1. Buka https://colab.research.google.com → **File → Upload notebook** → pilih `YOLO26_train-detect.ipynb`.
2. **Wajib pakai GPU**: menu **Runtime → Change runtime type → T4 GPU** → Save.

### 4.3 Taruh dataset di Drive
Upload `data.zip` ke `MyDrive/RoboBoat-YOLO26/datasets/`. Kalau foldernya kehapus, cell **Section 2** di notebook bakal bikin ulang.

---

## 5. Jalanin notebook, cell per cell

Jalanin berurutan dari atas (klik ▶ di tiap cell, atau `Shift + Enter`).

### Section 1: Setup lingkungan
Install Ultralytics, OpenVINO, NNCF. Cek output-nya: **`CUDA Tersedia : True`**. Kalau `False`, berarti lupa ganti runtime ke GPU (balik ke langkah 4.2).

### Section 2: Mount Google Drive
Bakal muncul popup minta izin akses Drive → **Allow** pakai akun yang nyimpen dataset.

### Section 3: Konfigurasi misi dan dataset
Ini bagian yang **harus lu isi** di form sebelah kanan cell:

| Parameter | Isi | Keterangan |
|---|---|---|
| `MISSION_NAME` | `pole` / `docking` / `avoid_speed` / `supply` / `custom` | Nama misi |
| `DATASET_FILENAME` | `data.zip` | **Nama persis** file zip di folder `datasets/` |
| `VERSION_TAG` | misal `v1`, `v2`, `dataset_baru` | **Ganti tiap dataset baru**, biar hasil lama nggak ketimpa |
| `USE_LOCAL_CACHE` | ✅ (centang) | Ekstrak ke disk Colab, training jadi jauh lebih cepat |

Nama eksperimen jadi `MISSION_NAME_VERSION_TAG` (misal `pole_v2`).

Cek output-nya:
- `Mengekstrak ... Ekstraksi selesai.`
- `Kelas terdeteksi: ['green_pole', 'red_pole']` → **pastikan kelasnya bener**.

> Kalau muncul `[PERINGATAN] File ... tidak ditemukan`: nama file di `DATASET_FILENAME` beda sama yang di Drive, atau zip-nya belum ke-upload ke folder `datasets/`.

### Section 4: Logger (opsional)
Biarin `TensorBoard`. Nanti muncul dashboard grafik loss dan mAP yang update selama training.

### Section 5: Training
Parameter-nya:

| Parameter | Default | Penjelasan |
|---|---|---|
| `MODEL_VARIANT` | `yolo26n.pt` | `n` = nano (paling ringan, cocok buat NUC), `s` = small (lebih akurat, lebih berat), `m` = medium |
| `EPOCHS` | `300` | Berapa kali model lihat seluruh dataset |
| `PATIENCE` | `50` | Kalau 50 epoch berturut-turut nggak ada peningkatan, training berhenti sendiri (early stopping) |
| `IMGSZ` | `384,640` | Ukuran input (tinggi, lebar). Samain sama yang dipakai di robot |
| `BATCH` | `16` | Jumlah gambar per langkah. Kalau error **CUDA out of memory**, turunin ke `8` |
| `SAVE_PERIOD` | `10` | Simpan checkpoint tiap 10 epoch |

Klik ▶ dan tunggu. Bisa makan waktu dari puluhan menit sampai beberapa jam, tergantung jumlah data.

Hasil disimpan **langsung ke Drive**, jadi aman walaupun Colab putus:
```
MyDrive/RoboBoat-YOLO26/runs/detect/<EXPERIMENT_NAME>/weights/
├── best.pt   ← model terbaik (ini yang dipakai)
└── last.pt   ← checkpoint epoch terakhir
```

### Section 6: Resume (kalau Colab putus)
Colab gratis bisa disconnect kalau kelamaan atau idle. Kalau kejadian:
1. Sambung lagi, jalanin ulang **Section 1, 2, 3** dengan isian yang **sama persis**.
2. **Skip Section 5**, langsung jalanin **Section 6**. Training lanjut dari `last.pt`.

> Tips biar nggak putus: tab Colab jangan ditutup, dan sesekali dicek.

### Section 7: Validasi dan evaluasi
Ngetes `best.pt` ke data valid dan nampilin grafik. Yang perlu dilihat:

| Metrik | Artinya | Patokan kasar |
|---|---|---|
| **Precision (P)** | Dari yang ditebak objek, berapa persen yang bener | makin tinggi makin jarang salah deteksi |
| **Recall (R)** | Dari semua objek asli, berapa persen yang ketemu | makin tinggi makin jarang kelewat |
| **mAP50** | Akurasi umum deteksi | > 0.8 udah bagus |
| **mAP50-95** | Akurasi + seberapa pas kotaknya | > 0.5 udah lumayan |

Grafik yang ditampilin:
- **`results.png`**: grafik loss harus **turun**, mAP harus **naik lalu stabil**. Kalau loss valid naik terus sementara loss train turun, itu tanda **overfitting** (data kurang variatif).
- **`confusion_matrix.png`**: lihat kelas mana yang sering ketuker (misal merah dikira hijau) atau sering dianggap background.
- **`val_batch0_pred.jpg`**: contoh hasil prediksi di gambar valid.

### Section 8: Tes deteksi visual
Ganti `TEST_IMAGE_SOURCE` pakai **gambar lu sendiri** (bawaannya gambar bus contoh dari Ultralytics). Caranya: upload gambar ke Drive, lalu isi path-nya, misal `/content/drive/MyDrive/RoboBoat-YOLO26/test.jpg`.
`CONF_THRESHOLD` = batas keyakinan minimal. Kalau banyak deteksi palsu, naikin. Kalau banyak yang kelewat, turunin.

Buat tes pakai **video**, lihat Bagian 7.

### Section 9: Export ke OpenVINO (buat NUC)
NUC pakai prosesor Intel, jadi model dikonversi ke **OpenVINO** biar jalannya kencang.

| `PRECISION` | Kapan dipakai |
|---|---|
| **INT8** | Paling ringan dan cepat (CPU/NPU/iGPU). Butuh data kalibrasi (otomatis ambil dari dataset). Akurasi bisa turun sedikit |
| **FP16** | Rekomendasi buat Intel Arc iGPU. Akurasi hampir sama dengan aslinya |
| **FP32** | Format dasar, paling berat |

`EXPORT_IMGSZ` **harus sama** dengan `IMGSZ` waktu training (`384,640`).
Cell berikutnya otomatis ngetes model OpenVINO hasil export. Pastikan muncul `Inferensi runtime OpenVINO berhasil dijalankan`.

Export juga bisa dilakuin di laptop dari `best.pt`, lihat Bagian 8.1.

### Section 10: Download model
Model OpenVINO di-zip dan otomatis ke-download, misal `pole_v2_best_openvino_model.zip`. Isinya:
```
best.xml   ← struktur model
best.bin   ← bobot model
metadata.yaml
```
File ini yang dipindah ke NUC dan dipanggil sama program deteksi di robot. **Ketiga file harus satu folder**, jangan dipisah.

---

## 6. Evaluasi singkat: nilai bagus belum tentu jalan di lapangan

mAP dihitung dari data valid, yang biasanya mirip data train. Sebelum dipasang di robot, model **wajib dites di video yang nggak ikut training** (Bagian 7 dan 8). Yang dicek:
- Objek kedeteksi di semua jarak/sudut yang ada di video?
- Ada deteksi palsu di background (pantulan, dinding kolam, orang)?
- Kelasnya ketuker nggak?
- Kotaknya stabil atau kedip-kedip antar frame?

---

## 7. Tes model di video dari Google Drive (di Colab)

Pakai ini kalau mau ngetes `best.pt` langsung habis training, tanpa download apa-apa. Colab nggak bisa nampilin jendela video, jadi hasilnya **disimpan jadi video baru** di Drive.

1. Pastikan videonya udah ada di `MyDrive/RoboBoat-YOLO26/test_videos/`.
2. Tambah cell baru di notebook (setelah Section 2 udah jalan), paste kode ini, ganti `MODEL_PATH` dan `VIDEO_NAME`:

```python
import time, cv2
from pathlib import Path
from ultralytics import YOLO

ROOT = "/content/drive/MyDrive/RoboBoat-YOLO26"
MODEL_PATH = f"{ROOT}/runs/detect/pole_v2/weights/best.pt"   # atau folder *_openvino_model
VIDEO_NAME = "boxbiru.mp4"                                   # nama file di test_videos/
IMGSZ = 416      # samain dengan IMGSZ waktu training
CONF = 0.5

VIDEO_PATH = f"{ROOT}/test_videos/{VIDEO_NAME}"
OUTPUT_PATH = f"{ROOT}/test_videos/hasil/{Path(VIDEO_NAME).stem}_deteksi.mp4"

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), f"Video gagal dibuka: {VIDEO_PATH}"

fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (w, h))

times, n_detect = [], 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    t0 = time.perf_counter()
    r = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    times.append(time.perf_counter() - t0)
    n_detect += len(r.boxes) > 0
    out.write(r.plot())

cap.release(); out.release()
ms = sorted(t * 1000 for t in times[10:] or times)   # 10 frame awal = warm-up, nggak dihitung
print(f"Frame: {len(times)} | frame ada deteksi: {n_detect} ({100*n_detect/len(times):.0f}%)")
print(f"Inference rata-rata {sum(ms)/len(ms):.1f} ms, median {ms[len(ms)//2]:.1f} ms")
print(f"Hasil: {OUTPUT_PATH}")
```

3. Buka `test_videos/hasil/` di Drive, download videonya, tonton (VLC kalau browser nggak bisa muter).

> Kecepatan di Colab (GPU T4) **nggak sama** dengan di NUC. Buat ngukur FPS yang beneran, tes di laptop/NUC pakai model OpenVINO (Bagian 8.2).
> Kode ini udah dites lokal: `boxlomba_openvino_model` di `boxbiru.mp4` → 600 frame, ±7 ms/frame di CPU laptop.

---

## 8. Script lokal di folder `Documents\train`

Semua script dijalanin dari folder `train` (buka terminal di situ, lalu `python <nama_script>.py`). Model `.pt` dan folder `*_openvino_model` juga ditaruh di folder ini.

| Script | Fungsi |
|---|---|
| `train.py` | Export `.pt` → OpenVINO **FP32** |
| `train_int8.py` | Export `.pt` → OpenVINO **INT8** |
| `train_16.py` | Namanya "16" tapi isinya **INT8** juga (lihat catatan 8.1) |
| `video.py` | Tes model di file video, tampil FPS + waktu inference |
| `testing_inference.py` | Sama kayak `video.py` + warm-up + ringkasan benchmark di akhir |
| `test.py` / `nyobain.py` | Tes model pakai webcam |
| `nyoba.py` | Tes video pakai **tracking ByteTrack** + error posisi target ke tengah frame |

> Nama `train*.py` cuma nama file. Script-script ini **nggak melatih** model, cuma **export**. Training tetap di Colab.

### 8.1 Export `.pt` → OpenVINO

Download `best.pt` dari Drive (`runs/detect/<EXPERIMENT_NAME>/weights/best.pt`), rename biar jelas (misal `flare_v1.pt`), taruh di folder `train`.

**FP32** (`train.py`), ganti nama modelnya:
```python
from ultralytics import YOLO

model = YOLO("flare_v1.pt")
model.export(format="openvino")
```

**INT8** (`train_int8.py`):
```python
from ultralytics import YOLO

model = YOLO("flare_v1.pt")
model.export(
    format="openvino",
    int8=True,
    data="data.yaml"      # data.yaml dari dataset yang dipakai training
)
```

**FP16** (belum ada script-nya, cukup ganti `int8=True` jadi `half=True`, `data` nggak perlu):
```python
model.export(format="openvino", half=True)
```

Hasilnya folder **`flare_v1_openvino_model/`** (untuk INT8: `flare_v1_int8_openvino_model/`) berisi `.xml`, `.bin`, `metadata.yaml`.

Catatan penting:
- **INT8 butuh dataset.** `data="data.yaml"` artinya file `data.yaml` harus ada di folder `train` (atau tulis path lengkapnya), dan folder gambar yang ditunjuk di dalamnya juga harus ada. Pakai hasil ekstrak `data.zip` dari Bagian 3.6. Kalau nggak ketemu, export gagal.
- **`train_16.py` itu INT8, bukan FP16.** Isinya `int8=True` dan path model-nya hardcode ke `train_2\brbgboxv5nu.pt`. Kalau mau FP16, pakai `half=True`.
- **Ukuran gambar ikut model.** Kalau `imgsz` nggak ditulis, export pakai ukuran waktu training (cek `imgsz` di `metadata.yaml`). Model-model di folder ini rata-rata `416`. Kalau mau beda, tulis `imgsz=416` (atau `imgsz=[384, 640]`) di `export()`.
- Kalau model mau dipindah ke NUC, **zip foldernya** (`*_openvino_model.zip`), jangan cuma file `.xml`-nya.

### 8.2 Tes di video: `testing_inference.py` (rekomendasi)

Ubah bagian konfigurasi di atas file:
```python
MODEL_PATH = r"C:\Users\Nararya FH\OneDrive\Documents\train\flare_v1_openvino_model"
VIDEO_PATH = r"C:\Users\Nararya FH\OneDrive\Documents\train\tes_benda.mp4"

IMGSZ = 416        # samain dengan imgsz di metadata.yaml model
CONF = 0.8         # batas confidence; turunin (0.25–0.5) kalau banyak yang kelewat
CPU_LIMIT = 1      # 1 = tanpa batas; 0.5 = simulasi CPU dipakai separuh
WARMUP_FRAMES = 20 # frame awal buat "manasin" model, nggak dihitung
```

Jalanin: `python testing_inference.py`. Jendela video muncul dengan FPS, waktu inference, dan nomor frame. Tekan **`q`** buat berhenti. Di akhir keluar ringkasan:
```
Average inference  : ... ms
Median inference   : ... ms
Minimum / Maximum  : ... ms
Inference FPS      : ... FPS
```
Pakai **median** buat bandingin model, karena nggak kepengaruh frame yang lambat sesekali.

`video.py` versi sederhananya (tanpa warm-up dan ringkasan). Konfigurasinya sama.

**Video dari Google Drive:** download dulu dari `MyDrive/RoboBoat-YOLO26/test_videos/` ke folder `train`, lalu isi `VIDEO_PATH`. Kalau Google Drive for Desktop terpasang, bisa langsung pakai path drive-nya (misal `G:\My Drive\RoboBoat-YOLO26\test_videos\boxbiru.mp4`).

**Arti angka-angkanya:**
- **Inference (ms)**: waktu model mikir per frame. Makin kecil makin bagus.
- **FPS**: frame per detik = 1000 / inference ms. Buat robot, usahain **≥ 15 FPS** di NUC.
- **`CPU_LIMIT`**: script sengaja tidur sebentar tiap frame buat nyimulasiin CPU yang lagi dipakai node lain (kamera, kontrol). `0.5` artinya model cuma kebagian ±50% waktu.

### 8.3 Tes pakai webcam: `test.py`
```python
model = YOLO("3bendariset_openvino_model")   # ganti ke model lu
cap = cv2.VideoCapture(0)                    # 0 = webcam bawaan, 1/2 = kamera USB
```
Tekan **`q`** buat keluar. `nyobain.py` sama, tapi bisa langsung pakai `.pt` (lebih lambat, buat bandingin aja).

### 8.4 Tes tracking: `nyoba.py`
Pakai `model.track(..., tracker="bytetrack.yaml", persist=True)`. Tiap objek dapat **ID** yang tetap antar frame. Script ngunci satu target (titik merah) dan nampilin **`Error X`** = jarak tengah objek ke tengah frame dalam pixel. Angka ini yang nanti dipakai kontroler buat belok ke arah objek. Tekan **`Esc`** buat keluar.

### 8.5 Bandingin model
Buat milih model yang dipasang di robot, jalanin `testing_inference.py` di **video yang sama** buat tiap kandidat, lalu catat:

| Model | mAP50 (dari Colab) | Median ms | FPS | Catatan visual (kelewat / deteksi palsu) |
|---|---|---|---|---|
| `flare_v1_openvino_model` (FP32) | | | | |
| `flare_v1_int8_openvino_model` | | | | |

Pilih yang deteksinya masih bener **dan** FPS-nya cukup. Biasanya INT8 nano.

---

## 9. Ringkasan cepat (cheat sheet)

1. Ambil foto/video yang **variatif** (jarak, sudut, cahaya, background). Sisihin beberapa video buat tes.
2. Roboflow: **Create project (Object Detection) → Upload → Annotate (bounding box) → Add to dataset (split train/valid/test) → Generate version (Auto-Orient + augmentation secukupnya)**.
3. **Download Dataset → format YOLO26 → zip** → rename jadi `data.zip`. Simpan juga ekstraknya di laptop.
4. Upload `data.zip` ke `MyDrive/RoboBoat-YOLO26/datasets/`, video tes ke `test_videos/`.
5. Colab: upload notebook → **Runtime T4 GPU**.
6. Jalanin **Section 1 → 2 → 3** (isi `MISSION_NAME`, `DATASET_FILENAME`, `VERSION_TAG` baru).
7. **Section 5** training → tunggu. Putus? Ulang 1–3, lalu **Section 6**.
8. **Section 7–8**: cek mAP, confusion matrix, tes gambar sendiri. **Bagian 7**: tes di video Drive.
9. **Section 9–10** (atau `train.py` / `train_int8.py` di laptop): export OpenVINO.
10. `testing_inference.py`: ukur FPS di laptop/NUC, bandingin model, pilih yang dipasang.

---

## 10. Masalah yang sering muncul

| Masalah | Penyebab | Solusi |
|---|---|---|
| `CUDA Tersedia : False` | Runtime masih CPU | Runtime → Change runtime type → T4 GPU, lalu jalanin ulang dari Section 1 |
| `File ... tidak ditemukan` di Section 3 | Nama zip beda / belum di-upload / salah folder | Cek nama persis di `MyDrive/RoboBoat-YOLO26/datasets/` |
| Kelas yang kebaca salah / kosong | `data.yaml` nggak di root zip | Zip ulang **isinya**, bukan foldernya |
| `CUDA out of memory` | Batch kegedean | Turunin `BATCH` ke 8 atau 4 |
| Hasil lama ketimpa | `VERSION_TAG` sama | Pakai tag baru tiap dataset/percobaan baru |
| mAP rendah | Data kurang banyak/variatif, label nggak rapi | Tambah data, cek ulang label, seimbangin jumlah tiap kelas |
| mAP tinggi tapi jelek di video | Overfitting / frame train-valid kembar / video lapangan beda kondisi | Ambil frame lebih jarang, tambah data dari lokasi asli, tambah augmentation |
| Banyak deteksi palsu di lapangan | Kurang gambar negatif / kondisi lapangan beda | Tambah foto dari lokasi asli + gambar tanpa objek, training ulang |
| Warna ketuker (merah ↔ hijau) | Augmentation Hue/Grayscale nyala | Generate version baru tanpa Hue/Grayscale |
| Colab disconnect | Batas waktu/idle Colab gratis | Resume pakai Section 6 |
| Export INT8 gagal (`data.yaml` not found / dataset kosong) | `data.yaml` atau folder gambarnya nggak ada di laptop | Ekstrak `data.zip` ke folder `train`, atau tulis path lengkap `data.yaml` |
| `ERROR: Video gagal dibuka!` | Path video salah | Cek `VIDEO_PATH`, pakai `r"..."` biar backslash Windows aman |
| Error ukuran input / deteksi aneh di OpenVINO | `IMGSZ` script beda sama `imgsz` waktu export | Samain `IMGSZ` dengan `imgsz` di `metadata.yaml` model |
| FPS di laptop kecil banget | Masih pakai `.pt`, bukan OpenVINO | Export dulu, lalu `MODEL_PATH` ke folder `*_openvino_model` |
| Video hasil Colab nggak bisa diputar di browser | Codec `mp4v` | Download dan buka pakai VLC |
