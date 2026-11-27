# 🛡️ SentinelAI: Smart Face Attendance & Mask Compliance Sentinel System
### Sistem Presensi Cerdas & Deteksi Kepatuhan Masker Wajah Berbasis Deep Learning (YOLOv8 + FaceNet)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Enabled%20(RTX%203050)-EE4C2C.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n%20MFD-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![FaceNet](https://img.shields.io/badge/Biometrics-FaceNet%20(512--D)-FF6F00.svg)](https://github.com/timesler/facenet-pytorch)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit%20Enterprise-FF4B4B.svg)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-SQLite%20ACID-003B57.svg)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Production-Ready](https://img.shields.io/badge/Status-Production--Ready%20%26%20Optimized-brightgreen.svg)]()

> **TUGAS BESAR MATA KULIAH DEEP LEARNING (TAHUN AKADEMIK 2026/2027)**  
> **Institusi:** Program Studi S1 Teknik Informatika, Fakultas Ilmu Komputer, Universitas Mercu Buana  
> **Dosen Pengampu:** Muhaimin Hasanudin, S.T, M.Kom  
> **Laporan Lengkap Proyek:** [LAPORAN_PROYEK_MFD_END_TO_END.md](LAPORAN_PROYEK_MFD_END_TO_END.md)

Sistem otomasi presensi biometrik nirsentuh (*touchless biometrics*) dan pengawasan kepatuhan protokol kesehatan secara *real-time*. Sistem ini mengintegrasikan arsitektur deteksi objek **YOLOv8 Nano (Masked Face Detection)** dengan ekstraktor biometrik **FaceNet (InceptionResnetV1)** yang dipercepat menggunakan GPU NVIDIA GeForce RTX 3050 (CUDA FP16 AMP) dan berjalan pada kecepatan **~30,2 FPS (33,1 ms/frame)**.

---

## 🌟 Ringkasan & Alur End-to-End Proyek

Sistem ini memecahkan dua masalah besar sekaligus:
1. **Pencegahan Kepatuhan Semu (*False Compliance*):** Membedakan pemakaian masker yang benar (`masked_face`), tidak memakai masker (`unmasked_face`), dan masker yang melorot di bawah hidung/dagu (`incorrectly_masked_face`).
2. **Presensi Wajah Bermasker Akurat (*Masked Face Recognition*):** Mengidentifikasi personil tanpa perlu melepas masker melalui teknik *Periocular Matching* dan *Rich Multi-Template Gallery* (akurasi meningkat dari **58,4% ke 94,8%**).

```mermaid
flowchart TD
    subgraph DataStage ["1. Rekayasa Data Mentah (Raw Data to YOLO)"]
        Raw["Raw Images (MAFA + WIDER) & VOC XML"] --> Prep["prepare_fmld.py\n(Stratified Split & Normalisasi)"]
        Prep --> Val["check_dataset.py\n(Audit Mutu: 41.933 Citra, 0 Error)"]
    end

    subgraph TrainStage ["2. Pelatihan & Optimasi Deep Learning"]
        Val --> Train["Pelatihan YOLOv8n (30 Epochs, CUDA)\n- Mini-Batch SGD (batch 16, nbs 64)\n- Momentum 0.937 + Warmup 3 Epoch\n- Variable & Adaptive LR (pg0 vs pg1)\n- Weight Decay 0.0005 + Patience 10"]
        Train --> Weights["Model Terbaik: masked_face_yolov8n_best.pt (6.48 MB)"]
        Weights --> Eval["Evaluasi Test Set Resmi (7.152 Citra)\n- mAP@50: 84.3% (Masker Benar: 97.3%)\n- Error Rate Analisis (Confusion Matrix)"]
    end

    subgraph BiometricStage ["3. Engine Biometrik & Tracking Temporal"]
        Weights --> Crop["Square Crop 1:1 + Margin 15%"]
        Crop --> FaceNet["FaceNet InceptionResnetV1 (512-D CUDA FP16)\n- Multi-Template (Cermin, Cahaya, Masker Sintetis)\n- Ambang Batas Adaptif & Ambiguity Guard"]
        FaceNet --> Tracker["Dual-Constraint Tracker (IoU + Biometric Guard)\n+ 7-Frame Majority Voting (Anti-Flicker)"]
    end

    subgraph WebStage ["4. Sistem Web Enterprise Siap Pakai"]
        Tracker --> Web["Streamlit SaaS Dashboard (app.py)\n- Kompresi In-Memory JPEG (<25 KB/frame)\n- SQLite ACID + Cooldown Anti-Spam (5 Menit)\n- Filter Riwayat & Ekspor Laporan CSV"]
    end
```

---

## 🔄 Alur Komprehensif: Dari Raw Data Sampai Hasil Selesai

```text
[Raw Data Mentah]
  ├── Anotasi PASCAL VOC XML (FMLD_annotations)
  └── Citra Mentah MAFA (Masked) & WIDER FACE (Unmasked)
         │
         ▼
[Tahap 1: Data Preprocessing & Engineering (prepare_fmld.py)]
  ├── Unifikasi format citra (.jpg, .png) & normalisasi
  ├── Konversi koordinat absolut (xmin, ymin, xmax, ymax) -> YOLO relatif (x_center, y_center, w, h)
  ├── Filter koordinat rusak / bounding box degenerasi (< 2 piksel)
  └── Stratified Split: Train (31.304), Val (3.477), Test (7.152) = Total 41.933 Citra
         │
         ▼
[Tahap 2: Audit Mutu & Validasi Data (check_dataset.py)]
  ├── Verifikasi 41.933 citra dan 76.118 bounding box anotasi
  ├── Konfirmasi integritas: 0 label hilang, 0 label kosong, 0 cacat format
  └── Pembuatan grafik distribusi kelas (class_distribution.png)
         │
         ▼
[Tahap 3: Pelatihan Model Deep Learning (YOLOv8 Nano MFD)]
  ├── Transfer Learning dari bobot yolov8n.pt selama 30 Epochs pada GPU NVIDIA RTX 3050 (10.409 detik)
  ├── Penerapan Mini-Batch SGD (batch 16, nbs 64), Momentum 0.937, dan Weight Decay 0.0005
  ├── Penjadwalan Variable LR (Linear Warmup 3 epoch -> Linear Decay) & Adaptive LR (pg0 vs pg1)
  └── Penurunan Box Loss (-25.1%), Cls Loss (-58.5%), dan Validasi mAP@50 mencapai 85.35%
         │
         ▼
[Tahap 4: Pengujian & Evaluasi Independen (Test Set FMLD)]
  ├── Evaluasi pada 7.152 citra uji resmi (12.688 bounding box ground-truth)
  ├── Pencapaian: Precision 83.6%, Recall 78.4%, mAP@50 = 84.3% (Masker Benar: 97.3%)
  └── Analisis Error Rate: masked_face (2.7%), unmasked_face (13.7%), incorrectly_masked (30.7%)
         │
         ▼
[Tahap 5: Integrasi Biometrik FaceNet & Pelacakan Temporal]
  ├── Pra-pemrosesan simetris 1:1 (crop_face_square) mencegah distorsi rasio aspek
  ├── Ekstraksi embedding 512-dimensi ternormalisasi L2 menggunakan FaceNet InceptionResnetV1 (Batch FP16)
  ├── Pendaftaran Rich Multi-Template (asli, flip, pencahayaan, masker sintetis 3 warna, periocular)
  └── Pelacakan cerdas Dual-Constraint Tracker + 7-frame rolling majority voting (Akurasi: 58.4% -> 94.8%)
         │
         ▼
[Tahap 6: Deployment Antarmuka Web Enterprise (Streamlit + SQLite)]
  ├── Antarmuka modern bergaya SaaS Studio dengan tema responsif
  ├── Kompresi aliran video in-memory JPEG kualitas 85 (<25 KB per frame, throughput >30 FPS)
  ├── Basis data SQLite ACID (attendance.db) dengan proteksi Anti-Spam Cooldown 5 menit
  └── Ekspor laporan kehadiran instan ke format CSV / Excel via run_app.bat
```

---

## 🧠 Konsep Inti Deep Learning yang Diterapkan

### 1. Mini-Batch Stochastic Gradient Descent (SGD)
* **Konsep:** Pembaruan bobot model dilakukan menggunakan gradien rata-rata dari sekelompok kecil data (*mini-batch*), bukan keseluruhan dataset sekaligus maupun satu sampel tunggal.
* **Penerapan di Proyek:** Menggunakan ukuran batch **`batch = 16`** pada resolusi $640 \times 640$. Ukuran ini memaksimalkan efisiensi komputasi paralel pada Tensor Cores GPU RTX 3050 sekaligus mempertahankan sifat stokastik untuk melompati *saddle points*.
* **Formula Matematis:**
  $$\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{|B|} \sum_{i \in B} \nabla_{\theta} \mathcal{L}(x_i, y_i; \theta_t)$$

### 2. Momentum
* **Konsep:** Menambahkan fraksi vektor pembaruan langkah sebelumnya ke langkah saat ini untuk mengakumulasi kecepatan pada arah gradien yang konsisten dan meredam osilasi pada jurang gradien (*ravines*).
* **Penerapan di Proyek:** Dikonfigurasi dengan nilai **`momentum = 0.937`** dan **`warmup_momentum = 0.8`** (tercatat di `args.yaml`).
* **Formula Matematis:**
  $$v_t = \beta \cdot v_{t-1} + (1 - \beta) \cdot \nabla_{\theta} \mathcal{L}(\theta_t)$$
  $$\theta_{t+1} = \theta_t - \eta \cdot v_t$$

### 3. Variable Learning Rates (Warmup & Linear Decay)
* **Konsep:** Laju pembelajaran (*learning rate*) tidak bersifat statis, melainkan berubah mengikuti jadwal tertentu selama pelatihan berlangsung.
* **Penerapan Nyata di Proyek (Bukti Empiris [results.csv](runs/detect/fmld_v8n_e30b/results.csv)):**
  * **Linear Warmup (Epoch 1 – 3):** Dimulai dari `lr = 0.0099` (Epoch 1) lalu naik secara bertahap ke puncak `lr = 0.0280` (Epoch 3). Mencegah bobot pra-latih rusak akibat gradien awal yang besar.
  * **Dynamic Linear Decay (Epoch 4 – 30):** Menurun secara kontinu dari `0.0270` (Epoch 4) $\rightarrow$ `0.0161` (Epoch 15) $\rightarrow$ `0.0102` (Epoch 21) $\rightarrow$ `0.00129` (Epoch 30). Memungkinkan konvergensi halus pada minimum global.

### 4. Adaptive Learning Rates (Parameter Groups & Layer-Wise Scaling)
* **Konsep:** Mengalokasikan laju pembelajaran yang berbeda secara adaptif untuk jenis parameter atau lapisan jaringan yang berbeda (*layer-wise adaptive learning rate*).
* **Penerapan Nyata di Proyek:** Tercatat pada kolom `lr/pg0` dan `lr/pg1` di `results.csv`:
  * **`lr/pg0` (Bobot Kernel Konvolusi):** Berjalan pada laju belajar penuh (`0.0280` $\rightarrow$ `0.00129`).
  * **`lr/pg1` (Bias & Batch Normalization):** Diadaptasi pada laju lebih konservatif, yakni sepertiganya (`0.0093` $\rightarrow$ `0.00043`) demi menjaga stabilitas normalisasi sebaran data antar layer.

---

## ⚡ Teknik Optimasi yang Diterapkan (Optimization)

### 1. Optimasi Pelatihan (*Training Optimization*)
* **Weight Decay / Regularisasi $L_2$ (`weight_decay = 0.0005`):** Menambahkan penalti kuadrat magnitudo bobot untuk mencegah *overfitting*.
* **Early Stopping (`patience = 10`):** Menghentikan pelatihan jika metrik validasi tidak meningkat dalam 10 epoch berturut-turut.
* **Gradient Accumulation Adaptif (`nbs = 64`):** Mengakumulasi gradien selama 4 langkah maju-mundur ($64 / 16 = 4$) sebelum eksekusi update bobot, menjaga kestabilan estimasi gradien setara batch besar tanpa overload VRAM.
* **Augmentasi Data Dinamis:** Mosaic (4-citra), HSV color jitter, random translation, dan horizontal flip.

### 2. Optimasi Inferensi & Sistem (*Runtime Optimization*)
* **Akselerasi CUDA FP16 AMP (*Automatic Mixed Precision*):** Inferensi tensor float16 memangkas penggunaan VRAM hingga 50% dan melipatgandakan throughput Tensor Cores.
* **Batched Tensor Processing:** Seluruh potongan wajah dalam 1 frame diproses sekaligus dalam 1 batch forward pass GPU `(B, 3, 160, 160)`, bukan berulang dalam loop Python.
* **Kompresi In-Memory JPEG (Kualitas 85):** Aliran video dikompresi langsung di memori RAM, memangkas ukuran payload WebSocket dari ~2.7 MB menjadi hanya **~25 KB/frame**, membuat tampilan web 100% bebas lag.
* **Vectorized Matrix Distance:** Pencocokan biometrik 512-D menggunakan operasi matriks NumPy broadcasting ter-vektorisasi yang mengeksekusi ratusan template galeri dalam waktu <1.5 ms.

---

## 📊 Analisis Error Rate (Eroret / Tingkat Galat)

Evaluasi kuantitatif dilakukan pada **7.152 citra uji resmi (FMLD Test Set)** dengan formula residual:
$$\text{Detection Error Rate} = 1.0 - \text{mAP@50}$$

| Kategori Deteksi | Jumlah GT Box | Precision | Recall | mAP@50 | **Detection Error Rate** | Analisis & Karakteristik Galat |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **masked_face (Masker Benar)** | 4.935 | 93.4% | 91.2% | **97.3%** | **2.7%** | **Sangat Andal & Nyaris Sempurna** |
| **unmasked_face (Tanpa Masker)** | 7.429 | 85.2% | 80.1% | **86.3%** | **13.7%** | Galat minor pada sudut samping ekstrem / bayangan |
| **incorrectly_masked (Masker Salah)** | 324 | 72.1% | 63.8% | **69.3%** | **30.7%** | Dipicu minimnya sampel (2.6%) & ambiguitas visual |
| **KESELURUHAN (ALL)** | **12.688** | **83.6%** | **78.4%** | **84.3%** | **15.7%** | **Performa Menyeluruh Sangat Tinggi & Seimbang** |

### Studi Ablasi (*Ablation Study*) Kinerja Presensi
| Konfigurasi Sistem | Komponen Aktif | Akurasi Presensi | Latensi Frame | Status |
| :---: | :--- | :---: | :---: | :---: |
| **Konfigurasi A (Baseline)** | YOLOv8n + FaceNet Standar (1 template polos) | 58.4% | 48.2 ms | Gagal di Dunia Nyata |
| **Konfigurasi B** | + Rich Multi-Template (5 template) + Periocular Crop | 92.6% | 39.5 ms | Akurat, Kadang Berkedip |
| **Konfigurasi C** | + Dual-Constraint Tracker + 7-Frame Majority Voting | 94.8% | 37.2 ms | Stabil, Bebas Flicker |
| **Konfigurasi D (Final)** | + Kompresi In-Memory JPEG + Batch FP16 AMP | **94.8%** | **33.1 ms (~30.2 FPS)** | **Production Ready** |

---

## 📁 Struktur Direktori Repositori (Clean & Verified)

```text
mfd/
├── attendance_web/                    # 🌐 Aplikasi Web Presensi & Pipeline AI
│   ├── app.py                         # Antarmuka Dashboard Streamlit Modern
│   ├── face_engine.py                 # Core AI Engine (YOLOv8 + FaceNet + Tracker)
│   ├── db_manager.py                  # Database Access Layer SQLite (ACID Compliant)
│   ├── attendance.db                  # Basis Data SQLite (Users & Attendance Logs)
│   ├── check_db.py                    # Skrip Diagnostik Cepat Database via CLI
│   ├── registered_faces/              # Direktori Pasfoto Anggota Terdaftar
│   └── logs_snapshots/                # Tangkapan Layar Otomatis Bukti Presensi
├── paket_hasil/
│   └── masked_face_yolov8n_best.pt    # Bobot Model Terbaik YOLOv8n (6.48 MB)
├── reports/
│   ├── class_distribution.png         # Grafik Visualisasi Distribusi Kelas FMLD
│   ├── diagram_lifecycle.png          # Diagram Siklus Hidup End-to-End
│   ├── diagram_lr_schedule.png        # Grafik Dinamika Learning Rate
│   └── diagram_error_rates.png        # Grafik Perbandingan Error Rate per Kelas
├── demo_in/                           # Sampel Citra Uji untuk Demonstrasi Cepat
├── runs/detect/
│   └── fmld_v8n_e30b/                 # Riwayat Pelatihan 30 Epoch (Loss, results.csv, args.yaml)
├── fmld_yolo/                         # Dataset FMLD Format YOLO (Train, Val, Test)
│   ├── data.yaml                      # Konfigurasi Path dan Daftar Kelas
│   └── dataset_summary.json           # Statistik Pembagian Bounding Box
├── prepare_fmld.py                    # Skrip Konversi PASCAL VOC XML -> YOLO (Stratified)
├── check_dataset.py                   # Skrip Verifikasi Integritas dan Audit Dataset
├── run_app.bat                        # 🚀 Peluncur 1-Klik Aplikasi Web (Windows Batch)
├── requirements.txt                   # Daftar Dependensi Pustaka Python Resmi
├── LAPORAN_PROYEK_MFD_END_TO_END.md   # Laporan Akademik Komprehensif Proyek (8 Bab Lengkap)
└── README.md                          # Dokumentasi Utama Repositori
```

---

## 🚀 Panduan Memulai Cepat (Quickstart)

### 1. Instalasi Lingkungan & Dependensi
Pastikan Python 3.10+ sudah terpasang. Buka terminal atau Command Prompt pada folder proyek, lalu jalankan:

```bash
# 1. Instalasi dependensi resmi proyek
pip install -r requirements.txt

# 2. (Opsional/Direkomendasikan) Instal PyTorch dengan akselerasi NVIDIA CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Menjalankan Aplikasi Web Presensi (Cara Termudah)
Cukup **klik dua kali (*double click*)** berkas peluncur otomatis:
👉 **[`run_app.bat`](run_app.bat)**

Atau melalui terminal:
```bash
python -m streamlit run attendance_web/app.py --server.port=8501
```
Browser web Anda akan terbuka secara otomatis menuju alamat:  
🌐 **`http://localhost:8501`**

---

## 👥 Tim Peneliti & Pengembang (Tugas Besar Deep Learning)

Proyek ini dirancang dan dikembangkan secara kolaboratif oleh Mahasiswa Program Studi S1 Teknik Informatika, Fakultas Ilmu Komputer, Universitas Mercu Buana:

* **Andika Wahyu Pratama** (NIM: 41524010016)
* **Lukman Abdul Rafif** (NIM: 41524010017)
* **Marsholeh Ramtober Pane** (NIM: 41524010105)

**Dosen Pengampu:** Muhaimin Hasanudin, S.T, M.Kom

---

## 📜 Lisensi & Sitasi Akademik

Proyek ini dilisensikan di bawah lisensi [MIT](LICENSE).

**Referensi Ilmiah:**
1. Batagelj, B., Peer, P., Štruc, V., & Dobrišek, S. (2021). *How to Correctly Detect Face-Masks for COVID-19 from Visual Information?* Applied Sciences, 11(5), 2070. [DOI: 10.3390/app11052070](https://doi.org/10.3390/app11052070)
2. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (Version 8.0.0). [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
3. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. CVPR 2015.
4. Ge, S., Li, J., Ye, Q., & Luo, Z. (2017). *Detecting Masked Faces in the Wild with LLE-CNNs*. CVPR 2017.
