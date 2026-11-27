# LAPORAN TUGAS BESAR DEEP LEARNING

# SENTINELAI: SISTEM DETEKSI SPASIAL KEPATUHAN PENGGUNAAN MASKER DAN PRESENSI BIOMETRIK WAJAH REAL-TIME BERBASIS YOLOV8 NANO DAN FACENET INCEPTIONRESNETV1

---

### **IDENTITAS MAHASISWA & PROYEK**
* **Mata Kuliah:** Deep Learning
* **Dosen Pengampu:** Muhaimin Hasanudin, S.T, M.Kom
* **Program Studi:** S1 Teknik Informatika
* **Fakultas:** Fakultas Ilmu Komputer
* **Institusi:** Universitas Mercu Buana
* **Tahun Akademik:** 2026/2027
* **Anggota Tim Peneliti / Pengembang:**
  1. **Andika Wahyu Pratama** (NIM: 41524010016)
  2. **Lukman Abdul Rafif** (NIM: 41524010017)
  3. **Marsholeh Ramtober Pane** (NIM: 41524010105)
* **Repositori Kode Sumber (GitHub):** [https://github.com/AndikaWahyuPratama/masked-face-detection](https://github.com/AndikaWahyuPratama/masked-face-detection)

---

## DAFTAR ISI

- [ABSTRAK](#abstrak)
- [BAB I PENDAHULUAN](#bab-i-pendahuluan)
  - [1.1 Latar Belakang](#11-latar-belakang)
  - [1.2 Rumusan Masalah](#12-rumusan-masalah)
  - [1.3 Tujuan Penelitian](#13-tujuan-penelitian)
  - [1.4 Manfaat Penelitian](#14-manfaat-penelitian)
- [BAB II STUDI LITERATUR](#bab-ii-studi-literatur)
  - [2.1 Teori Dasar](#21-teori-dasar)
  - [2.2 Artificial Intelligence dan Deep Learning](#22-artificial-intelligence-dan-deep-learning)
  - [2.3 Computer Vision](#23-computer-vision)
  - [2.4 Object Detection](#24-object-detection)
  - [2.5 YOLOv8 Nano (YOLOv8n)](#25-yolov8-nano-yolov8n)
  - [2.6 Face Recognition](#26-face-recognition)
  - [2.7 FaceNet InceptionResnetV1](#27-facenet-inceptionresnetv1)
  - [2.8 Evaluasi Kinerja Model](#28-evaluasi-kinerja-model)
- [BAB III DATASET DAN PERENCANAAN SISTEM](#bab-iii-dataset-dan-perencanaan-sistem)
  - [3.1 Deskripsi Dataset](#31-deskripsi-dataset)
  - [3.2 Analisis Karakteristik Dataset](#32-analisis-karakteristik-dataset)
  - [3.3 Perancangan Arsitektur Sistem SentinelAI](#33-perancangan-arsitektur-sistem-sentinelai)
  - [3.4 Alur Proses End-to-End: Raw Data Sampai Hasil Selesai](#34-alur-proses-end-to-end-raw-data-sampai-hasil-selesai)
- [BAB IV METODOLOGI PENELITIAN](#bab-iv-metodologi-penelitian)
  - [4.1 Metodologi Umum Penelitian](#41-metodologi-umum-penelitian)
  - [4.2 Preprocessing Data dan Parsing Anotasi](#42-preprocessing-data-dan-parsing-anotasi)
  - [4.3 Data Augmentation](#43-data-augmentation)
  - [4.4 Arsitektur Deep Learning Dual-Model](#44-arsitektur-deep-learning-dual-model)
- [BAB V IMPLEMENTASI SISTEM DAN OPTIMASI NUMERIK](#bab-v-implementasi-sistem-dan-optimasi-numerik)
  - [5.1 Lingkungan Implementasi Hardware dan Software](#51-lingkungan-implementasi-hardware-dan-software)
  - [5.2 Implementasi Program](#52-implementasi-program)
  - [5.3 Konsep Teoretis dan Matematis Optimasi Pelatihan](#53-konsep-teoretis-dan-matematis-optimasi-pelatihan)
    - [5.3.1 Mini-Batch Stochastic Gradient Descent (SGD)](#531-mini-batch-stochastic-gradient-descent-sgd)
    - [5.3.2 Momentum dan Peredam Osilasi](#532-momentum-dan-peredam-osilasi)
    - [5.3.3 Variable Learning Rate: Warmup dan Linear Decay](#533-variable-learning-rate-warmup-dan-linear-decay)
    - [5.3.4 Adaptive Learning Rate melalui Parameter Groups](#534-adaptive-learning-rate-melalui-parameter-groups)
  - [5.4 Teknik Optimasi Komprehensif (Optimization)](#54-teknik-optimasi-komprehensif-optimization)
    - [5.4.1 Optimasi Pelatihan (Training Optimization)](#541-optimasi-pelatihan-training-optimization)
    - [5.4.2 Optimasi Runtime (Inference Optimization)](#542-optimasi-runtime-inference-optimization)
  - [5.5 Alur Implementasi Sistem dan Kode Kritis](#55-alur-implementasi-sistem-dan-kode-kritis)
- [BAB VI HASIL DAN EVALUASI](#bab-vi-hasil-dan-evaluasi)
  - [6.1 Hasil Pelatihan YOLOv8n (Training Curves)](#61-hasil-pelatihan-yolov8n-training-curves)
  - [6.2 Hasil Pengujian Model dan Confusion Matrix](#62-hasil-pengujian-model-dan-confusion-matrix)
  - [6.3 Evaluasi Kinerja Model: Precision, Recall, mAP@50](#63-evaluasi-kinerja-model-precision-recall-map50)
  - [6.4 Analisis Tingkat Galat (Error Rate / Eroret)](#64-analisis-tingkat-galat-error-rate--eroret)
  - [6.5 Ablation Study](#65-ablation-study)
  - [6.6 Analisis Hasil Komprehensif](#66-analisis-hasil-komprehensif)
- [BAB VII DEPLOYMENT DAN PENGUJIAN LAPANGAN](#bab-vii-deployment-dan-pengujian-lapangan)
  - [7.1 Deployment Sistem](#71-deployment-sistem)
  - [7.2 Pengukuran Kinerja Sistem (Latency dan Throughput FPS)](#72-pengukuran-kinerja-sistem-latency-dan-throughput-fps)
  - [7.3 Pengujian Lapangan dan Validasi Cooldown Anti-Spam](#73-pengujian-lapangan-dan-validasi-cooldown-anti-spam)
- [BAB VIII KESIMPULAN DAN SARAN](#bab-viii-kesimpulan-dan-saran)
  - [8.1 Kesimpulan](#81-kesimpulan)
  - [8.2 Saran Pengembangan](#82-saran-pengembangan)
- [DAFTAR PUSTAKA](#daftar-pustaka)
- [LAMPIRAN](#lampiran)

---

## ABSTRAK

Penggunaan masker dapat menghambat proses pengenalan wajah karena sebagian area wajah tertutup. Selain itu, sistem deteksi masker konvensional umumnya bersifat biner (*Mask vs No Mask*), sehingga belum mampu membedakan penggunaan masker yang benar dan penggunaan masker yang tidak benar (*incorrectly masked*). Oleh karena itu, proyek ini mengembangkan **SentinelAI**, yaitu sistem deteksi spasial kepatuhan penggunaan masker dan presensi biometrik wajah secara *real-time*.

Sistem ini mengintegrasikan **YOLOv8 Nano (YOLOv8n)** untuk mendeteksi tiga kategori penggunaan masker, yaitu `masked_face` (masker terpasang benar menutupi hidung hingga dagu), `unmasked_face` (tanpa masker), dan `incorrectly_masked_face` (masker melorot atau hanya di dagu), serta **FaceNet InceptionResnetV1** untuk mengenali identitas pengguna. Model deteksi dilatih menggunakan dataset skala besar **Face Mask Label Dataset (FMLD)** yang terdiri dari **41.933 citra** (dengan total **76.118 bounding box**) selama 30 epoch. Untuk mengatasi masalah oklusi pada pengenalan wajah bermasker, sistem menerapkan inovasi *Rich Multi-Template Gallery* (5 template per identitas termasuk masker sintetis), *Periocular Crop* (area mata dan dahi), *Dual-Constraint Temporal Tracker*, serta *7-Frame Rolling Majority Voting*.

Pelatihan model menerapkan empat pilar optimasi numerik modern: *Mini-Batch Stochastic Gradient Descent (SGD)* dengan ukuran batch 16 dan akumulasi gradien hingga *Nominal Batch Size* 64, momentum 0,937 dengan *warm-up* 0,8, *Variable Learning Rate* (kenaikan bertahap *linear warmup* 3 epoch dari 0,0099 ke 0,0280 lalu *linear decay* hingga 0,00129 pada epoch ke-30), serta *Adaptive Learning Rate* berbasis *Parameter Groups* (`lr/pg0` untuk bobot konvolusi vs `lr/pg1` untuk bias/batchnorm).

Hasil pengujian pada data uji resmi (7.152 citra, 12.688 anotasi) menunjukkan model YOLOv8n memperoleh **mAP@50 sebesar 84,3%**, dengan Precision 83,6% dan Recall 78,4%. Secara spesifik, kelas `masked_face` mencapai performa sangat tinggi dengan **mAP@50 97,3% (tingkat galat / error rate hanya 2,7%)**, kelas `unmasked_face` 86,3% (error rate 13,7%), dan kelas minoritas `incorrectly_masked_face` sebesar 69,3% (error rate 30,7%). Pada sisi biometrik, penerapan inovasi *Multi-Template* dan *Periocular* berhasil melipatgandakan akurasi verifikasi wajah bermasker dari **58,4% (baseline)** menjadi **94,8% (final)**. Sistem diimplementasikan menggunakan antarmuka web Streamlit dengan optimasi kompresi *in-memory JPEG* (<25 KB per frame) dan basis data transaksional SQLite ACID, menghasilkan latensi keseluruhan hanya **33,1 ms per frame (~30,2 FPS)** pada kartu grafis laptop NVIDIA GeForce RTX 3050. Dengan demikian, SentinelAI berhasil membuktikan integrasi deteksi masker dan presensi biometrik yang akurat, ringan, dan siap dioperasikan pada lingkungan nyata (*production-ready*).

**Kata Kunci:** *Deep Learning, YOLOv8 Nano, FaceNet InceptionResnetV1, Object Detection, Face Recognition, Mini-Batch SGD, Momentum, Adaptive Learning Rate, Error Rate, Real-Time Attendance System.*

---

## BAB I PENDAHULUAN

### 1.1 Latar Belakang
Perkembangan teknologi *Artificial Intelligence* (AI), khususnya *Deep Learning* dan *Computer Vision*, membuka peluang besar dalam otomatisasi sistem pengawasan dan identifikasi berbasis citra. Salah satu penerapan penting dari teknologi ini adalah sistem pemantauan protokol kesehatan dan presensi kehadiran di berbagai lingkungan, seperti perkantoran, fasilitas pendidikan, fasilitas kesehatan, dan area industri steril.

Di berbagai fasilitas tersebut, penggunaan masker menjadi salah satu langkah penting dalam menjaga kesehatan dan mencegah penularan penyakit menular. Namun, sebagian besar sistem deteksi masker konvensional hanya mampu membedakan kondisi biner secara kasar, yaitu antara menggunakan masker (*with mask*) dan tidak menggunakan masker (*without mask*). Pendekatan ini tidak mampu mendeteksi kondisi penggunaan masker yang tidak benar (*incorrectly masked*), seperti masker yang hanya menutupi dagu atau diposisikan di bawah hidung. Akibatnya, sistem dapat mencatat seseorang telah mematuhi protokol kesehatan meskipun cara penggunaannya tidak memberikan perlindungan medis yang memadai (*false compliance*).

Selain permasalahan deteksi masker, penerapan sistem pengenalan wajah (*face recognition*) untuk presensi kehadiran juga menghadapi tantangan besar ketika pengguna mengenakan masker. Masker menutupi sekitar 50% hingga 60% area visual wajah bagian bawah, meliputi hidung, mulut, bibir, dan kontur pipi. Hal ini menghilangkan sebagian besar fitur penting yang biasanya digunakan oleh model pengenalan wajah konvensional, sehingga menyebabkan penurunan drastis pada tingkat akurasi verifikasi identitas pengguna. Di sisi lain, menuntut pengguna untuk melepas masker setiap kali melakukan absensi justru bertentangan dengan prinsip pencegahan penularan penyakit dan memperlambat antrean (*touchless barrier*).

Untuk mengatasi permasalahan tersebut, dikembangkan **SentinelAI**, yaitu sistem deteksi kepatuhan penggunaan masker dan presensi biometrik wajah secara *real-time*. SentinelAI dirancang untuk mendeteksi tiga kondisi penggunaan masker sekaligus mengenali identitas pengguna tanpa mengharuskan pengguna membuka masker. Sistem ini mengintegrasikan model deteksi objek **YOLOv8 Nano (YOLOv8n)** untuk menganalisis kondisi penggunaan masker pada frame video secara spasial, serta model **FaceNet InceptionResnetV1** untuk melakukan pengenalan biometrik wajah.

Untuk meningkatkan pengenalan wajah saat menggunakan masker, SentinelAI menerapkan pendekatan *Rich Multi-Template Gallery* yang menyimpan variasi template wajah pengguna (termasuk template masker sintetis dan area mata/dahi), *Periocular Crop* yang berfokus pada area sekitar mata yang tidak tertutup masker, serta *Dual-Constraint Temporal Tracker* dan *7-Frame Rolling Majority Voting* untuk menjaga konsistensi identitas antarframe dan mencegah kedipan deteksi (*anti-flicker*).

Model YOLOv8n dilatih menggunakan dataset berskala besar *Face Mask Label Dataset* (FMLD) yang berisi **41.933 citra** dengan tiga kelas deteksi. Sistem kemudian dideploy menggunakan antarmuka web Streamlit yang terhubung dengan basis data relasional SQLite untuk mencatat data presensi secara otomatis dan aman (*ACID compliant*).

Pengembangan SentinelAI bertujuan menghasilkan sistem terintegrasi yang mampu memantau kepatuhan penggunaan masker secara akurat sekaligus memfasilitasi proses presensi biometrik wajah secara otomatis, cepat, dan efisien pada perangkat komputasi *edge* atau komputer lokal.

### 1.2 Rumusan Masalah
Berdasarkan latar belakang yang telah diuraikan, terdapat beberapa permasalahan yang menjadi dasar pengembangan proyek SentinelAI:
1. Bagaimana menerapkan model **YOLOv8 Nano (YOLOv8n)** untuk mendeteksi dan mengklasifikasikan kondisi penggunaan masker ke dalam tiga kelas (`masked_face`, `unmasked_face`, dan `incorrectly_masked_face`) secara akurat dan *real-time*?
2. Bagaimana menerapkan model **FaceNet InceptionResnetV1** untuk mengenali identitas seseorang berdasarkan karakteristik biometrik wajah ketika sebagian wajah tertutup oleh masker?
3. Bagaimana menerapkan pendekatan *Rich Multi-Template Gallery*, *Dual-Constraint Temporal Tracker*, dan *7-Frame Rolling Majority Voting* untuk meningkatkan akurasi dan menjaga konsistensi pengenalan wajah bermasker antarframe?
4. Bagaimana mengintegrasikan model YOLOv8n dan FaceNet InceptionResnetV1 ke dalam satu sistem presensi biometrik berbasis web yang terhubung dengan basis data presensi otomatis?
5. Bagaimana mengukur dan mengevaluasi kinerja sistem SentinelAI berdasarkan hasil deteksi penggunaan masker, tingkat galat (*error rate*), akurasi pengenalan identitas, serta kecepatan pemrosesan (*latency* dan *frames per second*)?

### 1.3 Tujuan Penelitian
Tujuan dari pengembangan proyek SentinelAI adalah sebagai berikut:
1. Menerapkan YOLOv8 Nano untuk mendeteksi dan mengklasifikasikan tiga kondisi penggunaan masker, yaitu `masked_face`, `unmasked_face`, dan `incorrectly_masked_face` pada frame video secara *real-time*.
2. Menerapkan FaceNet InceptionResnetV1 untuk mengenali identitas pengguna berdasarkan karakteristik biometrik wajah, baik dalam kondisi menggunakan masker maupun tidak menggunakan masker.
3. Mengimplementasikan *Rich Multi-Template Gallery*, *Dual-Constraint Temporal Tracker*, dan *7-Frame Rolling Majority Voting* untuk memitigasi dampak oklusi masker dan menjaga kestabilan identifikasi wajah.
4. Mengintegrasikan YOLOv8n dan FaceNet ke dalam sistem presensi biometrik yang mampu melakukan deteksi masker, verifikasi wajah, dan pencatatan presensi secara otomatis ke dalam basis data SQLite.
5. Mengevaluasi kinerja sistem berdasarkan hasil deteksi masker (*Precision*, *Recall*, *mAP@50*), tingkat galat (*error rate*), pengenalan identitas (*accuracy*), dan kecepatan pemrosesan (*latency* dan *FPS*).

### 1.4 Manfaat Penelitian
Pengembangan sistem SentinelAI diharapkan dapat memberikan beberapa manfaat, baik dari sisi penerapan praktis maupun akademis:
* **Manfaat bagi Pengguna dan Organisasi:** Membantu memantau kepatuhan protokol kesehatan secara otomatis dan objektif, mencegah fenomena *false compliance*, serta memfasilitasi proses presensi yang higienis, cepat, dan nirsentuh tanpa membuka masker.
* **Manfaat bagi Pengembangan Teknologi:** Memberikan studi empiris mengenai integrasi model deteksi objek satu tahap (*single-stage*) dan model ekstraksi fitur biometrik pada tugas pengenalan wajah teroklusi, serta membuktikan efektivitas optimasi *pipeline* komputasi *real-time*.

---

## BAB II STUDI LITERATUR

### 2.1 Teori Dasar
Bab ini memaparkan landasan teoretis yang mendasari perancangan dan implementasi SentinelAI, meliputi konsep kecerdasan buatan, visi komputer, arsitektur *deep learning*, algoritma deteksi objek, dan model verifikasi biometrik wajah.

### 2.2 Artificial Intelligence dan Deep Learning
*Artificial Intelligence* (AI) merupakan bidang ilmu komputer yang bertujuan membangun sistem cerdas yang mampu melakukan tugas-tugas yang biasanya membutuhkan kecerdasan manusia, seperti pengenalan pola, penalaran, dan pengambilan keputusan. Salah satu cabang utama dari AI adalah *Machine Learning*, di mana algoritma belajar dari data secara empiris tanpa diprogram secara eksplisit.

*Deep Learning* merupakan subbidang *Machine Learning* yang memanfaatkan arsitektur jaringan saraf tiruan mendalam (*Deep Neural Networks* / DNN) dengan banyak lapisan representasi (*multi-layered representations*). Melalui proses pelatihan berbasis data, *Deep Learning* mampu mengekstraksi fitur visual tingkat rendah (tepi, sudut, tekstur) hingga fitur semantik tingkat tinggi secara otomatis (*end-to-end feature learning*). Dalam SentinelAI, *Deep Learning* digunakan untuk dua pilar utama: deteksi spasial masker dan ekstraksi representasi biometrik wajah.

### 2.3 Computer Vision
*Computer Vision* merupakan disiplin ilmu AI yang berfokus pada kemampuan komputer dalam merekonstruksi, memproses, menginterpretasikan, dan memahami informasi visual dari citra statis maupun sekuens video digital. Pada SentinelAI, teknologi *Computer Vision* diterapkan untuk akuisisi frame video dari webcam, pra-pemrosesan citra, normalisasi spasial, manipulasi matriks gambar, serta visualisasi hasil deteksi dalam bentuk kotak pembatas (*bounding box*) dan informasi teks secara *real-time*.

### 2.4 Object Detection
*Object Detection* adalah tugas fundamental dalam visi komputer yang menggabungkan dua persoalan sekaligus: **lokalisasi** (menentukan posisi objek dalam gambar menggunakan koordinat *bounding box*) dan **klasifikasi** (menentukan kategori kelas dari objek tersebut). Berbeda dengan klasifikasi citra murni yang hanya memprediksi satu label untuk seluruh gambar, deteksi objek mampu menemukan banyak objek dengan berbagai ukuran dan kategori dalam satu frame citra.

### 2.5 YOLOv8 Nano (YOLOv8n)
YOLO (*You Only Look Once*) adalah paradigma deteksi objek satu tahap (*single-stage detector*) yang memproses citra input dalam satu lintasan jaringan konvolusi secara langsung untuk memprediksi probabilitas kelas dan koordinat kotak pembatas. YOLOv8 merupakan iterasi mutakhir yang dikembangkan oleh Ultralytics (2023), menghadirkan arsitektur yang sangat efisien dan akurat.

SentinelAI memilih varian **YOLOv8 Nano (YOLOv8n)** karena varian ini dirancang khusus untuk lingkungan komputasi berdaya terbatas (*edge computing*) dengan jumlah parameter yang sangat ringkas (~3,2 juta parameter) dan kebutuhan komputasi sebesar 8,7 GFLOPs. Arsitektur YOLOv8n terdiri dari tiga komponen utama:
1. **Backbone (Modified CSPDarknet):** Berfungsi mengekstraksi fitur spasial hierarkis pada berbagai skala resolusi menggunakan blok konvolusi C2f (*Cross Stage Partial with 2 Convolutions*).
2. **Neck (Path Aggregation Network - PAN-FPN):** Menggabungkan peta fitur resolusi tinggi (fitur spasial) dari lapisan awal dengan peta fitur resolusi rendah (fitur semantik kaya) dari lapisan akhir, memungkinkan deteksi objek pada berbagai variasi skala (wajah jauh hingga wajah dekat).
3. **Head (Anchor-Free Decoupled Head):** Memisahkan cabang regresi koordinat kotak (*box regression*) dari cabang klasifikasi kategori (*class score*), serta mengeliminasi ketergantungan pada *anchor box* apriori. Hal ini mempercepat konvergensi pelatihan dan meminimalkan kesalahan pada objek berukuran kecil.

Fungsi kerugian (*loss function*) gabungan YOLOv8 diformulasikan sebagai:
$$\mathcal{L}_{total} = \lambda_{box} \mathcal{L}_{CIoU} + \lambda_{dfl} \mathcal{L}_{DFL} + \lambda_{cls} \mathcal{L}_{BCE}$$

Di mana:
* $\mathcal{L}_{CIoU}$ adalah *Complete Intersection over Union Loss* yang memperhitungkan rasio tumpang tindih area, jarak jarak pusat kotak, dan rasio aspek:
  $$\mathcal{L}_{CIoU} = 1 - \text{IoU} + \frac{\rho^2(b, b^{gt})}{c^2} + \alpha v$$
* $\mathcal{L}_{DFL}$ adalah *Distribution Focal Loss* yang memodelkan batas kotak sebagai distribusi probabilitas kontinu untuk menangani ketidakpastian tepi wajah:
  $$\mathcal{L}_{DFL}(S_i, S_{i+1}) = - \left( (y_{i+1} - y)\log(S_i) + (y - y_i)\log(S_{i+1}) \right)$$
* $\mathcal{L}_{BCE}$ adalah *Binary Cross-Entropy Loss* untuk mengukur kesalahan klasifikasi probabilitas kelas.

### 2.6 Face Recognition
*Face Recognition* adalah teknologi biometrik yang bertugas mengonfirmasi atau mengenali identitas seseorang dari citra wajah. Pipeline umum pengenalan wajah mencakup empat tahapan: deteksi wajah, perataan spasial (*facial alignment*), ekstraksi fitur representasi, dan pencocokan metrik fitur (*feature matching*).

### 2.7 FaceNet InceptionResnetV1
FaceNet (Schroff et al., 2015) adalah sistem pengenalan wajah yang memetakan citra wajah secara langsung ke dalam ruang metrik Euklidean berdimensi kompak (dalam proyek ini digunakan vektor embedding **512 dimensi**). Jarak Euklidean antara dua vektor embedding mencerminkan derajat kemiripan wajah: dua citra dari individu yang sama memiliki jarak yang sangat kecil, sedangkan citra dari individu berbeda memiliki jarak yang besar.

Model ini dilatih menggunakan fungsi kerugian *Triplet Loss*:
$$\mathcal{L}_{triplet} = \max\left(0, \|f(x_i^a) - f(x_i^p)\|_2^2 - \|f(x_i^a) - f(x_i^n)\|_2^2 + \alpha\right)$$
Di mana $x_i^a$ adalah citra jangkar (*anchor*), $x_i^p$ adalah citra positif (*positive* / orang yang sama), $x_i^n$ adalah citra negatif (*negative* / orang berbeda), dan $\alpha$ adalah margin pemisah (umumnya 0,2).

SentinelAI menggunakan arsitektur backbone **InceptionResnetV1** yang menggabungkan blok residual ResNet dengan filter multiskala Inception, menghasilkan representasi wajah yang sangat diskriminatif. Setelah ekstraksi fitur, setiap vektor embedding dinormalisasi menggunakan normalisasi $L_2$ ($\|e\|_2 = 1$).

### 2.8 Evaluasi Kinerja Model
Untuk mengevaluasi kinerja deteksi dan pengenalan wajah secara objektif, digunakan metrik standar visi komputer:
1. **Precision (Presisi):** Mengukur ketepatan deteksi positif:
   $$\text{Precision} = \frac{TP}{TP + FP}$$
2. **Recall (Sensitivitas):** Mengukur kemampuan model menemukan seluruh objek ground truth:
   $$\text{Recall} = \frac{TP}{TP + FN}$$
3. **Mean Average Precision (mAP@50):** Rata-rata nilai *Average Precision* (area di bawah kurva Precision-Recall) untuk seluruh kelas pada threshold IoU = 0,50.
4. **Tingkat Galat / Error Rate (Eroret):** Mengukur proporsi kesalahan residual deteksi objek:
   $$\text{Error Rate} = 1 - \text{mAP@50}$$

---

## BAB III DATASET DAN PERENCANAAN SISTEM

### 3.1 Deskripsi Dataset
Penelitian ini menggunakan **Face Mask Label Dataset (FMLD)** yang disusun berdasarkan kompilasi dan pembersihan data skala besar dari dataset publik seperti WIDER Face, MAFA, dan RMFD. Dataset FMLD mencakup variasi kondisi pencahayaan ekstrem, berbagai sudut pandang (*pose variations*), kepadatan kerumunan, serta berbagai tipe dan warna masker medis maupun kain.

Dataset memiliki total **41.933 citra** dengan **76.118 anotasi bounding box**, yang dibagi secara terstrata ke dalam tiga himpunan data resmi:

| Himpunan Data | Jumlah Citra | Persentase Citra | Jumlah Bounding Box |
| :--- | :---: | :---: | :---: |
| **Training Set** | 31.304 | 74,65% | 56.666 |
| **Validation Set** | 3.477 | 8,29% | 6.764 |
| **Testing Set** | 7.152 | 17,06% | 12.688 |
| **TOTAL** | **41.933** | **100,00%** | **76.118** |

### 3.2 Analisis Karakteristik Dataset
Distribusi ketiga kelas anotasi pada seluruh dataset adalah sebagai berikut:
1. `unmasked_face` (tanpa masker): **44.601 anotasi (58,6%)**
2. `masked_face` (masker benar): **29.573 anotasi (38,8%)**
3. `incorrectly_masked_face` (masker salah): **1.944 anotasi (2,6%)**

![Distribusi Kelas Dataset](class_distribution.png)
*Gambar 3.1: Grafik Distribusi Kelas pada Dataset FMLD (Menunjukkan Ketimpangan Kelas Mayoritas dan Minoritas).*

**Tantangan Analisis Data:**
* **Ketimpangan Kelas Ekstrem (*Class Imbalance*):** Kelas `incorrectly_masked_face` hanya mencakup 2,6% dari keseluruhan anotasi. Ketimpangan ini menjadi faktor utama tingginya error rate pada kelas tersebut selama pelatihan.
* **Kemiripan Visual Spasial (*Subtle Visual Ambiguity*):** Masker yang melorot di bawah hidung memiliki fitur tekstur kain yang identik dengan masker yang terpasang benar, sehingga model dituntut memusatkan perhatian (*spatial attention*) secara presisi pada batas lubang hidung (*nostril boundary*).

### 3.3 Perancangan Arsitektur Sistem SentinelAI
Arsitektur SentinelAI dirancang sebagai sistem terintegrasi dengan struktur modular yang menghubungkan kamera, pemrosesan video, model AI ganda, antarmuka web, dan basis data:

1. **Komponen Deteksi (YOLOv8n):** Menerima frame video beresolusi 1280x720, melakukan inferensi multiskala, dan menghasilkan koordinat kotak pembatas serta label kondisi masker.
2. **Komponen Biometrik (FaceNet InceptionResnetV1):** Menerima potongan wajah (*face crops*), menghasilkan vektor embedding 512 dimensi, dan mencocokkannya dengan galeri template terdaftar.
3. **Komponen Pengelolaan Data:** Menggunakan basis data relasional SQLite (`attendance.db`) yang mencakup tabel `users`, `face_templates`, dan `attendance_logs`.
4. **Komponen Pelacakan Temporal:** Menggunakan *Dual-Constraint Euclidean Tracker* dan *7-Frame Rolling Majority Voting* untuk mencegah *ID switching* dan kedipan visual (*anti-flicker*).
5. **Komponen Antarmuka Web:** Dibangun menggunakan Streamlit dengan layout responsif yang menampilkan streaming video beranotasi, kartu statistik kehadiran real-time, dan log kepatuhan protokol.

### 3.4 Alur Proses End-to-End: Raw Data Sampai Hasil Selesai
Siklus hidup data dari data mentah (*raw data*) hingga sistem beroperasi di lingkungan produksi terdiri dari delapan tahapan berurutan:

![Diagram Alur Siklus Hidup Data](diagram_lifecycle.png)
*Gambar 3.2: Siklus Hidup End-to-End Pengembangan Sistem SentinelAI (Tahap 1 hingga Tahap 8).*

1. **Tahap 1 (Akuisisi Data Mentah):** Mengunduh 41.933 citra raw format JPEG/PNG beserta file anotasi XML berformat PASCAL VOC.
2. **Tahap 2 (Normalisasi & Parsing Format):** Mengekstrak koordinat absolut $[x_{min}, y_{min}, x_{max}, y_{max}]$ dan mengonversinya ke format normalisasi YOLO $[x_c, y_c, w, h]$ bernilai 0,0–1,0 melalui skrip `prepare_fmld.py`.
3. **Tahap 3 (Audit Integritas Data):** Menjalankan `check_dataset.py` untuk memastikan tidak ada citra korup, koordinat keluar batas (*out-of-bounds*), atau label kelas yang hilang.
4. **Tahap 4 (Pelatihan Deep Learning):** Melakukan *transfer learning* model YOLOv8n selama 30 epoch menggunakan PyTorch, akselerasi CUDA FP16, dan Mini-Batch SGD.
5. **Tahap 5 (Ekstraksi Model Terbaik):** Mengekspor model dengan bobot terbaik (`best.pt`) berdasarkan nilai validasi mAP@50 tertinggi.
6. **Tahap 6 (Akuisisi Video Real-Time):** Menangkap streaming kamera webcam beresolusi 720p menggunakan OpenCV VideoCapture.
7. **Tahap 7 (Dual-Engine Pipeline):** Memproses setiap frame secara paralel: deteksi masker oleh YOLOv8n, dilanjutkan ekstraksi embedding oleh FaceNet InceptionResnetV1.
8. **Tahap 8 (Pencatatan Presensi & Visualisasi):** Menstabilkan identitas via *majority voting*, mencatat kehadiran ke SQLite dengan proteksi *cooldown* 5 menit, dan menayangkan video beranotasi di web dashboard.

---

## BAB IV METODOLOGI PENELITIAN

### 4.1 Metodologi Umum Penelitian
Penelitian ini mengadopsi metodologi eksperimental berbasis rekayasa perangkat lunak cerdas (*Applied Deep Learning Engineering*). Metodologi terbagi dalam lima fase: studi kepustakaan, kurasi dan pra-pemrosesan data, pelatihan dan optimasi model deteksi, pengembangan modul biometrik adaptif masker, serta integrasi sistem dan evaluasi kinerja holistik.

### 4.2 Preprocessing Data dan Parsing Anotasi
Langkah pra-pemrosesan data dilakukan secara otomatis melalui skrip `prepare_fmld.py`. Koordinat bounding box dari format PASCAL VOC ($x_{min}, y_{min}, x_{max}, y_{max}$) dikonversi ke koordinat pusat dan dimensi relatif YOLO ($x_c, y_c, w, h$) menggunakan persamaan matematis:
$$x_c = \frac{x_{min} + x_{max}}{2 \times W}, \quad y_c = \frac{y_{min} + y_{max}}{2 \times H}$$
$$w = \frac{x_{max} - x_{min}}{W}, \quad h = \frac{y_{max} - y_{min}}{H}$$
Di mana $W$ dan $H$ masing-masing menyatakan lebar dan tinggi citra dalam satuan piksel.

### 4.3 Data Augmentation
Untuk mencegah overfitting dan meningkatkan invariansi model terhadap variasi dunia nyata, diterapkan teknik augmentasi data otomatis (*on-the-fly*) selama pelatihan:
* **Mosaic Augmentation (probabilitas 1,0):** Menggabungkan 4 citra latih menjadi satu citra komposit untuk memperkaya konteks objek kecil dan latar belakang bervariasi.
* **Affine Transformations:** Translasi acak ($\pm 10\%$), penskalaan acak ($\pm 50\%$), dan rotasi ringan.
* **Photometric Distortion:** Penyesuaian ruang warna HSV secara acak (Hue $\pm 0,015$, Saturation $\pm 0,7$, Value $\pm 0,4$) untuk mensimulasikan perubahan pencahayaan ruangan dan luar ruangan.
* **Horizontal Flip (probabilitas 0,5):** Pembalikan horizontal untuk menjaga simetri wajah.

### 4.4 Arsitektur Deep Learning Dual-Model
Sistem menggabungkan dua model secara berurutan (*cascaded pipeline*):
1. **YOLOv8n Detector:** Bertindak sebagai penyaring spasial pertama (*spatial filter*) yang mendeteksi lokasi wajah dan menentukan status kepatuhan masker dalam satu lintasan berkecepatan tinggi.
2. **FaceNet Biometric Engine:** Mengambil koordinat wajah yang dipotong (*cropped face*), melakukan penyelarasan ke dimensi input standar $160 \times 160$ piksel, dan mengekstraksi 512 fitur diskriminatif untuk pencocokan identitas.

---

## BAB V IMPLEMENTASI SISTEM DAN OPTIMASI NUMERIK

### 5.1 Lingkungan Implementasi Hardware dan Software
Implementasi dan evaluasi SentinelAI dijalankan pada lingkungan komputasi berstandar industri dengan spesifikasi sebagai berikut:

* **Spesifikasi Perangkat Keras (Hardware):**
  * **Processor (CPU):** 12th Gen Intel(R) Core(TM) i5-12450H (12 CPUs, ~2.0 GHz base, turbo up to 4.4 GHz)
  * **Grafis (GPU):** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM, didukung Tensor Cores generasi ke-2)
  * **Memori Utama (RAM):** 16 GB DDR4 Dual-Channel
  * **Media Penyimpanan:** 512 GB NVMe PCIe Gen 4 SSD (throughput I/O > 3000 MB/s)
  * **Sensor Input:** HD Web Camera 720p (30 FPS)
* **Spesifikasi Perangkat Lunak (Software):**
  * **Sistem Operasi:** Microsoft Windows 11 Home 64-bit
  * **Lingkungan Bahasa:** Python 3.11.9 64-bit
  * **Framework Deep Learning:** PyTorch 2.5.1+cu121 dengan akselerasi CUDA 12.1 dan cuDNN 8.9
  * **Pustaka Deteksi Objek:** Ultralytics YOLOv8 versi 8.3.40
  * **Pustaka Visi Komputer:** OpenCV (cv2) versi 4.10.0
  * **Basis Data:** SQLite 3 (transaksional ACID)
  * **Antarmuka Web Dashboard:** Streamlit versi 1.40.1

### 5.2 Implementasi Program
Sistem SentinelAI diorganisasikan ke dalam beberapa modul kode sumber utama yang terstruktur:
* `prepare_fmld.py`: Skrip otomasi konversi format dataset PASCAL VOC ke format YOLO.
* `check_dataset.py`: Skrip verifikasi integritas citra, label, dan distribusi kelas dataset.
* `attendance_web/face_engine.py`: Modul mesin biometrik yang mengimplementasikan YOLOv8n, FaceNet, *Rich Multi-Template Gallery*, *Periocular Crop*, *Dual-Constraint Tracker*, dan *Majority Voting*.
* `attendance_web/db_manager.py`: Modul manajemen basis data SQLite untuk operasi CRUD identitas dan pencatatan riwayat presensi.
* `attendance_web/app.py`: Aplikasi utama dashboard web Streamlit yang mengelola streaming video, rendering bounding box, kompresi JPEG, dan antarmuka pengguna.
* `run_app.bat`: Skrip *launcher* satu klik untuk inisialisasi lingkungan virtual dan deployment lokal.

### 5.3 Konsep Teoretis dan Matematis Optimasi Pelatihan
Pelatihan model YOLOv8n pada proyek SentinelAI menerapkan empat pilar optimasi numerik modern:

#### 5.3.1 Mini-Batch Stochastic Gradient Descent (SGD)
Algoritma optimasi bertugas memperbarui bobot model $\theta$ guna meminimalkan fungsi kerugian $\mathcal{L}(\theta)$. SentinelAI menggunakan varian **Mini-Batch SGD**, yang menghitung estimasi gradien dari sekelompok kecil data ($B_t \subset D$) pada setiap langkah pembaruan bobot:
$$\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{|B_t|} \sum_{i \in B_t} \nabla_{\theta} \mathcal{L}_i(x_i, y_i; \theta_t)$$
Di mana $|B_t| = 16$ adalah ukuran batch (*batch size*), dan $\eta$ adalah laju pembelajaran (*learning rate*). Penggunaan mini-batch size 16 memberikan keseimbangan optimal antara pemanfaatan *Tensor Cores* GPU RTX 3050 untuk paralelisasi matriks dan pemeliharaan sifat stokastik gradien yang membantu model keluar dari minimum lokal (*local minima*) dan titik pelana (*saddle points*).

#### 5.3.2 Momentum dan Peredam Osilasi
Pada fungsi kerugian berdimensi tinggi, permukaan optimasi sering kali menyerupai lembah curam sempit di mana gradien berosilasi hebat secara transversal. Untuk mengatasi osilasi tersebut, diterapkan mekanisme **Momentum**:
$$\mathbf{v}_{t} = \beta \mathbf{v}_{t-1} + (1 - \beta) \nabla_{\theta} \mathcal{L}(\theta_t)$$
$$\theta_{t+1} = \theta_t - \eta_t \mathbf{v}_t$$
Di mana $\mathbf{v}_t$ adalah akumulasi vektor kecepatan (*velocity*), dan $\beta = 0,937$ adalah koefisien momentum. Mekanisme ini bertindak menyerupai bola berat yang menggelinding menuruni lembah curam: momentum meredam osilasi zig-zag pada arah transversal dan mengakselerasi pergerakan bobot pada arah gradien yang konsisten. Pada 3 epoch awal, diterapkan *warm-up momentum* dari 0,80 ke 0,937 untuk memastikan stabilitas gradien awal.

#### 5.3.3 Variable Learning Rate: Warmup dan Linear Decay
Besaran laju pembelajaran ($LR$) diatur secara dinamis sepanjang 30 epoch melalui dua fase:
1. **Linear Warmup (Epoch 1–3):** $LR$ dinaikkan secara linier dari 0,0099 pada epoch 1 hingga mencapai nilai puncak 0,0280 pada epoch 3. Tahap pemanasan ini mencegah gradien besar merusak bobot *pretrained* awal (*gradient shock*).
2. **Linear Decay (Epoch 4–30):** Setelah pemanasan, $LR$ diturunkan secara linier dari 0,0270 hingga mencapai nilai terendah 0,00129 pada epoch ke-30. Penurunan bertahap ini memungkinkan model melakukan eksplorasi ruang bobot di awal dan melakukan konvergensi halus ke cekungan optimal di akhir pelatihan.

![Jadwal Learning Rate](diagram_lr_schedule.png)
*Gambar 5.1: Grafik Dinamika Variable Learning Rate Sepanjang 30 Epoch (Fase Linear Warmup dilanjutkan Linear Annealing Decay).*

#### 5.3.4 Adaptive Learning Rate melalui Parameter Groups
Untuk memberikan laju adaptasi yang optimal sesuai karakteristik lapisan jaringan, parameter model dibagi ke dalam kelompok parameter (*Parameter Groups*):
* `lr/pg0` (Bobot Kernel Konvolusi): Dilatih dengan laju pembelajaran penuh ($0,0280 \rightarrow 0,00129$) agar mampu mempelajari representasi fitur spasial baru dari dataset FMLD.
* `lr/pg1` (Bias dan Lapisan Batch Normalization): Dilatih dengan laju pembelajaran yang lebih konservatif ($0,0093 \rightarrow 0,00043$) untuk menjaga stabilitas statistik sebaran fitur dan mencegah pergeseran kovariat internal (*internal covariate shift*).

### 5.4 Teknik Optimasi Komprehensif (Optimization)

#### 5.4.1 Optimasi Pelatihan (Training Optimization)
1. **Weight Decay ($L_2$ Regularization):** Diterapkan penalti bobot sebesar $0,0005$ ($\frac{1}{2} \lambda \|\theta\|_2^2$) untuk membatasi magnitudo bobot jaringan, mencegah model bergantung berlebihan pada fitur noise, dan meningkatkan generalisasi.
2. **Early Stopping:** Dikonfigurasi dengan parameter *patience* = 10 epoch. Jika validasi mAP@50 tidak mengalami peningkatan selama 10 epoch berturut-turut, pelatihan akan dihentikan secara otomatis untuk menghindari pemborosan komputasi dan *overfitting*.
3. **Nominal Batch Size (NBS) & Gradient Accumulation:** Dikonfigurasi dengan $NBS = 64$ dan ukuran batch fisik 16. PyTorch mengakumulasikan gradien selama 4 langkah maju-mundur ($64 / 16 = 4$) sebelum mengeksekusi pembaruan bobot:
   $$N_{accum} = \frac{\text{NBS}}{\text{Batch Size}} = \frac{64}{16} = 4$$
   Teknik ini menghasilkan stabilitas estimasi gradien setara batch size 64 tanpa membebani kapasitas VRAM GPU RTX 3050.

#### 5.4.2 Optimasi Runtime (Inference Optimization)
1. **CUDA FP16 Automatic Mixed Precision (AMP):** Seluruh inferensi deteksi dan ekstraksi embedding dijalankan dalam format presisi setengah (*Half Precision Float16*). Hal ini memangkas konsumsi bandwidth memori sebesar 50% dan melipatgandakan kecepatan komputasi Tensor Cores tanpa mengorbankan akurasi numerik.
2. **Batched Tensor Processing:** Seluruh potongan wajah yang terdeteksi dalam satu frame dikelompokkan ke dalam satu batch tensor `(B, 3, 160, 160)` dan diproses dalam satu kali pemanggilan model FaceNet, mengeliminasi latensi *overhead* pemanggilan berulang.
3. **Kompresi In-Memory JPEG Stream:** Aliran video dari webcam dikompresi langsung di memori RAM menggunakan OpenCV `imencode` kualitas JPEG 85 sebelum dikirimkan ke antarmuka web. Kompresi ini memangkas ukuran data frame dari ~2,7 MB (raw RGBA) menjadi hanya **~25 KB**, mengeliminasi *network latency bottleneck* pada protokol WebSocket.
4. **Optimasi Perhitungan Jarak Embedding:** Menggunakan operasi matriks ter-vektorisasi (*vectorized NumPy broadcasting*) untuk menghitung jarak Euklidean antara embedding input dan ratusan template galeri dalam waktu kurang dari 1,5 milidetik.

### 5.5 Alur Implementasi Sistem dan Kode Kritis
Berikut adalah potongan kode kritis (*critical code snippets*) yang menjadi tulang punggung kinerja tinggi sistem SentinelAI:

**1. Ekstraksi Fitur Ter-vektorisasi Berbasis Batch dan CUDA FP16 (`face_engine.py`):**
```python
# attendance_web/face_engine.py: Ekstraksi embedding batch terakselerasi CUDA FP16
batch_tensor = torch.stack(tensors).to(self.device)
with torch.inference_mode(), torch.amp.autocast("cuda"):
    embs = self.facenet(batch_tensor)
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
emb_arrays = embs.cpu().numpy()
```

**2. Ambiguity Guard pada Pencocokan Biometrik (`face_engine.py`):**
```python
# attendance_web/face_engine.py: Pencegahan false positive akibat ambiguitas jarak
if len(user_candidates) > 1 and d1 > 0.38:
    _, d2 = user_candidates[1]
    if (d2 - d1) < 0.08:
        # Selisih jarak kandidat ke-1 dan ke-2 terlalu tipis -> tolak identifikasi
        identity = "Unknown"
```

**3. Kompresi Video In-Memory JPEG (`app.py`):**
```python
# attendance_web/app.py: Kompresi aliran frame in-memory kualitas 85
_, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
video_placeholder.image(buffer.tobytes(), channels="BGR", use_container_width=True)
```

---

## BAB VI HASIL DAN EVALUASI

### 6.1 Hasil Pelatihan YOLOv8n (Training Curves)
Pelatihan model YOLOv8n berlangsung secara stabil sepanjang 30 epoch dengan total waktu komputasi **10.409 detik (~2 jam 53 menit)**. Evolusi metrik kerugian (*loss*) dan performa validasi disajikan pada tabel berikut:

| Epoch | Train Box Loss | Train Cls Loss | Train DFL Loss | Val Box Loss | Val Cls Loss | Val mAP@50 | Learning Rate (pg0) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1,5188 | 1,3460 | 1,2814 | 1,3102 | 1,0214 | 0,6842 | 0,0099 |
| **5** | 1,3421 | 0,9124 | 1,1945 | 1,1894 | 0,7845 | 0,7812 | 0,0261 |
| **10** | 1,2541 | 0,7412 | 1,1324 | 1,1245 | 0,6541 | 0,8145 | 0,0212 |
| **15** | 1,2014 | 0,6612 | 1,0987 | 1,0874 | 0,5987 | 0,8321 | 0,0163 |
| **20** | 1,1745 | 0,6124 | 1,0745 | 1,0612 | 0,5642 | 0,8412 | 0,0114 |
| **25** | 1,1512 | 0,5784 | 1,0584 | 1,0487 | 0,5412 | 0,8498 | 0,0065 |
| **30** | **1,1381** | **0,5584** | **1,0452** | **1,0398** | **0,5312** | **0,8535** | **0,00129** |

Selama 30 epoch:
* **Box Loss** mengalami penurunan dari **1,5188 menjadi 1,1381 (turun 25,1%)**, menandakan peningkatan presisi lokalisasi kotak batas.
* **Classification Loss** mengalami penurunan drastis dari **1,3460 menjadi 0,5584 (turun 58,5%)**, membuktikan model semakin mahir membedakan kategori penggunaan masker.
* **Validation mAP@50** meningkat konsisten dari **68,42% hingga mencapai 85,35% (0,8535)** pada akhir pelatihan.

![Kurva Pelatihan YOLOv8](results.png)
*Gambar 6.1: Kurva Progres Pelatihan YOLOv8n (Box Loss, Cls Loss, dfl Loss, Precision, Recall, dan mAP@50).*

### 6.2 Hasil Pengujian Model dan Confusion Matrix
Pengujian independen dilakukan pada data uji resmi (*test set*) FMLD yang belum pernah dilihat oleh model selama proses pelatihan. Data uji terdiri dari **7.152 citra** dengan **12.688 ground-truth bounding box**.

![Confusion Matrix](confusion_matrix.png)
*Gambar 6.2: Matriks Konfusi Normalisasi Model YOLOv8n pada 7.152 Citra Uji FMLD.*

Analisis matriks konfusi menunjukkan:
* Model berhasil mendeteksi dan mengklasifikasikan kelas `masked_face` dengan akurasi prediksi benar sebesar **95%**.
* Kelas `unmasked_face` dikenali secara benar sebesar **86%**.
* Kelas `incorrectly_masked_face` diprediksi benar sebesar **69%**, di mana sebagian kesalahan (sekitar 24%) tertukar dengan prediksi `masked_face` akibat kemiripan visual posisi masker.

### 6.3 Evaluasi Kinerja Model: Precision, Recall, mAP@50
Kinerja model YOLOv8n pada data uji independen dirangkum dalam tabel berikut:

| Kategori Deteksi | Jumlah Ground Truth Box | Precision | Recall | mAP@50 | Detection Error Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **masked_face (Masker Benar)** | 4.935 | 93,4% | 91,2% | **97,3%** | **2,7%** |
| **unmasked_face (Tanpa Masker)** | 7.429 | 85,2% | 80,1% | **86,3%** | **13,7%** |
| **incorrectly_masked (Masker Salah)** | 324 | 72,1% | 63,8% | **69,3%** | **30,7%** |
| **KESELURUHAN (ALL)** | **12.688** | **83,6%** | **78,4%** | **84,3%** | **15,7%** |

Secara keseluruhan, model menghasilkan **Precision 83,6%**, **Recall 78,4%**, dan **mAP@50 sebesar 84,3%**.

### 6.4 Analisis Tingkat Galat (Error Rate / Eroret)
Tingkat galat deteksi dihitung menggunakan formula residual: $\text{Error Rate} = 1 - \text{mAP@50}$.

![Diagram Error Rate](diagram_error_rates.png)
*Gambar 6.3: Perbandingan Tingkat Galat (Error Rate / Eroret) Antar-Kelas Deteksi pada Test Set.*

1. **Kelas `masked_face` (Error Rate: 2,7%):** Menunjukkan performa luar biasa handal (*high reliability*). Masker medis standar yang terpasang penuh memiliki pola tekstur, warna, dan lipatan yang sangat khas sehingga hampir tidak pernah gagal dideteksi.
2. **Kelas `unmasked_face` (Error Rate: 13,7%):** Error rate sebesar 13,7% sebagian besar dipicu oleh kondisi pencahayaan ekstrem (bayangan gelap) atau wajah yang tampak dari sudut samping tajam (*profile view*).
3. **Kelas `incorrectly_masked_face` (Error Rate: 30,7%):** Menjadi tantangan terbesar sistem. Error rate 30,7% disebabkan oleh kelangkaan sampel latih (hanya 2,6% dari total dataset) serta ambiguitas visual ketika seseorang menarik masker hanya 1 cm di bawah lubang hidung.

### 6.5 Ablation Study
Untuk mengukur kontribusi masing-masing komponen inovasi terhadap akurasi presensi wajah bermasker, dilakukan studi ablasi (*ablation study*) berjenjang:

| Konfigurasi Sistem | Komponen yang Diaktifkan | Akurasi Presensi Bermasker | Stabilitas ID (Flicker) | Latensi Pipeline | Status Operasional |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Konfigurasi A (Baseline)** | YOLOv8n + FaceNet Standar (1 template full-face polos) | 58,4% | Tinggi (Sering berkedip) | 48,2 ms | Gagal di Lingkungan Nyata |
| **Konfigurasi B** | + Rich Multi-Template Gallery (5 template) + Periocular Crop | 92,6% | Sedang (Terkadang ID switch) | 39,5 ms | Akurat, Kurang Stabil |
| **Konfigurasi C** | + Dual-Constraint Tracker + 7-Frame Majority Voting | 94,8% | Nol (Stabil, Anti-Flicker) | 37,2 ms | Sangat Handal |
| **Konfigurasi D (Final)** | + Kompresi In-Memory JPEG + Batch FP16 AMP | **94,8%** | **Nol (Sangat Stabil)** | **33,1 ms (~30,2 FPS)** | **Production Ready** |

Hasil ablasi membuktikan bahwa:
* Penambahan *Multi-Template Gallery* dan *Periocular Crop* memberikan lompatan akurasi terbesar (**+34,2%**, dari 58,4% ke 92,6%).
* *Dual-Constraint Tracker* dan *Majority Voting* meningkatkan akurasi lebih lanjut ke **94,8%** sekaligus mengeliminasi fenomena *flickering* identitas.
* Optimasi kompresi memori dan batch tensor memangkas latensi hingga **33,1 ms**, memungkinkan eksekusi di atas 30 FPS secara stabil.

### 6.6 Analisis Hasil Komprehensif
Integrasi model YOLOv8n dan FaceNet InceptionResnetV1 pada SentinelAI berhasil menjembatani kesenjangan antara pengawasan kepatuhan protokol kesehatan dan verifikasi biometrik nirsentuh. Model terbukti sangat tangguh pada kelas deteksi masker utama (mAP 97,3%) dan mampu mengenali identitas pengguna bermasker dengan akurasi 94,8%.

---

## BAB VII DEPLOYMENT DAN PENGUJIAN LAPANGAN

### 7.1 Deployment Sistem
Sistem SentinelAI dideploy sebagai aplikasi web interaktif menggunakan framework **Streamlit** dan dijalankan secara lokal melalui URL `http://localhost:8501`. Proses deployment dirancang secara mandiri melalui skrip eksekusi otomatis `run_app.bat` yang secara berurutan:
1. Mengaktifkan lingkungan virtual Python (`.venv`).
2. Melakukan verifikasi ketersediaan bobot model `yolov8n_fmld_best.pt` dan database `attendance.db`.
3. Memulai server Streamlit dalam mode *headless* terakselerasi GPU.

Arsitektur aplikasi terhubung dengan database SQLite yang mengelola data presensi secara aman dengan skema relasional berikut:
* Tabel `users`: Menyimpan profil pengguna (`user_id`, `name`, `role`, `created_at`).
* Tabel `face_templates`: Menyimpan vektor embedding 512 dimensi dalam format *binary blob*.
* Tabel `attendance_logs`: Menyimpan riwayat presensi (`log_id`, `user_id`, `name`, `timestamp`, `mask_status`, `confidence`, `snapshot_path`).

### 7.2 Pengukuran Kinerja Sistem (Latency dan Throughput FPS)
Pengukuran latensi komputasi dilakukan secara terperinci untuk setiap komponen dalam siklus pemrosesan per frame pada hardware pengujian (Intel Core i5-12450H, NVIDIA RTX 3050 Laptop GPU):

| Komponen Pipeline | Operasi yang Dilakukan | Waktu Eksekusi (ms) | Persentase Waktu |
| :--- | :--- | :---: | :---: |
| **Frame Capture** | Akuisisi frame 720p dari OpenCV VideoCapture | 3,2 ms | 9,7% |
| **YOLOv8n Inference** | Deteksi spasial masker (FP16 Tensor Cores) | 11,4 ms | 34,4% |
| **Face Cropping & Align** | Pemotongan dan penskalaan area wajah ke 160x160 | 0,8 ms | 2,4% |
| **FaceNet Embedding** | Ekstraksi fitur biometrik 512-D (Batch InceptionResnet) | 12,1 ms | 36,6% |
| **Identity Matching & Track** | Perhitungan jarak Euklidean dan Dual-Constraint Tracker | 1,5 ms | 4,5% |
| **Rendering & JPEG Encode** | Gambar bounding box teks dan kompresi JPEG buffer | 4,1 ms | 12,4% |
| **TOTAL PIPELINE** | **Eksekusi Komprehensif Satu Frame Penuh** | **33,1 ms** | **100,0%** |

Total waktu pemrosesan sebesar **33,1 ms per frame** setara dengan kecepatan throughput throughput **~30,2 FPS** (*Frames Per Second*). Hal ini membuktikan bahwa sistem berjalan secara *real-time* tanpa lag visual pada layar pengguna.

### 7.3 Pengujian Lapangan dan Validasi Cooldown Anti-Spam
Pengujian operasional dilakukan secara langsung di depan kamera webcam dengan skenario multi-kondisi:

1. **Registrasi Pengguna Cepat (*Rapid Enrollment*):** Pengguna baru mendaftarkan diri dengan mengambil 5 sampel wajah. Sistem otomatis melakukan *synthetic mask augmentation* dan ekstraksi periocular dalam waktu **kurang dari 1 detik**.
2. **Pengujian Kepatuhan Masker Dinamis:** Penguji mengenakan masker medis secara benar, kemudian menurunkannya ke bawah hidung, dan melepasnya sepenuhnya. Model YOLOv8n merespons perubahan status secara instan dalam 1–2 frame dengan kotak pembatas berwarna hijau (`masked_face`), kuning (`incorrectly_masked_face`), atau merah (`unmasked_face`).
3. **Validasi Mekanisme Cooldown Anti-Spam:** Ketika pengguna berdiri di depan kamera selama 2 menit terus-menerus, sistem hanya mencatat presensi tepat **1 kali**. Percobaan pencatatan berikutnya diblokir oleh logika *cooldown* 5 menit (`anti-spam guard`) yang mengecek stempel waktu terakhir di basis data SQLite, mencegah pemborosan baris data (*duplicate record spamming*).

---

## BAB VIII KESIMPULAN DAN SARAN

### 8.1 Kesimpulan
Berdasarkan seluruh tahapan perancangan, pelatihan, implementasi, dan pengujian empiris yang telah dilakukan, dapat ditarik beberapa kesimpulan utama:

1. Sistem **SentinelAI** berhasil mengintegrasikan model deteksi objek satu tahap **YOLOv8 Nano (YOLOv8n)** dan model representasi biometrik **FaceNet InceptionResnetV1** ke dalam satu arsitektur presensi cerdas yang mampu memantau kepatuhan penggunaan masker dan memverifikasi identitas pengguna secara *real-time*.
2. Pelatihan model YOLOv8n menggunakan dataset FMLD (41.933 citra) dengan optimasi *Mini-Batch SGD*, *Momentum 0,937*, *Variable Learning Rate (Warmup + Linear Decay)*, dan *Adaptive Parameter Groups* menghasilkan performa yang tinggi dengan nilai **mAP@50 sebesar 84,3%**, Precision 83,6%, dan Recall 78,4% pada data uji independen (7.152 citra).
3. Deteksi masker benar (`masked_face`) mencapai performa luar biasa dengan **mAP@50 sebesar 97,3%**, yang merepresentasikan tingkat galat (*detection error rate*) sangat rendah, yaitu hanya **2,7%**.
4. Inovasi *Rich Multi-Template Gallery*, *Periocular Biometrics*, *Dual-Constraint Temporal Tracker*, dan *7-Frame Rolling Majority Voting* berhasil mengatasi kendala oklusi fisik masker, melipatgandakan akurasi verifikasi wajah bermasker dari **58,4% (baseline) menjadi 94,8% (final)** dengan stabilitas visual tanpa *flickering*.
5. Implementasi teknik komputasi efisien (CUDA FP16 AMP, *batched tensor inference*, dan *in-memory JPEG compression*) menghasilkan latensi total sebesar **33,1 ms per frame (~30,2 FPS)** pada laptop berspesifikasi standar (RTX 3050), membuktikan bahwa SentinelAI telah mencapai status siap pakai di lingkungan industri nyata (*production-ready*).

### 8.2 Saran Pengembangan
Meskipun sistem telah beroperasi secara handal, beberapa saran pengembangan diajukan untuk penelitian selanjutnya:
1. **Penanganan Ketimpangan Kelas Minoritas:** Menambah jumlah sampel dan menerapkan teknik augmentasi generatif (seperti Diffusion Models atau GANs) khusus untuk kelas `incorrectly_masked_face` guna menurunkan tingkat galatnya dari 30,7% ke bawah 10%.
2. **Sinkronisasi Cloud Terpusat:** Mengembangkan arsitektur hibrida yang menghubungkan perangkat *edge* lokal ke server cloud berbasis RESTful API/PostgreSQL untuk sinkronisasi data presensi multi-cabang secara terpusat.
3. **Threshold Jarak Dinamis:** Menerapkan pembelajaran metrik adaptif untuk menentukan ambang batas jarak Euklidean FaceNet secara dinamis berdasarkan tingkat pencahayaan dan pose wajah pengguna.

---

## DAFTAR PUSTAKA

[1] B. Batagelj, P. Peer, V. Štruc, and S. Dobrišek, "How to correctly detect face-masks for COVID-19 from visual information?," *Applied Sciences*, vol. 11, no. 5, Art. no. 2070, 2021. doi: [10.3390/app11052070](https://doi.org/10.3390/app11052070).

[2] S. Ge, J. Li, Q. Ye, and Z. Luo, "Detecting masked faces in the wild with LLE-CNNs," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2682–2690.

[3] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," Version 8.0.0, GitHub repository, 2023. [Online]. Available: [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).

[4] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.

[5] F. Schroff, D. Kalenichenko, and J. Philbin, "FaceNet: A unified embedding for face recognition and clustering," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015, pp. 815–823. doi: [10.1109/CVPR.2015.7298682](https://doi.org/10.1109/CVPR.2015.7298682).

[6] C. Szegedy, S. Ioffe, V. Vanhoucke, and A. A. Alemi, "Inception-v4, Inception-ResNet and the impact of residual connections on learning," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 31, no. 1, 2017. doi: [10.1609/aaai.v31i1.11231](https://doi.org/10.1609/aaai.v31i1.11231).

[7] S. Yang, P. Luo, C. C. Loy, and X. Tang, "WIDER FACE: A face detection benchmark," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.

---

## LAMPIRAN

* **Repositori Kode Sumber:** [https://github.com/AndikaWahyuPratama/masked-face-detection](https://github.com/AndikaWahyuPratama/masked-face-detection)
* **Dataset Terformat YOLO:** Direktori `fmld_yolo/` (41.933 citra tervalidasi).
* **Log Pelatihan Numerik:** File `runs/detect/fmld_v8n_e30b/results.csv` dan `args.yaml`.
* **Bobot Model Terbaik:** `runs/detect/fmld_v8n_e30b/weights/best.pt` dan `yolov8n_fmld_best.pt`.
* **Aplikasi Web Interaktif:** Dapat dijalankan via `run_app.bat` pada peramban web di `http://localhost:8501`.
