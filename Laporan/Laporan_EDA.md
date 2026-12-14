# LAPORAN EXPLORATORY DATA ANALYSIS (EDA)
# *DATASET* FLOWERS299

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Referensi: [Flowers299_Exploratory_Data_Analysis.ipynb](../Flowers299_Exploratory_Data_Analysis.ipynb)  

## 2.1 Dataset Inventory (Inventori *Dataset*)

*Dataset* Flowers299 diprofilkan secara menyeluruh melalui pemindaian metadata paralel menggunakan `flowers299_metadata.parquet` dan evaluasi kualitas citra terstratifikasi menggunakan `flowers299_sample_quality.parquet`. Ringkasan inventori *dataset* ditampilkan pada Tabel 2.1.

**Tabel 2.1** Ringkasan Inventori *Dataset* Flowers299

| Atribut | Nilai Terukur |
| :--- | :--- |
| Jumlah total citra | 115.944 berkas |
| Jumlah kelas bunga | 299 kelas |
| Ukuran total pada disk | 2,006 GB (1,868 GiB) |
| Format berkas | 100% JPEG (115.944 berkas) |
| Mode warna | 100% RGB (115.944 berkas; 0 *grayscale*, 0 RGBA) |
| Berkas korup atau gagal baca | 0 berkas |
| Ukuran berkas per citra | Min 0,62 KB; median 16,07 KB; rerata 16,90 KB; maks 119,38 KB |

Keterangan: Seluruh angka diperoleh langsung dari `flowers299_metadata.parquet` yang dihasilkan oleh *notebook* EDA.

## 2.2 Class Distribution (Distribusi Kelas)

Distribusi jumlah citra per kelas menunjukkan ketidakseimbangan tingkat moderat dengan rasio kelas terbanyak terhadap tersedikit sebesar 2,18×. Kelas dengan sampel tersedikit adalah Holly (222 citra), sedangkan kelas terbanyak adalah Ageratum (483 citra). Nilai statistik distribusi lintas 299 kelas mencatat rerata 387,77 citra, median 393,0 citra, dan simpangan baku 43,76 citra.

Untuk keperluan perbandingan eksperimen yang terkontrol dan efisien pada perangkat Apple M1 (16 GB RAM), seluruh pemodelan (Eksperimen 1–7) menggunakan subset 5 kelas sebagaimana dirinci pada Tabel 2.2.

**Tabel 2.2** Distribusi Subset 5 Kelas untuk Eksperimen Pemodelan

| Kelas Bunga | Jumlah Citra | Error Baca | Duplikat MD5 Internal |
| :--- | :---: | :---: | :---: |
| Daisy | 306 | 0 | 0 |
| Lotus | 339 | 0 | 0 |
| Orchid | 327 | 0 | 0 |
| Roses | 290 | 0 | 0 |
| Sunflower | 323 | 0 | 0 |
| Total | 1.585 | 0 | 0 |

Keterangan: Pembagian data eksperimen dilakukan secara *stratified split* 70% *train* (1.109 citra), 15% *validation* (238 citra), dan 15% *test* (238 citra) dengan `SEED = 42`.

## 2.3 Image Visualization (Visualisasi Citra)

Inspeksi visual pada *notebook* EDA mencakup kisi mosaik 5×5 lintas kelas, variasi intrakelas (pencahayaan, sudut pandang, serta latar belakang alami), dan sampel ekstrem (resolusi sangat kecil serta *aspect ratio* ekstrem). Visualisasi lengkap tersimpan sebagai keluaran sel pada [Flowers299_Exploratory_Data_Analysis.ipynb](../Flowers299_Exploratory_Data_Analysis.ipynb).

## 2.4 Image Characteristics (Karakteristik Citra)

Distribusi dimensi spasial, *aspect ratio*, dan orientasi citra pada seluruh 115.944 citra dirangkum pada Tabel 2.3.

**Tabel 2.3** Statistik Dimensi Spasial dan Orientasi Citra Flowers299

| Karakteristik | Minimum | Median | Rerata | Maksimum |
| :--- | :---: | :---: | :---: | :---: |
| Lebar (piksel) | 1 | 251,0 | 271,83 | 1.200 |
| Tinggi (piksel) | 1 | 250,0 | 242,06 | 828 |
| *Aspect ratio* (lebar/tinggi) | 0,275 | 1,163 | 1,172 | 6,000 |

Keterangan: Komposisi orientasi citra terdiri atas 62.189 *landscape* (53,64%), 30.031 *portrait* (25,90%), dan 23.724 *square* (20,46%). Terdapat 1.468 citra dengan *aspect ratio* ekstrem (> 2,0 atau < 0,5) serta 9 citra berukuran sangat kecil (< 100 piksel pada salah satu sisi).

## 2.5 Image Quality (Kualitas Citra)

Evaluasi kualitas citra dihitung pada sampel terstratifikasi sebanyak 20 citra per kelas (total 5.980 citra, 0 error baca). Metrik kecerahan (*brightness*), kontras (*contrast*), ketajaman (variansi Laplacian), serta rerata kanal warna RGB disajikan pada Tabel 2.4.

**Tabel 2.4** Statistik Kualitas Citra pada Sampel Terstratifikasi (5.980 Citra)

| Metrik Kualitas | Min | Q25 | Median | Rerata | Q75 | Maks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Brightness* | 6,11 | 92,95 | 109,50 | 116,34 | 129,59 | 254,97 |
| *Contrast* | 0,00 | 44,19 | 52,59 | 53,37 | 61,89 | 108,68 |
| Variansi Laplacian | 0,00 | 612,85 | 1.280,63 | 2.167,70 | 2.708,65 | 39.527,84 |
| Rerata kanal R | 6,97 | 96,21 | 117,49 | 124,40 | 145,40 | 255,00 |
| Rerata kanal G | 2,68 | 92,00 | 111,24 | 116,62 | 133,28 | 255,00 |
| Rerata kanal B | 1,92 | 61,47 | 86,60 | 93,87 | 115,35 | 255,00 |

Keterangan: Ditemukan 58 citra tergolong kabur (variansi Laplacian < 100 atau 0,97% sampel), 42 citra gelap (*brightness* < 40), dan 190 citra *overexposed* (*brightness* > 220). Nilai minimum kontras dan variansi Laplacian 0,00 mengindikasikan keberadaan citra hampir konstan (*flat*).

## 2.6 Anomaly & Data Integrity (Anomali dan Integritas Data)

Pemeriksaan duplikasi berbasis *hash* MD5 pada seluruh 115.944 citra menghasilkan 115.941 nilai *hash* unik. Terdapat 3 berkas duplikat persis tambahan yang seluruhnya membentuk 3 grup duplikat lintas kelas (*cross-class duplicate groups*), dan 0 grup duplikat dalam satu kelas (*within-class*). Anomali lain mencakup 9 citra berdimensi < 100 piksel (termasuk dimensi minimum 1 piksel) serta 1.468 citra dengan *aspect ratio* ekstrem. Pada subset 5 kelas untuk pemodelan, tidak ditemukan berkas korup maupun duplikat MD5.

## 2.7 EDA Findings & Implications (Temuan dan Implikasi Pemodelan)

Temuan utama EDA serta implikasinya terhadap perancangan *pipeline* pelatihan adalah sebagai berikut:

1. Standarisasi dimensi dan warna: seluruh citra sudah berformat JPEG RGB sehingga tidak memerlukan konversi kanal paksa, tetapi perlu diseragamkan ke 128×128 piksel untuk CNN (Eksperimen 1–6) dan 224×224 piksel untuk *Vision Transformer* (Eksperimen 7).
2. Normalisasi nilai piksel: rentang intensitas citra perlu dinormalisasi ke [0, 1] untuk CNN *from-scratch*, `preprocess_input` untuk MobileNetV2, dan statistik `ViTImageProcessor` untuk google/vit-base-patch16-224.
3. Mitigasi *data leakage* dan *imbalance*: 3 grup duplikat lintas kelas wajib dibersihkan sebelum pelatihan skala penuh 299 kelas, sedangkan *stratified split* wajib diterapkan agar proporsi tiap kelas seragam pada *train*, *validation*, dan *test set*.
4. Implikasi terhadap *data augmentation* dan *transfer learning*: variasi *brightness*, kontras, orientasi, dan latar belakang mendukung penggunaan augmentasi (*horizontal flip*, rotasi ringan, *zoom*, dan *brightness*) serta pemanfaatan fitur pralatih guna meningkatkan generalisasi.
