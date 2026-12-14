# LAPORAN EKSPERIMEN 1
# *BASELINE* CNN (*DATASET* FLOWERS299)

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Referensi: [Flowers299_Exp1_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
Notebook Pendahulu: [Flowers299_Exploratory_Data_Analysis.ipynb](../Flowers299_Exploratory_Data_Analysis.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 1.1 Tujuan Eksperimen

Eksperimen 1 bertujuan membangun model *baseline* *Convolutional Neural Network* (CNN) sederhana tanpa regularisasi lanjutan maupun *data augmentation*. Model ini berfungsi sebagai titik acuan (*reference point*) yang konsisten dan *reproducible* bagi seluruh eksperimen lanjutan (Eksperimen 2 hingga Eksperimen 7).

## 1.2 *Dataset* dan *Preprocessing*

Subset eksperimen diambil dari *dataset* Flowers299 pada 5 kelas bunga (Daisy: 306, Lotus: 339, Orchid: 327, Roses: 290, Sunflower: 323; total 1.585 citra tanpa berkas korup maupun duplikat MD5 internal). Seluruh citra diubah ukurannya menjadi 128×128×3 (RGB), dinormalisasi ke rentang [0, 1] (`float32`), dan dibagi secara *stratified split* dengan `SEED = 42` menjadi 70% *train* (1.109 citra), 15% *validation* (238 citra), dan 15% *test* (238 citra).

## 1.3 Arsitektur dan Konfigurasi Pelatihan

Arsitektur *baseline* terdiri atas dua blok konvolusi (`Conv2D(32, 3×3)` dan `Conv2D(64, 3×3)`, masing-masing diikuti `MaxPooling2D(2×2)`), `Flatten` (57.600 unit), `Dense(128, ReLU)`, dan lapisan keluaran `Dense(5, Softmax)`. Total parameter yang dilatih adalah 7.392.965 (seluruhnya *trainable*; 7.372.928 parameter berada pada lapisan `Dense(128)`). Pelatihan dijalankan menggunakan *optimizer* Adam (*learning rate* 0,001), fungsi *loss* *sparse categorical cross-entropy*, *batch size* 32, dan 15 *epoch* selama 66,16 detik (4,41 detik/*epoch*).

## 1.4 Hasil Eksperimen

Pada *epoch* ke-15, *train accuracy* mencapai 100,00% (*train loss* 0,0006), sedangkan *validation accuracy* berada pada 83,19% (*validation loss* 1,0054; terbaik *validation loss* 0,6038 pada *epoch* ke-6). Selisih *train*–*validation* sebesar 16,81% serta kenaikan *validation loss* setelah *epoch* ke-6 menunjukkan gejala *overfitting* yang kuat. Ringkasan evaluasi pada *test set* (238 citra) ditampilkan pada Tabel 1.1.

**Tabel 1.1** Ringkasan Metrik *Test Set* Eksperimen 1 (*Baseline* CNN)

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| Test Loss | 1,1688 |
| Test Accuracy | 82,77% |
| Macro Precision | 83,20% |
| Macro Recall | 82,60% |
| Macro F1-Score | 82,75% |
| Weighted Precision | 83,12% |
| Weighted Recall | 82,77% |
| Weighted F1-Score | 82,79% |

Keterangan: Seluruh nilai diperoleh dari eksekusi aktual pada TensorFlow 2.22.0 CPU.

Performa per kelas pada *test set* disajikan pada Tabel 1.2.

**Tabel 1.2** Laporan Klasifikasi Per Kelas Eksperimen 1 (*Baseline* CNN)

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Daisy | 0,9250 | 0,8043 | 0,8605 | 46 |
| Lotus | 0,7925 | 0,8235 | 0,8077 | 51 |
| Orchid | 0,7222 | 0,7959 | 0,7573 | 49 |
| Roses | 0,7805 | 0,7273 | 0,7529 | 44 |
| Sunflower | 0,9400 | 0,9792 | 0,9592 | 48 |

![Kurva pelatihan Eksperimen 1](../figures/exp1_fig1.png)

**Gambar 1.1** Kurva *training* dan *validation accuracy* serta *loss* pada *baseline* CNN.

![Confusion matrix Eksperimen 1](../figures/exp1_fig2.png)

**Gambar 1.2** *Confusion matrix* *baseline* CNN pada *test set* (238 citra).

![Sampel prediksi Eksperimen 1](../figures/exp1_fig3.png)

**Gambar 1.3** Visualisasi sampel prediksi benar dan salah pada *test set*.

## 1.5 Analisis dan Kesimpulan

1. Kelas Sunflower paling mudah dikenali (*F1-score* 0,9592), sedangkan Orchid (0,7573) dan Roses (0,7529) mengalami tingkat salah klasifikasi tertinggi karena kemiripan tekstur kelopak dan variasi latar belakang.
2. Kapasitas besar pada lapisan `Flatten` menuju `Dense(128)` menyebabkan penghafalan data latih sejak *epoch* ke-6 (*overfitting*).
3. Model *baseline* mencapai *test accuracy* 82,77% dan *macro F1-score* 82,75%, serta menjadi pembanding terkontrol untuk pengujian regularisasi, optimasi, *transfer learning*, dan *Vision Transformer*.
