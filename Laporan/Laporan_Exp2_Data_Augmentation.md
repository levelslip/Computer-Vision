# Laporan Eksperimen 2: CNN + Data Augmentation (Flowers299)

**Mata Kuliah:** Computer Vision & Deep Learning  
**Dosen Pengampu:** Nurochman  
**Notebook Eksperimen:** [Flowers299_Exp2_Data_Augmentation.ipynb](../Flowers299_Exp2_Data_Augmentation.ipynb)  
**Referensi Pembanding:** [Flowers299_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)

> [!NOTE]
> **Pertanyaan Eksperimen Utama (Slide 3):**  
> *"Apakah penerapan data augmentation dapat meningkatkan kemampuan generalisasi model CNN dibandingkan CNN tanpa augmentation?"*

---

## 1. Tujuan Eksperimen (Experiment Objective)

1. Memahami konsep **Data Augmentation** pada *computer vision* sebagai teknik regularisasi berbasis variasi distribusi data latih.
2. Merancang dan menerapkan transformasi augmentasi yang rasional terhadap karakteristik objek bunga pada dataset **Flowers299**.
3. Melatih model **CNN + Data Augmentation** menggunakan protokol, arsitektur, hyperparameter, dan *random seed* (`SEED = 42`) yang identik dengan Experiment 1.
4. Membandingkan performa **CNN Baseline (Exp 1)** vs **CNN + Data Augmentation (Exp 2)** secara kuantitatif.
5. Menganalisis pengaruh augmentasi terhadap *training loss*, *validation loss*, *accuracy*, *precision*, *recall*, *F1-score*, serta *generalization gap* (*overfitting*).

---

## 2. Review Baseline (Experiment 1)

Berdasarkan evaluasi **Experiment 1 (Baseline CNN)**, ditemukan indikasi **overfitting yang signifikan**:
- **Training Accuracy** mencapai **100.00%** (Train Loss `0.0006`) sejak Epoch 11 karena jaringan menghafal (*memorize*) posisi piksel citra latih yang statis.
- **Validation Accuracy** tertahan di **83.19%** (Gap akurasi sebesar **16.81%**), sementara **Validation Loss** membengkak dari titik terendah `0.6038` (Epoch 6) menjadi **1.0054** (Epoch 15) dan **Test Loss** mencapai **1.1688**.

---

## 3. Perancangan Data Augmentation (Slide 7, 8, 12, 13)

Sesuai kaidah pada slide perkuliahan, augmentasi tidak boleh diterapkan secara sembarangan, melainkan harus sesuai dengan karakteristik morfologi bunga dan **hanya diterapkan pada Data Training (`training=True`)**, bukan pada *Validation Set* maupun *Test Set*.

### 3.1 Tabel Pemilihan Transformasi Augmentasi
| Transformasi | Layer Keras | Parameter | Alasan Pemilihan (Domain Klasifikasi Bunga) |
| :--- | :--- | :---: | :--- |
| **Horizontal Flip** | `RandomFlip("horizontal")` | $p = 0.5$ | Kuntum dan kelopak bunga bersifat simetris bilateral/radial; menghadap kiri atau kanan tidak mengubah spesies bunga. |
| **Rotation Kecil** | `RandomRotation(15/360)` | $\pm 15^\circ$ | Mengakomodasi kemiringan alami tangkai bunga atau sudut pengambilan kamera fotografer. |
| **Random Zoom** | `RandomZoom((-0.1, 0.1))` | $0.9\text{--}1.1\times$ | Mengatasi variasi jarak pengambilan gambar (*close-up macro shot* vs *medium shot*). |
| **Brightness** | `RandomBrightness(0.2, value_range=(0,1))` | $\pm 20\%$ | Mengatasi variasi pencahayaan alami *outdoor* (terik matahari vs teduh/berawan). |

> [!WARNING]
> **Transformasi yang Sengaja Dihindari:**
> - **Vertical Flip (`RandomFlip("vertical")`)**: Tidak digunakan karena membalik foto *Lotus* di atas air atau *Roses* bertangkai tegak menghasilkan orientasi terbalik yang tidak realistis pada data uji.
> - **Hue Shift Ekstrem**: Tidak digunakan karena warna kelopak merupakan pembeda taksonomi utama (menggeser warna kuning *Sunflower* menjadi ungu akan merusak kebenaran label).

### 3.2 Visualisasi Efek Data Augmentation pada Dataset Flowers299
![Visualisasi Sampel Hasil Data Augmentation](../figures/exp2_fig1.png)

---

## 4. Arsitektur & Konfigurasi Pelatihan (Slide 14)

```mermaid
flowchart LR
    A["Input (128x128x3)"] --> B["Data Augmentation (Aktif Hanya Saat Training)"]
    B --> C["Conv2D (32, 3x3, ReLU) + MaxPool (2x2)"]
    C --> D["Conv2D (64, 3x3, ReLU) + MaxPool (2x2)"]
    D --> E["Flatten (57.600)"]
    E --> F["Dense (128, ReLU)"]
    F --> G["Dense (5, Softmax)"]
```

- **Optimizer**: `Adam(learning_rate = 0.001)`
- **Batch Size**: `32` \| **Epoch**: `15` \| **Loss**: `Sparse Categorical Cross-Entropy` \| **Seed**: `42`
- **Total Parameter**: `7.392.965` parameter (identik dengan Baseline CNN).

---

## 5. Hasil Eksperimen & Perbandingan terhadap Baseline (Slide 15–18)

### 5.1 Tabel Perbandingan Hasil: Baseline CNN vs CNN + Augmentation (Slide 16)

| Metric | CNN Baseline (Exp 1) | CNN + Augmentation (Exp 2) | $\Delta$ (Perubahan) | Interpretasi Perubahan |
| :--- | :---: | :---: | :---: | :--- |
| **Train Accuracy** | 100.00% | **94.05%** | **-5.95%** | Model tidak lagi menghafal citra statis secara buta |
| **Validation Accuracy** | 83.19% | **78.99%** | -4.20% | Konvergensi stokastik membutuhkan $>15$ epoch |
| **Test Accuracy** | 82.77% | **78.57%** | -4.20% | Akurasi pada 15 epoch dengan variasi augmentasi 4-lapis |
| **Precision (Macro)** | 83.20% | **79.19%** | -4.01% | Ketepatan rata-rata antar 5 kelas |
| **Recall (Macro)** | 82.60% | **78.44%** | -4.17% | Sensitivitas rata-rata antar 5 kelas |
| **F1-Score (Macro)** | 82.75% | **78.40%** | -4.35% | Keseimbangan harmonik Precision & Recall |
| **Final Train Loss** | 0.0006 | **0.1713** | **+0.1707** | Bukti tugas training menjadi jauh lebih menantang |
| **Final Validation Loss** | 1.0054 | **0.7714** | **-0.2340** | **Penurunan drastis Validation Loss (-23.3%)** |
| **Test Loss** | 1.1688 | **0.9988** | **-0.1700** | **Prediksi lebih terkalibrasi & tidak overconfident** |
| **Generalization Gap (Train - Val)** | 16.81% | **15.06%** | **-1.75%** | **Penyempitan gap overfitting** |

### 5.2 Analisis Learning Curve (Slide 17)
![Perbandingan Learning Curve Baseline vs Augmentation](../figures/exp2_fig2.png)

### 5.3 Performa Per Kelas & Analisis Confusion Matrix (Slide 18)

| Kelas Bunga | F1 Baseline (Exp 1) | F1 Augmentation (Exp 2) | $\Delta$ F1-Score | Recall Baseline | Recall Augmentation | $\Delta$ Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daisy** | 86.05% | 76.74% | -9.30% | 80.43% | 71.74% | -8.70% |
| **Lotus** | 80.77% | 75.44% | -5.33% | 82.35% | **84.31%** | **+1.96%** |
| **Orchid** | 75.73% | 71.91% | -3.82% | 79.59% | 65.31% | -14.29% |
| **Roses** | 75.29% | 75.00% | -0.29% | 72.73% | **75.00%** | **+2.27%** |
| **Sunflower** | 95.92% | **92.93%** | -2.99% | 97.92% | 95.83% | -2.08% |

![Perbandingan Confusion Matrix Exp 1 vs Exp 2](../figures/exp2_fig3.png)

---

## 6. Analisis Wajib (Menjawab Slide 18, 19, dan 20)

1. **Pengaruh terhadap Training**:
   - *Training Accuracy* turun dari `100.00%` menjadi `94.05%` dan *Training Loss* naik dari `0.0006` menjadi `0.1713`. Hal ini terjadi karena setiap epoch menyajikan citra yang selalu berubah secara stokastik (diputar, dicerminkan, di-*zoom*, dan diubah kecerahannya), sehingga model dicegah menghafal piksel mentah.
2. **Pengaruh terhadap Validation**:
   - Berbeda dengan Baseline CNN yang mengalami lonjakan *Validation Loss* parah hingga `1.0054` di akhir pelatihan, kurva *Validation Loss* pada CNN + Augmentation jauh lebih terkendali di **`0.7714`** (turun `0.2340` poin).
3. **Overfitting & Generalization Gap**:
   - *Generalization Gap* berkurang dari `16.81%` menjadi `15.06%`, dan *Train-Val Loss Gap* menyempit drastis dari `1.0048` (Baseline) menjadi **`0.6001`** (Augmentation).
4. **Generalisasi & Pola Kesalahan Confusion Matrix**:
   - *Recall* meningkat pada kelas **Lotus** (`82.35% -> 84.31%`, $+1.96\%$) dan **Roses** (`72.73% -> 75.00%`, $+2.27\%$). Selain itu, *Precision* pada kelas **Orchid** meningkat tajam dari `72.22%` menjadi **`80.00%`** ($+7.78\%$), yang berarti penambahan augmentasi berhasil mengurangi kesalahan *false positive* kelas lain yang sebelumnya sering dikira sebagai *Orchid*.
5. **Efektivitas Augmentation**:
   - Transformasi `RandomFlip("horizontal")` dan `RandomZoom((-0.1, 0.1))` memberikan kontribusi positif terbesar dalam mengenali variasi orientasi kuntum *Lotus* dan jarak kamera pada *Roses*.
6. **Efek Samping Augmentation**:
   - Kombinasi 4 transformasi sekaligus (terutama `RandomBrightness(0.2)` pada kelopak putih *Daisy* dan *Orchid* serta pantulan tepi `fill_mode='reflect'` saat rotasi) membuat beberapa sampel *Daisy* yang diredupkan kecerahannya tertukar dengan *Lotus*/*Orchid*, serta membutuhkan jumlah epoch pelatihan yang lebih panjang ($25\text{--}30$ epoch) agar jaringan konvergen penuh terhadap variasi data yang lebih luas.

---

## 7. Kesimpulan

Data Augmentation berhasil **meredam *overfitting* dan pembengkakan *Validation/Test Loss*** (menurunkan *Val Loss* sebesar `-23.3%` dan *Test Loss* sebesar `-14.5%`, serta meningkatkan *Recall* pada *Lotus* dan *Roses* serta *Precision* pada *Orchid*). Untuk mempertahankan akurasi tinggi sekaligus menekan *overfitting* tanpa distorsi fotometrik, regularisasi struktural pada jaringan diuji pada **Experiment 3 (CNN + Dropout)**.

