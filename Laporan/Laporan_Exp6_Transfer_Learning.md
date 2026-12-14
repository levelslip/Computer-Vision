# Laporan Eksperimen 6: Transfer Learning 2 Tahap (Feature Extraction & Fine-Tuning) dengan Pre-trained CNN MobileNetV2

**Mata Kuliah:** Computer Vision & Deep Learning  
**Dosen Pengampu:** Nurochman  
**Notebook Eksperimen:** [Flowers299_Exp6_Transfer_Learning.ipynb](../Flowers299_Exp6_Transfer_Learning.ipynb)  
**Referensi Pembanding:** Eksperimen 1 s/d 5 ([Exp 1 Baseline](../Flowers299_Exp1_Baseline_CNN.ipynb), [Exp 2 Data Augmentation](../Flowers299_Exp2_Data_Augmentation.ipynb), [Exp 3 Dropout](../Flowers299_Exp3_Dropout.ipynb), [Exp 4 Batch Normalization](../Flowers299_Exp4_Batch_Normalization.ipynb), [Exp 5 Learning Rate Tuning](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb))

---

## 1. Tujuan Eksperimen & Paradigma Transfer Learning 2 Tahap

1. **Pemanfaatan CNN Pralatih (*Pre-trained CNN*):** Menggunakan arsitektur **MobileNetV2** yang telah dilatih pada **ImageNet-1K** (`1,28 juta` citra, `1.000` kategori objek) untuk mengklasifikasikan 5 spesies bunga pada dataset **Flowers299** (`Daisy`, `Lotus`, `Orchid`, `Roses`, `Sunflower`).
2. **Implementasi Metode Transfer Learning 2 Tahap:**
   - **Tahap 1 — Feature Extraction:** Membekukan (*freeze*) seluruh *convolutional base* `MobileNetV2` (`154 layer`) dan hanya melatih kepala klasifikasi baru (*custom classification head*) dengan `Adam (LR = 0.001)` selama 15 epoch.
   - **Tahap 2 — Fine-Tuning:** Mencairkan (*unfreeze*) layer konvolusi/projeksi tingkat tinggi (`fine_tune_at = 100`, yaitu blok *Inverted Residual* teratas `block_11` s/d `block_16` + `Conv_1`) dan melatih ulang bersama kepala klasifikasi dengan *learning rate* 10× lebih kecil (`Adam, LR = 0.0001`).
3. **Komparasi Komprehensif terhadap Eksperimen 1 s/d 5:** Membandingkan akurasi, presisi, *recall*, *F1-score*, *loss*, *generalization gap*, serta efisiensi jumlah parameter antara jaringan yang dilatih dari nol (*from scratch*) pada Eksperimen 1–5 dan pendekatan *Transfer Learning*.

---

## 2. Arsitektur Model & Rincian Parameter (MobileNetV2 vs Baseline CNN)

```mermaid
flowchart LR
    A["Input Image\n(128x128x3, [0, 1])"] --> B["Data Augmentation\n(Flip, Rot 15°, Zoom 10%)"]
    B --> C["Rescaling Layer\n([0, 1] -> [-1, 1])"]
    C --> D["Pre-trained MobileNetV2\n(154 Layers, 4x4x1280)"]
    D --> E["GlobalAveragePooling2D\n(1280 unit)"]
    E --> F["BatchNorm + Dropout(0.3)\n+ Dense(128, ReLU) + Dropout(0.3)"]
    F --> G["Output Dense\n(5 Kelas, Softmax)"]
```

| Komponen Arsitektur | Baseline CNN (Exp 1–5) | Transfer Learning Tahap 1 (Feature Extraction) | Transfer Learning Tahap 2 (Fine-Tuning) |
| :--- | :---: | :---: | :---: |
| **Backbone Ekstraktor Fitur** | 2 Layer `Conv2D(32, 64)` (*From Scratch*) | `MobileNetV2` (154 Layer, **100% Frozen**) | `MobileNetV2` (Layer `0–99` Frozen, **Layer `100–153` Unfrozen**) |
| **Transisi Spasial ke Vektor** | `Flatten` (`57.600` dimensi) | `GlobalAveragePooling2D` (`1.280` dimensi) | `GlobalAveragePooling2D` (`1.280` dimensi) |
| **Total Parameter Model** | `7.392.965` | **`2.427.717`** (**3,05× lebih hemat!**) | **`2.427.717`** (**3,05× lebih hemat!**) |
| **Trainable Parameters** | `7.392.965` (`100%`) | **`167.173`** (`6.89%`) | **`2.006.789`** (`82.66%`) |
| **Non-Trainable Parameters** | `0` (`0%`) | `2.260.544` (`93.11%`) | `420.928` (`17.34%` — termasuk layer BN internal) |
| **Optimizer & Learning Rate** | `Adam (LR = 1e-3)` | `Adam (LR = 1e-3)` | `Adam (LR = 1e-4)` + `ReduceLROnPlateau` + `EarlyStopping` |

---

## 3. Hasil Eksperimen & Visualisasi Transfer Learning (Tahap 1 vs Tahap 2)

![Kurva Pelatihan 2 Tahap Transfer Learning (Tahap 1 Feature Extraction -> Tahap 2 Fine-Tuning) dan Perbandingan F1-Score Per Kelas](../figures/exp6_fig1.png)

![Perbandingan Confusion Matrix: Baseline CNN (Exp 1) vs Transfer Learning Tahap 1 (Feature Extraction) vs Tahap 2 (Fine-Tuning) beserta Matriks Delta CM](../figures/exp6_fig2.png)

![Komparasi Menyeluruh Eksperimen 1 sampai 6: Test Accuracy, Macro F1-Score, Validation/Test Loss, dan Generalization Gap](../figures/exp6_fig3.png)

![Inspeksi Kualitatif Prediksi Test Set antara Tahap 1 (Feature Extraction) dan Tahap 2 (Fine-Tuning)](../figures/exp6_fig4.png)

---

## 4. Tabel Komparasi Menyeluruh: Eksperimen 1 s/d 5 vs Eksperimen 6 (Transfer Learning)

### 4.1 Perbandingan Metrik Global pada Dataset Flowers299 (`SEED = 42`)

| Eksperimen & Model | Total Parameter | Trainable Params | Train Acc | Val Acc | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Val Loss | Test Loss | Train-Val Gap | Waktu Training |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Baseline CNN** | `7.392.965` | `7.392.965` | `100.00%` | `83.19%` | `82.77%` | `83.20%` | `82.60%` | `82.75%` | `1.0054` | `1.1688` | `16.81%` | `67.86 dtk` |
| **Exp 2: CNN + Data Augmentation** | `7.392.965` | `7.392.965` | `94.05%` | `78.99%` | `78.57%` | `79.19%` | `78.44%` | `78.40%` | `0.7714` | `0.9988` | `15.06%` | `74.12 dtk` |
| **Exp 3: CNN + Dropout (`p = 0.5`)** | `7.392.965` | `7.392.965` | `99.10%` | `84.45%` | `82.77%` | `83.62%` | `82.77%` | `82.76%` | `0.6008` | `0.8264` | `14.64%` | `71.15 dtk` |
| **Exp 4: CNN + BatchNorm** | `7.393.861` | `7.393.413` | `100.00%` | `80.67%` | `78.99%` | `81.37%` | `78.59%` | `79.11%` | `0.6472` | `0.6175` | `19.33%` | `156.29 dtk` |
| **Exp 5: LR Tuning (`LR = 1e-4`)** | `7.392.965` | `7.392.965` | `97.57%` | `78.99%` | `77.73%` | `78.31%` | `77.75%` | `77.93%` | `0.6180` | `0.7103` | `18.58%` | `99.18 dtk` |
| **Exp 6 (Tahap 1): Feature Extraction** | **`2.427.717`** | **`167.173`** | `99.64%` | **`94.54%`** | **`89.92%`** | **`90.49%`** | **`89.84%`** | **`89.93%`** | **`0.1633`** | **`0.3779`** | **`5.10%`** | `66.76 dtk` |
| **Exp 6 (Tahap 2): Fine-Tuning** | **`2.427.717`** | **`2.006.789`** | `100.00%` | **`97.06%`** | **`92.44%`** | **`92.50%`** | **`92.45%`** | **`92.37%`** | **`0.1032`** | **`0.3359`** | **`2.94%`** | `136.40 dtk` |
| **Peningkatan ($\Delta$ Exp 6 T2 vs Exp 1)** | **`-4.965.248` (`-67.2%`)** | **`-5.386.176`** | `+0.00%` | **`+13.87%`** | **`+9.67%`** | **`+9.30%`** | **`+9.85%`** | **`+9.62%`** | **`-0.9022` (`-89.7%`)** | **`-0.8329` (`-71.3%`)** | **`-13.87%`** | `+68.54 dtk` |

### 4.2 Perbandingan F1-Score Per Kelas di Seluruh Eksperimen (`Test Set = 238 Citra`)

| Kelas Bunga | Exp 1 Baseline | Exp 2 Augment | Exp 3 Dropout 0.5 | Exp 4 BatchNorm | Exp 5 LR=1e-4 | Exp 6 Tahap 1 (Feature Extraction) | Exp 6 Tahap 2 (Fine-Tuning) | $\Delta$ (Fine-Tuning vs Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daisy** (`n=46`) | `86.05%` | `76.74%` | `78.00%` | `72.94%` | `79.12%` | `89.80%` | **`93.88%`** (*Recall 100%*) | **`+7.83%`** |
| **Lotus** (`n=51`) | `80.77%` | `75.44%` | `81.72%` | `79.65%` | `73.79%` | `89.11%` | **`92.00%`** | **`+11.23%`** |
| **Orchid** (`n=49`) | `75.73%` | `71.91%` | `77.67%` | `72.73%` | `70.10%` | `88.24%` | **`88.66%`** | **`+12.93%`** |
| **Roses** (`n=44`) | `75.29%` | `75.00%` | `81.48%` | `78.95%` | `75.29%` | `88.89%` | **`89.41%`** | **`+14.12%`** |
| **Sunflower** (`n=48`) | `95.92%` | `92.93%` | `94.95%` | `91.30%` | `91.35%` | `93.62%` | **`97.92%`** | **`+2.00%`** |
| **Macro Average F1** | `82.75%` | `78.40%` | `82.76%` | `79.11%` | `77.93%` | **`89.93%`** | **`92.37%`** | **`+9.62%`** |

---

## 5. Analisis Mendalam

### 5.1 Kontribusi Tahap 1 (*Feature Extraction*) vs Tahap 2 (*Fine-Tuning*)
1. **Efektivitas Tahap 1 (*Feature Extraction*):**
   - Hanya dengan melatih **`167.173` parameter** pada kepala klasifikasi (`6,89%` dari total parameter) selama `66,76 detik`, model langsung menembus **Validation Accuracy `94.54%`** dan **Test Accuracy `89.92%`** (melampaui batas tertinggi model *from-scratch* Eksperimen 1–5 sebesar **`+7.15%`**).
   - Hal ini membuktikan bahwa fitur pralatih ImageNet pada `MobileNetV2` sudah sangat kaya dalam merepresentasikan bentuk kelopak, tepi daun, dan tekstur organik bunga.
2. **Peningkatan Tambahan pada Tahap 2 (*Fine-Tuning*):**
   - Dengan membuka kunci 36 layer konvolusi/projeksi teratas (`fine_tune_at = 100`) dan menurunkan *learning rate* ke `1e-4` (serta menjaga layer `BatchNormalization` internal tetap *frozen*), **Validation Accuracy naik dari `94.54%` ke `97.06%`** (`Val Loss` turun ke **`0.1032`**), sedangkan **Test Accuracy naik `+2.52%` menjadi `92.44%`** dan **Test Loss turun ke `0.3359`**.
   - Pada Confusion Matrix Tahap 2, kelas **Daisy mencapai Recall sempurna `100.00%` (`46/46` benar)**, **Sunflower mencapai `97.92%` (`47/48` benar)**, dan dua kelas tersulit pada Eksperimen 1–5 yaitu **Roses** dan **Orchid** mengalami lonjakan F1-Score terbesar masing-masing **`+14.12%`** (`75.29%` $\rightarrow$ `89.41%`) dan **`+12.93%`** (`75.73%` $\rightarrow$ `88.66%`).

### 5.2 Mengapa Transfer Learning Mengatasi Kelemahan Eksperimen 1 sampai 5?
- **Menghilangkan *Overfitting Bottleneck* `Flatten(57.600)`:** Pada Eksperimen 1–5, koneksi `Flatten(57.600) -> Dense(128)` menyerap `7,37 juta` parameter yang membuat model menghafal posisi piksel statis (`Train-Val Gap = 16.81%`). Penggunaan `GlobalAveragePooling2D` pada `MobileNetV2` memangkas ukuran model menjadi **`2,43 juta` parameter** dan menekan **Train-Val Gap hingga tersisa `2.94%`**.
- **Sinergi Seluruh Teknik Eksperimen 2, 3, 4, dan 5:** Arsitektur Eksperimen 6 menyatukan **Data Augmentation** (Exp 2), **Dropout `0.3`** (Exp 3), **Batch Normalization** (Exp 4), serta **Jadwal Learning Rate Bertingkat `1e-3` $\rightarrow$ `1e-4`** (Exp 5) di atas fondasi representasi fitur pralatih ImageNet.
