# Laporan Eksperimen 1: Baseline CNN (Flowers299)

**Mata Kuliah:** Computer Vision & Deep Learning  
**Dosen Pengampu:** Nurochman  
**Notebook Referensi:** [Flowers299_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
**Notebook Pendahulu (EDA):** [Flowers299_Exploratory_Data_Analysis.ipynb](../Flowers299_Exploratory_Data_Analysis.ipynb)

> [!IMPORTANT]
> **Prinsip Utama Experiment 1 (Baseline CNN):**
> 1. *Rule 1 — Baseline harus sederhana:* Tidak menggunakan teknik regularisasi lanjutan atau augmentasi data pada eksperimen pertama.
> 2. *Rule 2 — Semua keputusan harus dicatat:* Seluruh parameter dan pembagian data didokumentasikan secara ketat agar *reproducible*.
> 3. *Rule 3 — Baseline adalah pembanding, bukan tujuan akhir:* Menjadi titik acuan (*reference point*) yang konsisten bagi Eksperimen 2, 3, 4, dan 5.

---

## 1. Tujuan Eksperimen (Experiment Objective)

1. Mengimplementasikan arsitektur **Simple CNN 2-Layer** tanpa regularisasi struktural maupun augmentasi data untuk klasifikasi citra bunga.
2. Menetapkan protokol eksperimen awal secara rasional berdasarkan temuan *Exploratory Data Analysis* (EDA).
3. Melatih model pada *Training Set* (70%) dan memantau dinamika konvergensi pada *Validation Set* (15%).
4. Mengevaluasi performa generalisasi secara objektif pada *Unseen Test Set* (15%) menggunakan metrik **Accuracy, Precision, Recall, F1-Score**, serta **Confusion Matrix**.
5. Mendiagnosis perilaku model (*underfitting* vs *overfitting*) sebagai dasar perancangan eksperimen optimisasi berikutnya.

---

## 2. Dataset & Preprocessing

### 2.1 Spesifikasi Dataset Terpilih
Berdasarkan hasil pembersihan data pada tahap EDA (menghapus citra *corrupt* berdimensi $< 50$ piksel serta duplikat *bitwise* MD5), dipilih **5 kelas bunga representatif** dengan variasi morfologi dan warna yang kontras:

| Indeks Label | Nama Kelas | Famili Taksonomi | Total Citra | Train (70%) | Val (15%) | Test (15%) | Proporsi Kelas |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **Daisy** | *Asteraceae* | 306 | 214 | 46 | 46 | 19.3% |
| `1` | **Lotus** | *Nelumbonaceae* | 339 | 237 | 51 | 51 | 21.4% |
| `2` | **Orchid** | *Orchidaceae* | 327 | 229 | 49 | 49 | 20.6% |
| `3` | **Roses** | *Rosaceae* | 290 | 203 | 43 | 44 | 18.3% |
| `4` | **Sunflower** | *Asteraceae* | 323 | 226 | 49 | 48 | 20.4% |
| **Total** | **5 Kelas** | — | **1.585** | **1.109** | **238** | **238** | **100.0%** |

### 2.2 Pipeline Preprocessing
- **Image Resizing**: Seluruh citra di-*resize* menggunakan interpolasi *bilinear* ke dimensi seragam **$128 \times 128 \times 3$ (RGB)**.
- **Normalisasi Piksel**: Intensitas piksel diskalakan secara linear dari $[0, 255]$ ke rentang **`float32` $[0.0, 1.0]$** dengan membagi nilai piksel terhadap $255.0$.
- **Stratified Splitting**: Pembagian 70% Train / 15% Validation / 15% Test menggunakan `SEED = 42` dengan stratifikasi label kelas.
- **Data Augmentation**: **Tidak digunakan** pada Baseline CNN.

---

## 3. Arsitektur Baseline CNN & Konfigurasi Training

```mermaid
flowchart LR
    A["Input Layer (128x128x3)"] --> B["Conv2D (32, 3x3, ReLU)"]
    B --> C["MaxPooling2D (2x2)"]
    C --> D["Conv2D (64, 3x3, ReLU)"]
    D --> E["MaxPooling2D (2x2)"]
    E --> F["Flatten (57.600 unit)"]
    F --> G["Dense (128, ReLU)"]
    G --> H["Output Dense (5, Softmax)"]
```

### 3.1 Rincian Layer & Parameter Arsitektur
| Layer | Tipe Layer | Output Shape | Jumlah Parameter | Keterangan |
| :--- | :--- | :---: | :---: | :--- |
| `conv2d_1` | `Conv2D(32, 3x3, ReLU)` | `(None, 126, 126, 32)` | $896$ | Ekstraksi fitur tepi & warna dasar |
| `maxpool_1` | `MaxPooling2D(2x2)` | `(None, 63, 63, 32)` | $0$ | Reduksi dimensi spasial faktor 2 |
| `conv2d_2` | `Conv2D(64, 3x3, ReLU)` | `(None, 61, 61, 64)` | $18.496$ | Ekstraksi tekstur kelopak menengah |
| `maxpool_2` | `MaxPooling2D(2x2)` | `(None, 30, 30, 64)` | $0$ | Reduksi dimensi spasial faktor 2 |
| `flatten` | `Flatten` | `(None, 57600)` | $0$ | Vektorisasi *feature map* $30 \times 30 \times 64$ |
| `dense_128` | `Dense(128, ReLU)` | `(None, 128)` | $7.372.928$ | **99.73% dari total parameter model** |
| `output_layer` | `Dense(5, Softmax)` | `(None, 5)` | $645$ | Distribusi probabilitas 5 kelas bunga |
| **Total** | — | — | **7.392.965** | *Trainable*: 7.392.965 \| *Non-trainable*: 0 |

### 3.2 Konfigurasi Pelatihan (Experimental Protocol)
- **Optimizer**: `Adam` (*Adaptive Moment Estimation*)
- **Learning Rate**: `0.001` ($10^{-3}$)
- **Batch Size**: `32`
- **Jumlah Epoch**: `15 Epoch` (Waktu pelatihan: `88.14 detik` pada notebook asli / `67.86 detik` pada *benchmark* komparasi)
- **Loss Function**: `Sparse Categorical Cross-Entropy`

---

## 4. Hasil Eksperimen (Experimental Results)

### 4.1 Perkembangan Kurva Training vs Validation per Epoch

| Epoch | Train Accuracy | Validation Accuracy | Train Loss | Validation Loss | Status Dinamika Model |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 50.14% | 65.97% | 1.3887 | 0.9802 | Fase inisialisasi fitur awal |
| **3** | 74.84% | 70.17% | 0.6952 | 0.7403 | Konvergensi awal seimbang |
| **5** | 92.79% | 78.99% | 0.2281 | 0.6342 | Mulai muncul *accuracy gap* |
| **6** | 96.48% | 80.67% | 0.1359 | **0.6038** | **Titik Validation Loss terendah** |
| **10** | 99.64% | **83.61%** | 0.0242 | 0.8036 | **Titik Validation Accuracy tertinggi** |
| **11** | **100.00%** | 82.77% | 0.0059 | 0.8649 | *Memorization* penuh pada data latih |
| **15** | **100.00%** | **83.19%** | **0.0006** | **1.0054** | **Overfitting nyata (Val Loss naik +66.5%)** |

![Kurva Hasil Pelatihan Baseline CNN](../figures/exp1_fig1.png)

### 4.2 Evaluasi Metrik pada Test Set (238 Citra Unseen)

| Metrik Evaluasi | Nilai |
| :--- | :---: |
| **Test Loss** | **1.1688** |
| **Test Accuracy** | **82.77%** |
| **Precision (Macro Average)** | **83.20%** |
| **Recall (Macro Average)** | **82.60%** |
| **F1-Score (Macro Average)** | **82.75%** |
| **Precision (Weighted Average)** | **83.12%** |
| **Recall (Weighted Average)** | **82.77%** |
| **F1-Score (Weighted Average)** | **82.79%** |

### 4.3 Performa Per Kelas & Confusion Matrix pada Test Set

| Kelas Bunga | Precision | Recall (Sensitivitas) | F1-Score | Support (Jumlah Uji) | Catatan Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Daisy** | 92.50% | 80.43% | 86.05% | 46 | *Precision* sangat tinggi, jarang menghasilkan *false positive* |
| **Lotus** | 79.25% | 82.35% | 80.77% | 51 | Performa stabil, sebagian tertukar dengan *Orchid* & *Roses* |
| **Orchid** | 72.22% | 79.59% | 75.73% | 49 | *Precision* terendah (banyak *false positive* dari kelas lain) |
| **Roses** | 78.05% | 72.73% | 75.29% | 44 | *Recall* & *F1-Score* terendah akibat variasi warna kelopak |
| **Sunflower** | **94.00%** | **97.92%** | **95.92%** | 48 | **Kelas paling mudah dikenali** (47 dari 48 citra benar) |

![Confusion Matrix Baseline CNN](../figures/exp1_fig2.png)

![Inspeksi Kualitatif Prediksi Benar vs Salah Baseline CNN](../figures/exp1_fig3.png)

---

## 5. Analisis Hasil (Result Analysis)

1. **Kinerja Dasar yang Kuat namun Overconfident**:
   - Arsitektur sederhana 2-layer CNN berhasil mencapai **Test Accuracy 82.77%** (jauh di atas tebakan acak 5 kelas sebesar $20\%$).
2. **Diagnosis Overfitting Klasik**:
   - Sejak Epoch 7 hingga Epoch 15, *Training Loss* turun mendekati nol mutlak (`0.0006`) dengan *Training Accuracy* `100.00%`, sedangkan *Validation Accuracy* tertahan di `83.19%` (**Generalization Gap = 16.81%**) dan *Validation Loss* membengkak dari `0.6038` menjadi `1.0054` (*Test Loss* mencapai `1.1688`).
   - Penyebab utamanya adalah besarnya kapasitas parameter pada koneksi `Flatten(57.600) -> Dense(128)` ($7.37$ juta parameter) tanpa adanya **Data Augmentation**, **Dropout**, maupun **Batch Normalization**.
3. **Kaitan dengan Temuan EDA**:
   - Kelas **Orchid** dan **Roses** memiliki polimorfisme warna intra-kelas yang tinggi (merah muda, putih, kuning, ungu) serta *background clutter* dedaunan, sehingga tanpa augmentasi data, filter konvolusi dasar mudah terkecoh antar kedua kelas tersebut.

---

## 6. Kesimpulan & Peta Jalan Eksperimen Lanjutan

Baseline CNN telah menetapkan titik acuan yang valid (**Test Acc: 82.77%**, **Macro F1: 82.75%**, **Val Loss: 1.0054**, **Test Loss: 1.1688**, **Train-Val Gap: 16.81%**). Masalah utama berupa *overfitting* dan *loss rebound* diuji solusinya secara bertahap pada:
- **Experiment 2**: Regularisasi berbasis data dengan **Data Augmentation** ([Flowers299_Exp2_Data_Augmentation.ipynb](../Flowers299_Exp2_Data_Augmentation.ipynb)).
- **Experiment 3**: Regularisasi struktural dengan **Dropout** ([Flowers299_Exp3_Dropout.ipynb](../Flowers299_Exp3_Dropout.ipynb)).
- **Experiment 4**: Normalisasi aktivasi internal dengan **Batch Normalization** ([Flowers299_Exp4_Batch_Normalization.ipynb](../Flowers299_Exp4_Batch_Normalization.ipynb)).
- **Experiment 5**: Optimisasi langkah gradien dengan **Learning-Rate Tuning** ([Flowers299_Exp5_Learning_Rate_Tuning.ipynb](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb)).

