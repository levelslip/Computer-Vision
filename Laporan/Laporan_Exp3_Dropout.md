# Laporan Eksperimen 3: CNN + Dropout (Flowers299)

**Mata Kuliah:** Computer Vision & Deep Learning  
**Dosen Pengampu:** Nurochman  
**Notebook Eksperimen:** [Flowers299_Exp3_Dropout.ipynb](../Flowers299_Exp3_Dropout.ipynb)  
**Referensi Pembanding:** [Flowers299_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)

> [!IMPORTANT]
> **Tujuan Utama Experiment 3 (Slide 2):**  
> Menguji apakah penambahan teknik regularisasi **Dropout** pada arsitektur CNN dapat mengurangi *overfitting* dan meningkatkan kemampuan model dalam melakukan generalisasi pada data yang belum pernah dilihat (*unseen data*).

---

## 1. Tujuan Eksperimen & Konsep Dasar Dropout

### 1.1 Tujuan Eksperimen (Slide 3)
1. Menjelaskan konsep matematis dan cara kerja **Dropout** pada *neural network*.
2. Menambahkan layer `Dropout(p)` ke arsitektur CNN setelah layer `Dense(128, activation='relu')`.
3. Melatih CNN dengan konfigurasi yang konsisten terhadap Baseline pada empat variasi *Dropout Rate*: **`0.0` (Baseline), `0.2`, `0.3`, dan `0.5`**.
4. Membandingkan performa **CNN Baseline** vs **CNN + Dropout** beserta penjelasan metode *averaging* (*Macro* vs *Weighted*).
5. Menganalisis hubungan antara *training performance*, *validation performance*, dan kemampuan generalisasi model.

### 1.2 Konsep Dasar Dropout (Slide 4 & 5)
**Dropout** adalah teknik regularisasi struktural yang menonaktifkan sebagian unit neuron secara acak dengan probabilitas $p$ pada setiap *training step*, lalu mengalikan aktivasi neuron yang tersisa dengan faktor skala $\frac{1}{1-p}$ (*Inverted Dropout*):

$$\tilde{h}_i = \begin{cases} \dfrac{r_i \cdot h_i}{1 - p}, & \text{saat Training } (r_i \sim \text{Bernoulli}(1-p)) \\[8pt] h_i, & \text{saat Evaluasi / Testing (Seluruh neuron aktif)} \end{cases}$$

Dengan menonaktifkan sebagian neuron secara acak di setiap mini-batch, jaringan tidak dapat mengandalkan segelintir neuron dominan (*mencegah co-adaptation*) dan dipaksa mempelajari representasi fitur yang terdistribusi dan lebih *robust*.

---

## 2. Arsitektur & Desain Variasi Dropout Rate (Slide 6 & 7)

```mermaid
flowchart LR
    A["Input (128x128x3)"] --> B["Conv2D (32, 3x3) + MaxPool"]
    B --> C["Conv2D (64, 3x3) + MaxPool"]
    C --> D["Flatten (57.600)"]
    D --> E["Dense (128, ReLU)"]
    E --> F["Dropout (p = 0.2 / 0.3 / 0.5)"]
    F --> G["Dense (5, Softmax)"]
```

| Model Eksperimen | Dropout Rate ($p$) | Neuron Aktif per Step | Karakteristik Regularisasi |
| :--- | :---: | :---: | :--- |
| **Baseline CNN (Exp 1)** | `0.0` | 128 neuron (100%) | Tanpa regularisasi (Overfitting pada Dense layer) |
| **CNN + Dropout 0.2** | `0.2` | ~102 neuron (80%) | Regularisasi ringan (*mild regularization*) |
| **CNN + Dropout 0.3** | `0.3` | ~90 neuron (70%) | Regularisasi moderat (*balanced regularization*) |
| **CNN + Dropout 0.5** | `0.5` | ~64 neuron (50%) | Regularisasi kuat (*strong regularization*) |

---

## 3. Hasil Eksperimen (Experimental Results)

### 3.1 Kurva Training vs Validation Accuracy & Loss (Slide 8)
![Perbandingan Kurva Pelatihan Variasi Dropout Rate](../figures/exp3_fig1.png)

### 3.2 Metode Averaging pada Multiclass Classification (Slide 9)
Untuk evaluasi *multiclass* (5 kelas bunga), digunakan dua skema perata-rataan:
- **Macro Average**: $\frac{1}{K}\sum_{k=1}^K M_k$, memberi bobot setara ($\frac{1}{5}$) untuk setiap kelas tanpa memandang ukuran sampel uji.
- **Weighted Average**: $\sum_{k=1}^K \frac{N_k}{N} M_k$, memberi bobot proporsional sesuai jumlah sampel aktual setiap kelas di *Test Set*.

### 3.3 Tabel Hasil Eksperimen Seluruh Variasi Dropout Rate (Slide 7)

| Model | Dropout Rate | Final Train Acc | Final Val Acc | Best Val Acc | Train-Val Gap | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score | Final Train Loss | Final Val Loss | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | `0.0` | 100.00% | 83.19% | 83.61% | 16.81% | **82.77%** | 83.20% | 82.60% | 82.75% | 82.79% | 0.0006 | 1.0054 | 1.1688 |
| **CNN + Dropout 0.2** | `0.2` | 99.01% | 84.03% | 84.87% | 14.97% | 81.93% | 82.84% | 82.06% | 81.95% | 81.91% | 0.0292 | 0.6738 | 0.9374 |
| **CNN + Dropout 0.3** | `0.3` | 99.82% | **85.71%** | **86.13%** | **14.11%** | 82.35% | 82.63% | 82.44% | 82.37% | 82.38% | 0.0126 | 0.7280 | 0.9938 |
| **CNN + Dropout 0.5** | `0.5` | 99.10% | 84.45% | 85.29% | 14.64% | **82.77%** | **83.62%** | **82.77%** | **82.76%** | **82.79%** | 0.0418 | **0.6008** | **0.8264** |

### 3.4 Tabel Perbandingan Experiment 1 dan Experiment 3 (Format Slide 11)

| Metric | Baseline CNN (0.0) | CNN + Dropout (0.3) | Perubahan ($\Delta_{0.3}$) | CNN + Dropout (0.5) | Perubahan ($\Delta_{0.5}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train Accuracy** | 100.00% | 99.82% | -0.18% | 99.10% | **-0.90%** |
| **Validation Accuracy** | 83.19% | **85.71%** | **+2.52%** | **84.45%** | **+1.26%** |
| **Test Accuracy** | 82.77% | 82.35% | -0.42% | **82.77%** | **0.00%** |
| **Precision (Macro)** | 83.20% | 82.63% | -0.57% | **83.62%** | **+0.42%** |
| **Recall (Macro)** | 82.60% | 82.44% | -0.16% | **82.77%** | **+0.16%** |
| **F1-Score (Macro)** | 82.75% | 82.37% | -0.38% | **82.76%** | **+0.01%** |
| **Final Train Loss** | 0.0006 | 0.0126 | +0.0120 | 0.0418 | +0.0412 |
| **Final Val Loss** | 1.0054 | 0.7280 | **-0.2774** | **0.6008** | **-0.4046** |
| **Test Loss** | 1.1688 | 0.9938 | **-0.1750** | **0.8264** | **-0.3424** |

### 3.5 Perbandingan Confusion Matrix & Performa Per Kelas (Slide 10)

| Kelas Bunga | F1 Baseline (0.0) | F1 Dropout 0.2 ($\Delta$) | F1 Dropout 0.3 ($\Delta$) | F1 Dropout 0.5 ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: |
| **Daisy** | 86.05% | 83.87% (-2.18%) | 82.98% (-3.07%) | 78.00% (-8.05%) |
| **Lotus** | 80.77% | 75.51% (-5.26%) | 78.79% (-1.98%) | **81.72% (+0.95%)** |
| **Orchid** | 75.73% | 76.00% (+0.27%) | **79.17% (+3.44%)** | **77.67% (+1.94%)** |
| **Roses** | 75.29% | **79.52% (+4.22%)** | **75.86% (+0.57%)** | **81.48% (+6.19%)** |
| **Sunflower** | **95.92%** | 94.85% (-1.07%) | 95.05% (-0.87%) | 94.95% (-0.97%) |

![Perbandingan Confusion Matrix Variasi Dropout Rate](../figures/exp3_fig2.png)

---

## 4. Interpretasi & Analisis Hasil (Menjawab Slide 10, 12, 13, 14)

### 4.1 Jawaban Pertanyaan Interpretasi (Slide 12 & 13)
1. **Apakah Dropout mengurangi Training Accuracy?**
   - **Ya.** Pada epoch awal hingga menengah (Epoch 4–8), kurva *Training Accuracy* model dengan Dropout berada di bawah Baseline secara konsisten, dan pada akhir Epoch 15 turun dari `100.00%` menjadi `99.01%` (`0.2`), `99.82%` (`0.3`), dan `99.10%` (`0.5`), diikuti kenaikan *Training Loss* dari `0.0006` menjadi `0.0418`.
2. **Apakah Validation Accuracy meningkat?**
   - **Ya, meningkat di seluruh variasi Dropout!** *Final Validation Accuracy* naik dari **`83.19%`** (Baseline) menjadi **`84.03%`** (Dropout 0.2), **`85.71%`** (Dropout 0.3, dengan *Best Val Acc* mencapai **`86.13%`**), dan **`84.45%`** (Dropout 0.5). Hal ini sesuai dengan pola pada **Slide 13 (*Interpretasi yang Diharapkan*)**.
3. **Apakah Validation Loss menjadi lebih stabil?**
   - **Sangat jelas.** Pada Baseline, *Validation Loss* membengkak hingga `1.0054`. Dengan `Dropout(0.5)`, *Validation Loss* tertahan stabil di **`0.6008`** (turun `-40.2%`!).
4. **Apakah gap antara Training dan Validation performance berkurang?**
   - **Ya.** *Train-Val Accuracy Gap* menyempit dari **`16.81%`** (Baseline) menjadi **`14.11%`** (Dropout 0.3) dan **`14.64%`** (Dropout 0.5).
5. **Apakah Test Performance meningkat?**
   - Pada `Dropout(0.5)`, **Macro Precision meningkat ke 83.62%** ($+0.42\%$), **Macro Recall meningkat ke 82.77%** ($+0.16\%$), **Macro F1-Score meningkat ke 82.76%**, dan **Test Loss membaik drastis dari `1.1688` menjadi `0.8264`** ($\Delta = -0.3424$).
6. **Apakah Dropout terlalu kuat sehingga menyebabkan Underfitting?**
   - Pada rentang $0.2\text{--}0.5$, tidak terjadi *underfitting* karena lapisan `Dense(128)` memiliki kapasitas besar ($7.37$ juta parameter). Namun pada Epoch 1–3 untuk `Dropout(0.5)`, *Training Accuracy* sempat berada di bawah *Validation Accuracy* karena separuh neuron dimatikan selama training.

### 4.2 Jawaban Pertanyaan Confusion Matrix (Slide 10)
- **Kelas paling mudah dikenali**: **Sunflower** (F1-Score `94.95%`–`95.92%`).
- **Kelas yang mengalami perbaikan terbesar karena Dropout**: Kelas tersulit pada Baseline, yaitu **Roses** (F1-Score melonjak **+6.19%** dari `75.29%` menjadi **`81.48%`** pada Dropout 0.5), **Orchid** (F1-Score naik **+3.44%** pada Dropout 0.3 dan **+1.94%** pada Dropout 0.5), serta **Lotus** (F1-Score naik **+0.95%** pada Dropout 0.5).

> [!TIP]
> **Hal yang Perlu Diwaspadai (Slide 14):**
> - **Dropout terlalu kecil (`0.2`)**: Efek regularisasi masih lemah pada koneksi `Flatten -> Dense` berukuran jutaan parameter.
> - **Dropout optimal (`0.3` – `0.5`)**: Memberikan titik keseimbangan terbaik antara peningkatan *Validation Accuracy* (`85.71%` pada `0.3`) dan stabilitas *Validation/Test Loss* terendah (`0.6008` / `0.8264` pada `0.5`).

