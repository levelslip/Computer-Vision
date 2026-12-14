# Laporan Eksperimen 4: Evaluasi Pengaruh Batch Normalization pada CNN

**Mata Kuliah:** Pengolahan Citra Digital (Pertemuan 5 — Tugas Eksperimen 4)  
**Dosen Pengampu:** Nurochman  
**Notebook Referensi:** [Flowers299_Exp4_Batch_Normalization.ipynb](../Flowers299_Exp4_Batch_Normalization.ipynb)  
**Baseline Referensi:** [Flowers299_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  

---

## 1. Tujuan & Hipotesis Eksperimen

Eksperimen 4 bertujuan menguji bagaimana penambahan lapisan **Batch Normalization (BN)** pada arsitektur *Convolutional Neural Network* (CNN) memengaruhi kecepatan konvergensi, stabilitas kurva *loss*, kalibrasi probabilitas prediksi, serta generalisasi akurasi pada dataset **Flowers-299** (5 kelas: `Daisy`, `Lotus`, `Orchid`, `Roses`, `Sunflower`).

> [!IMPORTANT]
> **Kontrol Variabel Eksperimen (Fair Comparison):**  
> Seluruh konfigurasi di luar penambahan lapisan `BatchNormalization()` dijaga **100% identik** dengan Eksperimen 1 (Baseline CNN):
> - **Split Data:** Stratified 70% Train (`1.109` citra) / 15% Validation (`238` citra) / 15% Test (`238` citra) dengan `SEED = 42`.
> - **Preprocessing:** Resize `128×128×3` RGB, normalisasi piksel `[0, 1]`, tanpa *Data Augmentation* dan tanpa *Dropout*.
> - **Hyperparameter Training:** Optimizer `Adam (lr = 0.001)`, Loss `Categorical Crossentropy`, `Batch Size = 32`, `Epochs = 15`.

---

## 2. Mekanisme Kerja & Penempatan Batch Normalization (Slide 7)

### 2.1 Cara Kerja Matematis Batch Normalization
Pada setiap *mini-batch* $\mathcal{B} = \{x_1, \dots, x_m\}$ berukuran $m = 32$, `BatchNormalization` menormalkan nilai pra-aktivasi (*logit* konvolusi maupun *dense*) per kanal fitur menggunakan empat langkah:

1. **Hitung rata-rata mini-batch ($\mu_{\mathcal{B}}$):**
   $$\mu_{\mathcal{B}} = \frac{1}{m} \sum_{i=1}^{m} x_i$$
2. **Hitung varians mini-batch ($\sigma_{\mathcal{B}}^2$):**
   $$\sigma_{\mathcal{B}}^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2$$
3. **Normalisasi ke distribusi zero-mean, unit-variance ($\hat{x}_i$):**
   $$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$$
4. **Transformasi *Scale* ($\gamma$) dan *Shift* ($\beta$) yang dapat dipelajari (*trainable*):**
   $$y_i = \gamma \hat{x}_i + \beta$$

Selama fase **Training**, layer BN menggunakan statistik $\mu_{\mathcal{B}}$ dan $\sigma_{\mathcal{B}}^2$ dari *mini-batch* aktif sembari memperbarui *moving average* (`moving_mean`) dan `moving_variance`. Selama fase **Inference (Validation/Test)**, layer BN membekukan statistik dan menggunakan *moving average* populasi untuk menjaga determinisme prediksi.

### 2.2 Perbandingan Arsitektur (Baseline vs CNN + Batch Normalization)
Sesuai kaidah konvensi kanonik Ioffe & Szegedy (2015), `BatchNormalization` disisipkan **setelah operasi linier (`Conv2D` / `Dense`) dan sebelum fungsi aktivasi `ReLU`**:

```mermaid
flowchart LR
    subgraph Baseline["Eksperimen 1: Baseline CNN (7.392.965 params)"]
        B1["Input 128x128x3"] --> B2["Conv2D(32, 3x3) + ReLU"]
        B2 --> B3["MaxPool(2x2)"]
        B3 --> B4["Conv2D(64, 3x3) + ReLU"]
        B4 --> B5["MaxPool(2x2)"]
        B5 --> B6["Flatten (57.600)"]
        B6 --> B7["Dense(128) + ReLU"]
        B7 --> B8["Dense(5, Softmax)"]
    end

    subgraph BNModel["Eksperimen 4: CNN + BatchNorm (7.393.861 params)"]
        N1["Input 128x128x3"] --> N2["Conv2D(32, 3x3) -> BN -> ReLU"]
        N2 --> N3["MaxPool(2x2)"]
        N3 --> N4["Conv2D(64, 3x3) -> BN -> ReLU"]
        N4 --> N5["MaxPool(2x2)"]
        N5 --> N6["Flatten (57.600)"]
        N6 --> N7["Dense(128) -> BN -> ReLU"]
        N7 --> N8["Dense(5, Softmax)"]
    end
```

### 2.3 Rincian Penambahan Parameter (`+896` Parameter)
Setiap unit/kanal $C$ pada `BatchNormalization` memiliki 4 parameter: $\gamma$ (*scale*, trainable), $\beta$ (*shift*, trainable), `moving_mean` (non-trainable), dan `moving_variance` (non-trainable):

| Layer Batch Normalization | Jumlah Kanal ($C$) | Trainable ($\gamma, \beta$) | Non-Trainable ($\mu, \sigma^2$) | Total Parameter BN |
| :--- | :---: | :---: | :---: | :---: |
| `bn_conv1` (setelah `Conv2D(32)`) | 32 | $2 \times 32 = 64$ | $2 \times 32 = 64$ | **128** |
| `bn_conv2` (setelah `Conv2D(64)`) | 64 | $2 \times 64 = 128$ | $2 \times 64 = 128$ | **256** |
| `bn_dense1` (setelah `Dense(128)`) | 128 | $2 \times 128 = 256$ | $2 \times 128 = 256$ | **512** |
| **Total Overhead BN** | **224 kanal** | **448 parameter** | **448 parameter** | **896 parameter (+0.012%)** |

---

## 3. Tabel Perbandingan Hasil Eksperimen (Slide 8)

Berikut adalah hasil kuantitatif lengkap pada keseluruhan 15 indikator yang diwajibkan pada Slide 8:

| No | Metrik / Aspek Evaluasi | CNN Tanpa BN (Baseline Exp 1) | CNN Dengan BN (Exp 4) | Selisih ($\Delta$) / Perbandingan |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Train Accuracy** (Final Epoch 15) | `100.00%` | `100.00%` | `+0.00%` (Keduanya konvergen 100% di data latih) |
| 2 | **Validation Accuracy** (Final / Peak) | `83.19%` (Peak: `83.61%`) | `80.67%` (Peak: `80.67%`) | `-2.52%` |
| 3 | **Test Accuracy** | `82.77%` | `78.99%` | `-3.78%` |
| 4 | **Precision** (Macro / Weighted) | `83.20%` / `83.29%` | `81.37%` / `81.00%` | `-1.83%` (Macro) / `-2.29%` (Weighted) |
| 5 | **Recall** (Macro / Weighted) | `82.60%` / `82.77%` | `78.59%` / `78.99%` | `-4.02%` (Macro) / `-3.78%` (Weighted) |
| 6 | **F1-Score** (Macro / Weighted) | `82.75%` / `82.89%` | `79.11%` / `79.15%` | `-3.64%` (Macro) / `-3.74%` (Weighted) |
| 7 | **Train Loss** (Final Epoch 15) | `0.0006` | `0.0019` | `+0.0013` |
| 8 | **Validation Loss** (Final / Min) | `1.0054` (Min: `0.6038`) | **`0.6472`** (Min: `0.6472`) | **`-0.3582`** (Penurunan drastis *overconfidence*) |
| 9 | **Test Loss** | `1.1688` | **`0.6175`** | **`-0.5513`** (**47.2% lebih rendah** dari Baseline!) |
| 10 | **Kecepatan Konvergensi** | Mencapai Train Acc >94% di **Epoch 6** | Mencapai Train Acc >94% di **Epoch 3** | **2× lebih cepat** di fase awal pelatihan |
| 11 | **Stabilitas Training** | *Val loss* meledak naik (`0.6038` → `1.0054`) pasca Epoch 6 | *Val loss* terkendali di kisaran `0.64–0.73` pada akhir epoch | Jauh lebih terkalibrasi di epoch lanjut |
| 12 | **Indikasi Overfitting** | Overfitting tajam pada metrik *loss* (Gap Loss = `1.0048`) | Gap akurasi `19.33%`, namun Gap Loss turun ke `0.6453` | Overfitting probabilitas (*logit explosion*) teredam |
| 13 | **Waktu Training per Epoch & Total** | `~4.52s / epoch` (`67.86 detik` total) | `~10.42s / epoch` (`156.29 detik` total) | `+88.43 detik` (`2.30×` durasi Baseline) |
| 14 | **Jumlah Parameter Model** | `7.392.965` (`100%` trainable) | `7.393.861` (`7.393.413` trainable, `448` non-trainable) | `+896 parameter` (`+0.012%`) |
| 15 | **Observasi Lain (Per-Class F1)** | `Sunflower` tertinggi (`95.92%`), `Roses` terendah (`75.29%`) | Kelas `Roses` **naik `+3.65%`** (`78.95%`), namun `Daisy` turun `-13.11%` | BN memperbaiki presisi kelas `Roses` (`93.75%`) |

### Perbandingan Metrik Per Kelas pada Test Set (`238` Citra)

| Kelas Bunga | Precision Baseline | Precision + BN | Recall Baseline | Recall + BN | F1-Score Baseline | F1-Score + BN | Selisih F1 ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daisy** (`n=46`) | `87.80%` | `79.49%` | `84.44%` | `67.39%` | `86.05%` | `72.94%` | `-13.11%` |
| **Lotus** (`n=51`) | `79.25%` | `72.58%` | `82.35%` | `88.24%` | `80.77%` | `79.65%` | `-1.12%` |
| **Orchid** (`n=49`) | `72.22%` | `65.57%` | `79.59%` | `81.63%` | `75.73%` | `72.73%` | `-3.00%` |
| **Roses** (`n=44`) | `82.05%` | **`93.75%`** | `69.57%` | `68.18%` | `75.29%` | **`78.95%`** | **`+3.65%`** |
| **Sunflower** (`n=48`) | `94.74%` | **`95.45%`** | `97.92%` | `87.50%` | `95.92%` | `91.30%` | `-4.62%` |

---

## 4. Visualisasi Kurva Pelatihan & Confusion Matrix

![Perbandingan Learning Curves (Accuracy & Loss) serta Per-Class F1-Score antara Baseline CNN (Exp 1) dan CNN + Batch Normalization (Exp 4)](../figures/exp4_fig1.png)

![Perbandingan Confusion Matrix Baseline CNN vs CNN + Batch Normalization beserta Matriks Selisih Prediksi (Delta CM)](../figures/exp4_fig2.png)

---

## 5. Jawaban 12 Pertanyaan Analisis (Slide 9)

### 1. Apakah model dengan Batch Normalization konvergen lebih cepat dibanding model tanpa Batch Normalization?
**Ya, secara signifikan pada data latih.** Pada kurva *Train Accuracy*, model dengan Batch Normalization melesat dari `62.67%` (Epoch 1) ke **`86.02%` (Epoch 2)** dan **`94.77%` (Epoch 3)**, serta mencapai **`99.55%` pada Epoch 5**. Sebaliknya, Baseline CNN tanpa BN baru mencapai `69.43%` di Epoch 2, `77.73%` di Epoch 3, dan membutuhkan hingga **Epoch 6–7** untuk melampaui `95%`. Normalisasi gradien membuat *step* efektif Adam jauh lebih agresif di awal pelatihan.

### 2. Apakah kurva training dan validation menjadi lebih stabil setelah menggunakan Batch Normalization?
Pada paruh akhir pelatihan (**Epoch 8–15**), kurva **Validation Loss** dengan BN jauh lebih terkendali (`0.6472` di Epoch 15) dibandingkan Baseline yang mengalami inflasi *loss* eksponensial dari `0.6038` menjadi `1.0054`. Namun, pada **Epoch 1 hingga 5**, kurva *Validation Accuracy* dan *Validation Loss* BN menunjukkan fluktuasi sementara (mis. *Val Loss* sempat menyentuh `1.39` di Epoch 1 dan `0.94` di Epoch 5). Hal ini disebabkan oleh belum stabilnya *exponential moving average* (`momentum=0.99`) pada `moving_mean` dan `moving_variance` di epoch-epoch awal sementara bobot konvolusi berubah sangat cepat.

### 3. Apakah Batch Normalization meningkatkan validation accuracy dan test accuracy?
**Tidak pada eksperimen dengan `LR = 0.001` tanpa regularisasi pendamping ini.** *Validation Accuracy* turun tipis sebesar **`-2.52%`** (`83.19%` $\rightarrow$ `80.67%`) dan *Test Accuracy* turun **`-3.78%`** (`82.77%` $\rightarrow$ `78.99%`). Penyebab utamanya adalah kepala klasifikasi yang sangat besar (`Flatten 57.600` $\rightarrow$ `Dense 128` = `7,37M` parameter) yang dengan adanya BN mampu menghafal 1.109 citra latih terlalu cepat (sejak Epoch 4–5), sehingga fitur warna/tekstur halus pada kelas `Daisy` mengalami sedikit *shift* distribusi terhadap statistik *moving average* saat dievaluasi di *test set*.

### 4. Bagaimana pengaruh Batch Normalization terhadap precision, recall, dan F1-score?
Secara agregat makro, **Precision** hanya turun tipis `-1.83%` (`83.20%` $\rightarrow$ `81.37%`), sedangkan **Recall** turun `-4.02%` (`82.60%` $\rightarrow$ `78.59%`) dan **F1-Score Macro** turun `-3.64%` (`82.75%` $\rightarrow$ `79.11%`). Namun secara spesifik per kelas, BN justru **meningkatkan Precision kelas `Roses` secara drastis dari `82.05%` menjadi `93.75%` (`+11.70%`)**, yang mendorong kenaikan F1-Score `Roses` sebesar **`+3.65%`** (`75.29%` $\rightarrow$ `78.95%`), serta menaikkan Recall `Lotus` dari `82.35%` ke `88.24%`.

### 5. Apakah penggunaan Batch Normalization membantu mengurangi overfitting?
Batch Normalization memberikan efek **regularisasi implisit pada skala logit (probabilitas)**, namun **tidak mencegah memorisasi kapasitas parameter**. Terbukti:
- Dari sisi **Akurasi**, kedua model sama-sama mencapai `100.00%` *Train Accuracy*, sehingga *accuracy gap* masih lebar (`19.33%`).
- Namun dari sisi **Loss (Kalibrasi Keyakinan)**, BN memangkas **Validation Loss sebesar `-35.6%`** (`1.0054` $\rightarrow$ `0.6472`) dan **Test Loss sebesar `-47.2%`** (`1.1688` $\rightarrow$ `0.6175`). Artinya, ketika model BN melakukan kesalahan klasifikasi pada data uji, model tidak memberikan prediksi yang *overconfident* (logit ekstrem) seperti pada Baseline CNN.

### 6. Bagaimana pengaruh Batch Normalization terhadap waktu training per epoch?
Waktu rata-rata per epoch meningkat dari **`4.52 detik/epoch`** (`67.86 detik` total) menjadi **`10.42 detik/epoch`** (`156.29 detik` total), atau bertambah **`+88.43 detik` (`+130.3%`)**. Meskipun jumlah parameter hanya bertambah `896` (`+0.012%`), layer `BatchNormalization` mengharuskan komputasi reduksi *mean* dan *variance* pada seluruh elemen tensor spasial (`126×126×32 = 508.032` elemen di blok 1 dan `61×61×64 = 238.144` elemen di blok 2) serta pembaruan *moving statistics* pada setiap *step* mini-batch.

### 7. Mengapa Batch Normalization dapat mempercepat proses belajar pada jaringan saraf?
1. **Reduksi *Internal Covariate Shift* & *Landscape Smoothing*:** Sebagaimana dibuktikan oleh Santurkar et al. (2018), BN membuat permukaan *loss function* jauh lebih mulus (*Lipschitz-continuous*), sehingga gradien menjadi lebih prediktif dan tidak mudah terjebak di *saddle points*.
2. **Pencegahan Saturasi & *Dead ReLU*:** Dengan menormalkan input sebelum `ReLU` ke sekitar rata-rata $0$ dan varians $1$ (ditambah $\beta$), sekitar separuh aktivasi tetap berada di rezim aktif positif dan tidak meledak ke nilai ribuan yang memicu ketidakstabilan pembaruan bobot.

### 8. Bagaimana perbedaan perilaku Batch Normalization saat training dan saat inference/testing?
- **Saat Training (`training=True`):** Layer BN menghitung $\mu_{\mathcal{B}}$ dan $\sigma_{\mathcal{B}}^2$ secara langsung dari 32 sampel di dalam *mini-batch* saat itu. Karena komposisi tiap *mini-batch* diacak (*shuffled*), statistik ini mengandung *stochastic noise* kecil yang berfungsi sebagai regularizer, sembari meng-update variabel non-trainable:
  $$\text{moving\_mean} \leftarrow 0.99 \cdot \text{moving\_mean} + 0.01 \cdot \mu_{\mathcal{B}}$$
- **Saat Inference/Testing (`training=False`):** Layer BN **tidak lagi menghitung statistik batch uji**, melainkan menggunakan `moving_mean` dan `moving_variance` populasi yang telah dikumpulkan selama training. Dengan demikian, prediksi 1 gambar tunggal bersifat **100% deterministik** dan tidak bergantung pada gambar lain di dalam *batch*.

### 9. Apakah terdapat perubahan pola kesalahan klasifikasi pada confusion matrix?
**Ya, terlihat jelas pada matriks $\Delta\text{CM} = \text{CM}_{\text{BN}} - \text{CM}_{\text{Base}}$:**
- **Perbaikan pada `Roses` dan `Lotus`:** Benar prediksi (*True Positive*) pada `Lotus` bertambah **`+3` sampel** (`42` $\rightarrow$ `45` dari 51) dan pada `Roses` bertambah **`+1` sampel** (`30` di diagonal). Kebocoran prediksi palsu ke kelas `Roses` (*False Positive*) turun drastis dari `7` kasus pada Baseline menjadi hanya **`2` kasus** pada CNN + BN.
- **Pergeseran pada `Daisy`:** Pada CNN + BN, sejumlah citra `Daisy` yang memiliki kelopak putih-merah muda atau pencahayaan kontras tinggi bergeser prediksinya ke `Lotus` (`+3`) dan `Orchid` (`+5`). Hal ini terjadi karena normalisasi per-kanal mengurangi ketergantungan model pada intensitas kecerahan absolut yang sebelumnya menjadi ciri pembeda utama `Daisy`.

### 10. Apakah semua kelas mengalami peningkatan performa yang sama?
**Tidak.** Efek Batch Normalization bersifat asimetris antar kelas:
- Kelas dengan variasi intra-kelas tinggi dan kemiripan warna seperti **`Roses`** justru meraih kenaikan F1-Score tertinggi (**`+3.65%`**), diikuti oleh `Lotus` yang meraih kenaikan Recall **`+5.89%`** (`82.35%` $\rightarrow$ `88.24%`).
- Sebaliknya, kelas **`Daisy`** mengalami penurunan F1-Score terbesar (`-13.11%`) karena penurunan Recall dari `84.44%` ke `67.39%`, sementara `Sunflower` tetap menjadi kelas dengan performa terbaik secara absolut (`F1 = 91.30%`, `Precision = 95.45%`).

### 11. Dalam kondisi seperti apa Batch Normalization sangat direkomendasikan?
1. **Arsitektur CNN Dalam (*Deep Networks* $\ge 5$ blok konvolusi / ResNet / MobileNet):** Di mana pergeseran skala aktivasi antar layer dapat menyebabkan *vanishing* atau *exploding gradients*.
2. **Saat Menggunakan Learning Rate yang Lebih Besar atau Jadwal *Warmup/Decay*:** BN menjaga stabilitas gradien ketika `LR` dinaikkan untuk mempercepat konvergensi.
3. **Ketika Kalibrasi Probabilitas (*Low Test Loss*) Sangat Penting:** Misalnya pada sistem pendukung keputusan medis atau *autonomous driving* di mana nilai *confidence* `Softmax` harus mencerminkan tingkat kepastian yang akurat (`Test Loss 0.6175` vs `1.1688`).

### 12. Jika hasil peningkatan tidak terlalu besar (atau akurasi sedikit turun), faktor apa yang mungkin memengaruhinya?
1. **Dominasi Parameter pada Kepala `Flatten -> Dense(128)` (`99.7%` parameter):** Arsitektur cukup dangkal (hanya 2 layer `Conv2D`), tetapi memiliki vektor `Flatten` raksasa (`57.600` dimensi). Dengan BN, konvergensi pada layer `Dense(128)` berlangsung terlalu cepat (mencapai `>99%` akurasi latih di Epoch 5), sehingga sisa 10 epoch dipakai untuk menghafal sampel latih tanpa regularisasi spasial (*Data Augmentation*) atau struktural (*Dropout*).
2. **Lag pada `momentum = 0.99` di Dataset Kecil (`1.109` citra, `35` step/epoch):** Selama 15 epoch hanya terdapat total $15 \times 35 = 525$ pembaruan *moving average*. Dengan `momentum = 0.99`, statistik `moving_mean` dan `moving_variance` di awal epoch yang berubah drastis masih menyisakan bias kecil saat digunakan pada fase *inference*. Mengubah `momentum = 0.9` atau mengombinasikan **BN + Data Augmentation + Dropout** terbukti menjadi solusi sinergis terbaik.

---

## 6. Kesimpulan Utama Eksperimen 4

1. **Akselerasi Konvergensi 2× Lebih Cepat:** Penambahan `BatchNormalization` sebelum aktivasi `ReLU` mempercepat waktu capai akurasi latih `>94%` dari **Epoch 6 (Baseline)** menjadi **Epoch 3 (CNN + BN)** dengan tambahan parameter yang sangat efisien (`+896` parameter atau `+0.012%`).
2. **Perbaikan Drastis pada Kalibrasi Loss (`-47.2%` Test Loss):** Meskipun *Test Accuracy* sedikit lebih rendah (`78.99%` vs `82.77%`) akibat cepatnya saturasi parameter pada kepala `Flatten -> Dense(128)` tanpa *Dropout/Augmentation*, **Test Loss berhasil ditekan hampir separuhnya dari `1.1688` menjadi `0.6175`** dan **Validation Loss turun dari `1.0054` menjadi `0.6472`**.
3. **Rekomendasi Praktis:** Pada arsitektur CNN dengan kepala *fully-connected* besar dan dataset berukuran menengah (~1.500 citra), `BatchNormalization` sebaiknya dipadukan dengan **Dropout (`0.3–0.5`)** atau **GlobalAveragePooling2D** serta **Data Augmentation** agar kecepatan konvergensi BN dapat diterjemahkan menjadi peningkatan akurasi generalisasi yang maksimal.

