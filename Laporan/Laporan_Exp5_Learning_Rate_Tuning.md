# Laporan Eksperimen 5: Analisis Sensitivitas Learning Rate pada CNN

**Mata Kuliah:** Pengolahan Citra Digital (Pertemuan 5 — Tugas Eksperimen 5)  
**Dosen Pengampu:** Nurochman  
**Notebook Referensi:** [Flowers299_Exp5_Learning_Rate_Tuning.ipynb](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb)  
**Baseline Referensi:** [Flowers299_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  

---

## 1. Tujuan & Skenario Eksperimen (Slide 2–5)

Eksperimen 5 bertujuan menganalisis sensitivitas proses optimasi *Convolutional Neural Network* (CNN) terhadap variasi **Learning Rate ($\eta$)** pada optimizer `Adam`. Learning rate mengatur ukuran langkah pembaruan bobot pada arah negatif gradien fungsi *loss*:
$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Sesuai **Slide 5**, lima skenario Learning Rate diuji melintasi 5 orde magnitudo dengan menjaga seluruh komponen lain **100% identik** (arsitektur Baseline CNN `7.392.965` parameter, `Batch Size = 32`, `Epochs = 15`, `SEED = 42`, tanpa *Data Augmentation*, tanpa *Dropout*, tanpa *Batch Normalization*):

| Kode Eksperimen | Learning Rate ($\eta$) | Kategori (Slide 5) | Karakteristik Teoretis Langkah Optimasi |
| :---: | :---: | :--- | :--- |
| **LR-1** | `0.00001` ($10^{-5}$) | **Sangat kecil** | Langkah pembaruan mikroskopis; konvergensi sangat lambat (*underfitting* pada epoch terbatas) |
| **LR-2** | `0.0001` ($10^{-4}$) | **Kecil** | Langkah pembaruan halus dan terukur; konvergensi stabil tanpa lonjakan *validation loss* |
| **LR-3** | `0.001` ($10^{-3}$) | **Nilai umum (Baseline)** | Standar *default* Adam; konvergensi cepat ke akurasi puncak namun rentan *overconfident loss* di akhir |
| **LR-4** | `0.01` ($10^{-2}$) | **Besar** | Langkah terlalu lebar untuk kepala `Flatten 57.600 -> Dense 128`; memicu *overshooting* & *Dying ReLU* |
| **LR-5** | `0.1` ($10^{-1}$) | **Sangat besar** | Eksplosi logit & gradien seketika pada *mini-batch* pertama; model gagal belajar (*collapse*) |

---

## 2. Tabel Hasil Eksperimen Lengkap (Slide 8)

Berikut adalah rekapitulasi metrik kuantitatif hasil pelatihan ke-5 model pada dataset **Flowers-299** (`1.109` Train / `238` Val / `238` Test):

| Kode | Learning Rate | Train Acc (Best / Final) | Val Acc (Best / Final) | Test Accuracy | Macro F1-Score | Best Val Epoch | Min Val Loss | Final Val Loss | Test Loss | Waktu Training | Catatan Stabilitas & Konvergensi |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LR-1** | `0.00001` | `75.02%` / `75.02%` | `70.59%` / `70.59%` | `64.71%` | `64.34%` | **Epoch 15** | `0.8781` | `0.8781` | `0.9542` | `94.71 dtk` | Sangat halus & monotonik (`-0.0568 loss/epoch`), namun **Underfitting** (belum selesai belajar di Epoch 15) |
| **LR-2** | `0.0001` | `97.57%` / `97.57%` | `79.41%` / `78.99%` | `77.73%` | `77.93%` | **Epoch 11** | `0.6062` | **`0.6180`** | **`0.7103`** | `99.18 dtk` | **Kurva Paling Stabil**; *Val Loss* tidak meledak di akhir epoch, **Test Loss terendah** (`0.7103`) |
| **LR-3** | `0.001` | **`100.00%`** / `100.00%` | **`83.61%`** / **`83.19%`** | **`82.77%`** | **`82.75%`** | **Epoch 10** (Loss: Ep 6) | **`0.6038`** | `1.0054` | `1.1688` | **`67.86 dtk`** | **Akurasi & F1 Tertinggi** (`82.77%`), konvergen cepat di Epoch 6–10, namun *Val Loss* naik pasca Epoch 6 |
| **LR-4** | `0.01` | `22.18%` / `21.37%` | `21.43%` / `21.43%` | `21.43%` | `7.06%` | **Epoch 1** | `1.6078` | `1.6078` | `1.6082` | `106.81 dtk` | **Overshooting & Dying ReLU** di Epoch 1 (`Train Loss = 4.9620`); kolaps menebak kelas mayoritas (`Lotus`) |
| **LR-5** | `0.1` | `21.28%` / `19.84%` | `20.59%` / `20.59%` | `20.59%` | `6.83%` | **Epoch 1** | `1.6113` | `1.6144` | `1.6145` | `109.12 dtk` | **Divergensi / Eksplosi Gradien** di Epoch 1 (`Train Loss = 198.81`); kolaps total (`Recall Orchid = 100%`, kelas lain `0%`) |

### Perbandingan F1-Score Per Kelas di Seluruh Learning Rate

| Kelas Bunga | LR-1 (`1e-5`) | LR-2 (`1e-4`) | LR-3 (`1e-3` Baseline) | LR-4 (`1e-2`) | LR-5 (`1e-1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Daisy** (`n=46`) | `64.52%` | `79.12%` | **`86.05%`** | `0.00%` | `0.00%` |
| **Lotus** (`n=51`) | `61.68%` | `73.79%` | **`80.77%`** | `35.29%` | `0.00%` |
| **Orchid** (`n=49`) | `46.51%` | `70.10%` | **`75.73%`** | `0.00%` | `34.15%` |
| **Roses** (`n=44`) | `63.74%` | **`75.29%`** | **`75.29%`** | `0.00%` | `0.00%` |
| **Sunflower** (`n=48`) | `85.26%` | `91.35%` | **`95.92%`** | `0.00%` | `0.00%` |
| **Macro Average F1** | `64.34%` | `77.93%` | **`82.75%`** | `7.06%` | `6.83%` |

---

## 3. Visualisasi Learning Curves & 5 Confusion Matrix

![Perbandingan Kurva Training & Validation (Accuracy dan Loss) pada 5 Variasi Learning Rate selama 15 Epoch](../figures/exp5_fig1.png)

![Grafik Trade-off Akurasi vs Loss serta Perbandingan 5 Confusion Matrix untuk Masing-Masing Learning Rate](../figures/exp5_fig2.png)

---

## 4. Analisis Mendalam Berdasarkan Pertanyaan Panduan (Slide 4, 9, dan 10)

### 4.1 Analisis Learning Rate Terlalu Kecil (`LR = 0.00001` dan `LR = 0.0001`)
- **Perilaku `LR = 0.00001` (Sangat Kecil):**
  - *Train Loss* turun secara sangat lambat dan hampir linier dari `1.5630` (Epoch 1) menjadi `0.7674` (Epoch 15) dengan kemiringan rata-rata hanya **`-0.0568` per epoch**.
  - Hingga akhir Epoch 15, *Train Accuracy* baru mencapai `75.02%` dan *Test Accuracy* tertahan di **`64.71%`**. Model berada dalam kondisi **Underfitting** murni karena ukuran langkah $\eta = 10^{-5}$ terlalu kecil untuk menuruni lembah *loss* dalam anggaran 15 epoch. Kelas `Orchid` menjadi kelas yang paling terdampak (`F1 = 46.51%`, `Recall = 40.82%`) karena fitur bentuk kelopak yang kompleks belum sempat dipelajari.
- **Perilaku `LR = 0.0001` (Kecil — Paling Stabil):**
  - Menaikkan learning rate 10× ke `0.0001` menghasilkan kurva pelatihan yang **paling sehat secara optimasi**. *Train Accuracy* naik secara mulus dari `46.89%` ke `97.57%`, sementara *Validation Loss* turun dari `1.2248` ke titik minimum `0.6062` (Epoch 13) dan berakhir di **`0.6180`** (Epoch 15) tanpa mengalami lonjakan balik (*rebound*).
  - Model ini menghasilkan **Test Loss terendah di seluruh eksperimen (`0.7103`)** serta menyamai F1-Score Baseline pada kelas tersulit `Roses` (`75.29%`), dengan *Test Accuracy* mencapai **`77.73%`**.

### 4.2 Analisis Learning Rate Nilai Umum (`LR = 0.001` — Baseline)
- **Kecepatan Konvergensi & Performa Puncak:**
  - `LR = 0.001` mencapai titik minimum *Validation Loss* (**`0.6038`**) hanya dalam **6 Epoch**, dan meraih puncak *Validation Accuracy* (**`83.61%`**) pada **Epoch 10**, serta mencetak **Test Accuracy tertinggi (`82.77%`)** dan **Macro F1 tertinggi (`82.75%`)**.
- **Gejala Overfitting di Paruh Akhir Epoch:**
  - Karena pada Epoch 9–11 akurasi latih sudah menyentuh `99.8%–100.0%` (`Train Loss < 0.005`), langkah pembaruan `LR = 0.001` di Epoch 10–15 terus mendorong bobot `Dense(128)` untuk memperbesar margin logit pada sampel latih. Akibatnya, *Validation Loss* naik kembali dari `0.6038` menjadi `1.0054` dan *Test Loss* menjadi `1.1688`.

### 4.3 Analisis Learning Rate Terlalu Besar (`LR = 0.01` dan `LR = 0.1`) — Mengapa Model Kolaps?
Fenomena paling krusial pada Eksperimen 5 terlihat pada `LR = 0.01` dan `LR = 0.1`, di mana kedua model langsung terkunci pada akurasi peluang acak (~`20%–21%`, setara menebak 1 dari 5 kelas):

> [!CAUTION]
> **Mekanisme Matematis *Overshooting* & *Catastrophic Dying ReLU* pada Kepala `Flatten (57.600) -> Dense (128)`:**  
> Lapisan `Flatten` memiliki **57.600 input positif** (keluaran `ReLU` blok konvolusi ke-2). Ketika optimizer `Adam` melakukan langkah pertama dengan $\eta = 0.01$ atau $\eta = 0.1$, setiap bobot $w_{ij}$ menerima pembaruan sebesar $\Delta w_{ij} \approx \pm \eta$. Akumulasi perubahan pada 57.600 koneksi menghasilkan lonjakan pra-aktivasi pada neuron `Dense(128)` sebesar:
> $$\Delta z_j = \sum_{i=1}^{57.600} \Delta w_{ij} x_i \propto 57.600 \times \eta$$
> - Pada **`LR = 0.01`**, lonjakan di *batch* pertama melambungkan **Train Loss Epoch 1 ke `4.9620`**. Untuk meredam *loss* raksasa tersebut, langkah balik (*backpropagation*) berikutnya mendorong bobot dan bias `Conv2D` serta `Dense(128)` ke wilayah **negatif ekstrem ($z \ll 0$)**. Begitu seluruh neuron `ReLU` ($\max(0, z)$) bernilai nol untuk semua citra, turunan $\frac{\partial \text{ReLU}}{\partial z} = 0$ (**100% *Dead ReLU***). Hanya *bias* pada layer terakhir `Dense(5, Softmax)` yang masih memiliki gradien, sehingga model hanya sanggup menebak kelas mayoritas (`Lotus`, `51/238 = 21.43%`).
> - Pada **`LR = 0.1`**, ledakan pra-aktivasi di *batch* pertama jauh lebih ekstrem hingga **Train Loss Epoch 1 mencapai `198.8105`**, memicu kematian instan seluruh jalur fitur dan menyisakan prediksi konstan pada kelas `Orchid` (`49/238 = 20.59%`).

### 4.4 Analisis Trade-Off: Kecepatan Konvergensi vs Stabilitas Training vs Akurasi Akhir

```mermaid
flowchart TD
    A["Pemilihan Learning Rate (Adam, 15 Epochs)"] --> B["LR Terlalu Kecil (1e-5)"]
    A --> C["Zona Optimal (1e-4 s/d 1e-3)"]
    A --> D["LR Terlalu Besar (1e-2 s/d 1e-1)"]

    B --> B1["Stabilitas Tinggi, Gradien Halus\nNamun Underfitting (Test Acc: 64.71%)"]
    C --> C1["LR = 0.0001: Stabilitas & Test Loss Terbaik (0.7103)\nTest Acc: 77.73% (Butuh >15 epoch untuk puncak)"]
    C --> C2["LR = 0.001: Kecepatan & Test Acc Terbaik (82.77%)\nPerlu Early Stopping di Epoch 6-10 agar Loss tidak naik"]
    D --> D1["Overshooting & Catastrophic Dying ReLU\nModel Kolaps ke Prediksi Satu Kelas (Test Acc: ~21%)"]
```

---

## 5. Kesimpulan & Rekomendasi Strategi Optimasi (Slide 10)

1. **Learning Rate Terbaik untuk Akurasi (`LR = 0.001`):** Untuk batas pelatihan 15 epoch pada arsitektur Baseline CNN, **`LR = 0.001` (LR-3)** adalah pilihan terbaik secara akurasi, menghasilkan **Test Accuracy `82.77%`** dan **Macro F1-Score `82.75%`** (unggul `+5.04%` dibanding `LR = 0.0001` dan `+18.06%` dibanding `LR = 0.00001`).
2. **Learning Rate Terbaik untuk Stabilitas & Kalibrasi Loss (`LR = 0.0001`):** Jika prioritas utama adalah kestabilan kurva tanpa lonjakan *validation loss* dan kalibrasi probabilitas terbaik, **`LR = 0.0001` (LR-2)** menghasilkan **Test Loss terendah (`0.7103` vs `1.1688` pada `LR = 0.001`)**.
3. **Batas Kritis Ketidakstabilan (`LR >= 0.01`):** Tanpa *Batch Normalization* atau *Gradient Clipping*, nilai `LR >= 0.01` pada CNN dengan layer `Flatten` besar menyebabkan *overshooting* katastrofik dan *Dying ReLU* permanen sejak Epoch 1.
4. **Rekomendasi Praktis Terbaik (*Learning Rate Scheduling*):** Menggabungkan keunggulan `LR = 0.001` (cepat di awal) dan `LR = 0.0001` (stabil di akhir) menggunakan **`ReduceLROnPlateau`** atau **`CosineAnnealingLR`**: mulai pelatihan dengan `LR = 0.001` selama Epoch 1–6 untuk konvergensi cepat, lalu turunkan otomatis ke `LR = 0.0001` ketika *Validation Loss* berhenti membaik pada Epoch 7–15.

