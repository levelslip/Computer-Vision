# LAPORAN EKSPERIMEN 6
# *TRANSFER LEARNING* DUA TAHAP (MOBILENETV2)

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Eksperimen: [Flowers299_Exp6_Transfer_Learning.ipynb](../Flowers299_Exp6_Transfer_Learning.ipynb)  
Referensi Pembanding: [Exp 1](../Flowers299_Exp1_Baseline_CNN.ipynb), [Exp 2](../Flowers299_Exp2_Data_Augmentation.ipynb), [Exp 3](../Flowers299_Exp3_Dropout.ipynb), [Exp 4](../Flowers299_Exp4_Batch_Normalization.ipynb), [Exp 5](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb), [Exp 7](../Flowers299_Exp7_ViT.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 6.1 Tujuan dan Arsitektur *Transfer Learning*

Eksperimen 6 menerapkan *transfer learning* dua tahap menggunakan arsitektur pralatih MobileNetV2 (`ImageNet-1K`, masukan 128×128×3, 154 *layer*, 2.257.984 parameter *backbone*) yang dipadukan dengan kepala klasifikasi khusus (`GlobalAveragePooling2D`, `BatchNormalization`, `Dropout(0,3)`, `Dense(128, ReLU)`, `Dropout(0,3)`, `Dense(5, Softmax)`). Total parameter model adalah 2.427.717 (3,05× lebih ringkas dibanding CNN *from-scratch* 7.392.965 parameter).

Tahap 1 (*feature extraction*) membekukan seluruh *backbone* sehingga hanya 167.173 parameter (6,89%) yang dilatih menggunakan Adam (*learning rate* 0,001, 15 *epoch*, *batch size* 32). Tahap 2 (*fine-tuning*) membuka *backbone* mulai *layer* 100 hingga 153 (36 *layer* konvolusi/proyeksi *trainable*, *batch normalization* tetap dibekukan) sehingga 2.006.789 parameter (82,66%) dilatih lanjut selama 15 *epoch* (*learning rate* awal 0,0001 dengan `ReduceLROnPlateau`, bobot terbaik dipulihkan dari *epoch* ke-26).

## 6.2 Hasil Eksperimen Tahap 1 dan Tahap 2

Ringkasan metrik evaluasi kedua tahap *transfer learning* pada *test set* (238 citra) ditampilkan pada Tabel 6.1.

**Tabel 6.1** Perbandingan Metrik *Feature Extraction* vs *Fine-Tuning* (MobileNetV2)

| Metrik Evaluasi | Tahap 1: Feature Extraction | Tahap 2: Fine-Tuning | Δ Tahap 2 vs 1 |
| :--- | :---: | :---: | :---: |
| Train Accuracy | 99,64% | 99,82% | +0,18% |
| Validation Accuracy | 93,70% | 97,48% | +3,78% |
| Test Accuracy | 89,92% | 93,70% | +3,78% |
| Macro Precision | 90,31% | 93,78% | +3,47% |
| Macro Recall | 89,78% | 93,66% | +3,88% |
| Macro F1-Score | 89,83% | 93,62% | +3,79% |
| Weighted Precision | 90,26% | 93,93% | +3,67% |
| Weighted Recall | 89,92% | 93,70% | +3,78% |
| Weighted F1-Score | 89,88% | 93,72% | +3,84% |
| Validation Loss | 0,1677 | 0,0689 | -0,0988 |
| Test Loss | 0,3648 | 0,2541 | -0,1107 |
| Generalization Gap | 5,94% | 2,34% | -3,60% |
| Waktu Latih (s) | 67,28 | 93,29 (total 160,57) | +26,01 |

Rincian performa per kelas kedua tahap disajikan pada Tabel 6.2.

**Tabel 6.2** Laporan Klasifikasi Per Kelas Eksperimen 6 (Tahap 1 dan Tahap 2)

| Kelas | Prec (T1) | Rec (T1) | F1 (T1) | Prec (T2) | Rec (T2) | F1 (T2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Daisy (n=46) | 0,8462 | 0,9565 | 0,8980 | 0,8654 | 0,9783 | 0,9184 |
| Lotus (n=51) | 0,8846 | 0,9020 | 0,8932 | 0,9600 | 0,9412 | 0,9505 |
| Orchid (n=49) | 0,8824 | 0,9184 | 0,9000 | 0,9565 | 0,8980 | 0,9263 |
| Roses (n=44) | 0,9459 | 0,7955 | 0,8642 | 0,9070 | 0,8864 | 0,8966 |
| Sunflower (n=48) | 0,9565 | 0,9167 | 0,9362 | 1,0000 | 0,9792 | 0,9895 |

![Kurva pelatihan Exp 6](../figures/exp6_fig1.png)

**Gambar 6.1** Kurva pelatihan dua tahap (*feature extraction* dan *fine-tuning*) MobileNetV2.

![Confusion matrix Exp 6](../figures/exp6_fig2.png)

**Gambar 6.2** Perbandingan *confusion matrix* pada *test set* (Exp 1, Tahap 1, Tahap 2).

![Komparasi lintas eksperimen Exp 1-6](../figures/exp6_fig3.png)

**Gambar 6.3** Visualisasi perbandingan metrik lintas Eksperimen 1–6 (catatan: plot `exp6_fig3.png` berasal dari konstanta lama sebelum pembaruan `Exp 2`/`Exp 5` dan perbandingan lengkap terbaru Exp 1–7 tersaji pada Tabel 7.3 di `Laporan_Exp7_ViT.md`).

![Inspeksi kualitatif Exp 6](../figures/exp6_fig4.png)

**Gambar 6.4** Contoh inspeksi kualitatif prediksi MobileNetV2 pada sampel *test set*.

## 6.3 Analisis dan Kesimpulan

1. *Transfer learning* melampaui target *success criteria* (≥ 90%) dan mengungguli seluruh CNN *from-scratch* secara signifikan: *test accuracy* melonjak dari 82,77% (*baseline*) menjadi 89,92% pada Tahap 1 (+7,15%) dan 93,70% pada Tahap 2 (+10,93%), sementara *test loss* turun dari 1,1688 menjadi 0,2541 (-0,9147).
2. *Generalization gap* menyempit drastis dari 16,81% (*baseline*) menjadi 2,34% pada Tahap 2 dengan jumlah parameter 3,05× lebih kecil.
3. Tahap 2 (*fine-tuning*) memberi lonjakan konsisten di seluruh 5 kelas bunga (kenaikan *F1-score* +2,04% hingga +5,73% dibanding Tahap 1), dan perbandingan penuh terhadap *Vision Transformer* (Eksperimen 7) disajikan pada [Laporan_Exp7_ViT.md](Laporan_Exp7_ViT.md).
