# LAPORAN EKSPERIMEN 2
# CNN DENGAN *DATA AUGMENTATION*

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Eksperimen: [Flowers299_Exp2_Data_Augmentation.ipynb](../Flowers299_Exp2_Data_Augmentation.ipynb)  
Referensi Pembanding: [Flowers299_Exp1_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 2.1 Tujuan Eksperimen

Eksperimen 2 menguji pengaruh *data augmentation* terhadap penurunan *overfitting* dan daya generalisasi arsitektur CNN yang identik dengan Eksperimen 1 pada *dataset* Flowers299 (subset 5 kelas, `SEED = 42`, *stratified split* 70%/15%/15%).

## 2.2 Perancangan *Data Augmentation*

Transformasi diterapkan secara *online* hanya pada data latih (*training set*), meliputi *random horizontal flip*, *random rotation* (±15°), *random zoom* (±10%), dan *random brightness* (±0,2). *Validation* dan *test set* tetap tanpa augmentasi agar evaluasi mencerminkan distribusi asli.

![Visualisasi data augmentation](../figures/exp2_fig1.png)

**Gambar 2.1** Contoh hasil transformasi *data augmentation* pada citra Flowers299.

## 2.3 Hasil Eksperimen dan Perbandingan

Pelatihan selama 15 *epoch* selesai dalam 73,00 detik (4,87 detik/*epoch*). Perbandingan langsung terhadap *baseline* CNN disajikan pada Tabel 2.1.

**Tabel 2.1** Perbandingan Metrik *Baseline* CNN vs CNN + *Data Augmentation*

| Metrik | Exp 1: Baseline CNN | Exp 2: CNN + Augmentation | Δ Perubahan |
| :--- | :---: | :---: | :---: |
| Train Accuracy | 100,00% | 94,41% | -5,59% |
| Validation Accuracy | 83,19% | 80,25% | -2,94% |
| Test Accuracy | 82,77% | 79,83% | -2,94% |
| Macro Precision | 83,20% | 80,26% | -2,94% |
| Macro Recall | 82,60% | 79,66% | -2,94% |
| Macro F1-Score | 82,75% | 79,64% | -3,11% |
| Weighted Precision | 83,12% | 80,25% | -2,87% |
| Weighted Recall | 82,77% | 79,83% | -2,94% |
| Weighted F1-Score | 82,79% | 79,72% | -3,07% |
| Final Train Loss | 0,0006 | 0,1692 | +0,1686 |
| Final Validation Loss | 1,0054 | 0,7184 | -0,2870 |
| Test Loss | 1,1688 | 0,8492 | -0,3196 |
| Generalization Gap | 16,81% | 14,16% | -2,65% |

Performa per kelas pada *test set* dirinci pada Tabel 2.2.

**Tabel 2.2** Laporan Klasifikasi Per Kelas Eksperimen 2 (CNN + *Data Augmentation*)

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Daisy | 0,7447 | 0,7609 | 0,7527 | 46 |
| Lotus | 0,8261 | 0,7451 | 0,7835 | 51 |
| Orchid | 0,7069 | 0,8367 | 0,7664 | 49 |
| Roses | 0,8333 | 0,6818 | 0,7500 | 44 |
| Sunflower | 0,9020 | 0,9583 | 0,9293 | 48 |

![Learning curve perbandingan Exp 1 vs Exp 2](../figures/exp2_fig2.png)

**Gambar 2.2** Perbandingan *learning curve* antara *baseline* CNN dan CNN + *data augmentation*.

![Confusion matrix perbandingan Exp 1 vs Exp 2](../figures/exp2_fig3.png)

**Gambar 2.3** Perbandingan *confusion matrix* pada *test set* (Exp 1 vs Exp 2).

## 2.4 Analisis dan Kesimpulan

1. *Data augmentation* berhasil menekan *overfitting* dan memperbaiki kalibrasi probabilitas, terbukti dari penurunan *validation loss* sebesar 0,2870 (1,0054 menjadi 0,7184), penurunan *test loss* sebesar 0,3196 (1,1688 menjadi 0,8492), serta penyempitan *generalization gap* dari 16,81% menjadi 14,16%.
2. Dengan anggaran tetap 15 *epoch*, variasi data yang meningkat membuat model belum sepenuhnya konvergen sehingga *test accuracy* turun menjadi 79,83% (*macro F1-score* 79,64%). Pelatihan lebih panjang berpotensi memulihkan dan melampaui akurasi *baseline*.
