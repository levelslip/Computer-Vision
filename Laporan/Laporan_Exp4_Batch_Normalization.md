# LAPORAN EKSPERIMEN 4
# CNN DENGAN *BATCH NORMALIZATION*

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Referensi: [Flowers299_Exp4_Batch_Normalization.ipynb](../Flowers299_Exp4_Batch_Normalization.ipynb)  
Baseline Referensi: [Flowers299_Exp1_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 4.1 Tujuan dan Penempatan *Batch Normalization*

Eksperimen 4 mengevaluasi efek penambahan lapisan *batch normalization* (BN) setelah transformasi linear dan sebelum aktivasi ReLU pada blok `Conv2D(32)`, `Conv2D(64)`, dan `Dense(128)`. Penambahan 3 lapisan BN menambah 896 parameter (448 *trainable* dan 448 *non-trainable* statistik rata-rata bergerak), sehingga total parameter menjadi 7.393.861.

## 4.2 Hasil Eksperimen dan Perbandingan

Pelatihan berlangsung selama 15 *epoch* dalam 131,28 detik (8,75 detik/*epoch*). Perbandingan terhadap *baseline* CNN (66,16 detik pada eksekusi aktual TF 2.22.0) disajikan pada Tabel 4.1.

**Tabel 4.1** Perbandingan Metrik *Baseline* CNN vs CNN + *Batch Normalization*

| Metrik | Exp 1: Baseline CNN | Exp 4: CNN + BN | Δ Perubahan |
| :--- | :---: | :---: | :---: |
| Train Accuracy | 100,00% | 100,00% | +0,00% |
| Validation Accuracy | 83,19% | 80,67% | -2,52% |
| Test Accuracy | 82,77% | 78,99% | -3,78% |
| Macro Precision | 83,20% | 81,37% | -1,83% |
| Macro Recall | 82,60% | 78,59% | -4,01% |
| Macro F1-Score | 82,75% | 79,11% | -3,64% |
| Weighted F1-Score | 82,79% | 79,15% | -3,64% |
| Final Train Loss | 0,0006 | 0,0019 | +0,0013 |
| Final Validation Loss | 1,0054 | 0,6472 | -0,3582 |
| Test Loss | 1,1688 | 0,6175 | -0,5513 |
| Waktu Pelatihan (s) | 66,16 | 131,28 | +65,12 |
| Total Parameter | 7.392.965 | 7.393.861 | +896 |

Performa per kelas pada *test set* disajikan pada Tabel 4.2.

**Tabel 4.2** Laporan Klasifikasi Per Kelas Eksperimen 4 (CNN + *Batch Normalization*)

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Daisy | 0,7949 | 0,6739 | 0,7294 | 46 |
| Lotus | 0,7258 | 0,8824 | 0,7965 | 51 |
| Orchid | 0,6557 | 0,8163 | 0,7273 | 49 |
| Roses | 0,9375 | 0,6818 | 0,7895 | 44 |
| Sunflower | 0,9545 | 0,8750 | 0,9130 | 48 |

![Kurva pelatihan Exp 4](../figures/exp4_fig1.png)

**Gambar 4.1** Perbandingan kurva pelatihan dan performa per kelas antara *baseline* CNN dan CNN + *batch normalization*.

![Confusion matrix Exp 4](../figures/exp4_fig2.png)

**Gambar 4.2** Perbandingan *confusion matrix* pada *test set* (Exp 1 vs Exp 4).

## 4.3 Analisis dan Kesimpulan

1. *Batch normalization* menurunkan *validation loss* (1,0054 menjadi 0,6472) dan mencapai *test loss* terendah di antara seluruh model CNN *from-scratch* (0,6175), menandakan prediksi yang jauh lebih terkalibrasi.
2. Pada dataset berukuran kecil tanpa *dropout* atau *data augmentation*, *batch normalization* tetap mengalami *overfitting* (*train accuracy* 100,00%, *gap* 19,33%), sehingga *test accuracy* turun menjadi 78,99% (*macro F1-score* 79,11%).
3. Waktu pelatihan meningkat hampir dua kali lipat pada eksekusi CPU (66,16 detik menjadi 131,28 detik) karena tambahan operasi normalisasi per *mini-batch*.
