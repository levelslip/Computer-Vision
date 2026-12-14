# LAPORAN EKSPERIMEN 3
# CNN DENGAN *DROPOUT*

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Eksperimen: [Flowers299_Exp3_Dropout.ipynb](../Flowers299_Exp3_Dropout.ipynb)  
Referensi Pembanding: [Flowers299_Exp1_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 3.1 Tujuan dan Desain Eksperimen

Eksperimen 3 menguji regularisasi struktural *dropout* yang ditempatkan setelah lapisan `Dense(128, ReLU)` sebelum lapisan keluaran `Dense(5, Softmax)`. Variasi *dropout rate* yang diuji adalah 0,0 (*baseline*), 0,2, 0,3, dan 0,5 dengan konfigurasi data, *seed*, dan *hyperparameter* pelatihan yang identik.

## 3.2 Hasil Eksperimen Variasi *Dropout Rate*

Perbandingan seluruh variasi *dropout rate* pada *test set* (238 citra) ditampilkan pada Tabel 3.1.

**Tabel 3.1** Ringkasan Hasil Eksperimen Variasi *Dropout Rate*

| Dropout Rate | Train Acc | Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Val Loss | Test Loss | Gap | Waktu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,0 (Baseline) | 100,00% | 83,19% | 82,77% | 83,20% | 82,60% | 82,75% | 1,0054 | 1,1688 | 16,81% | 66,16 |
| 0,2 | 99,01% | 84,03% | 81,93% | 82,84% | 82,06% | 81,95% | 0,6738 | 0,9374 | 14,97% | 75,40 |
| 0,3 | 99,82% | 85,71% | 82,35% | 82,63% | 82,44% | 82,37% | 0,7280 | 0,9938 | 14,11% | 75,91 |
| 0,5 | 99,10% | 84,45% | 82,77% | 83,62% | 82,77% | 82,76% | 0,6008 | 0,8264 | 14,64% | 77,11 |

Keterangan: *Weighted F1-score* untuk konfigurasi *dropout* 0,5 adalah 82,79% (sama dengan *baseline* 82,79%).

Performa per kelas untuk konfigurasi *dropout* terbaik (*p* = 0,5) dirinci pada Tabel 3.2.

**Tabel 3.2** Laporan Klasifikasi Per Kelas Eksperimen 3 (*Dropout* 0,5)

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Daisy | 0,7222 | 0,8478 | 0,7800 | 46 |
| Lotus | 0,9048 | 0,7451 | 0,8172 | 51 |
| Orchid | 0,7407 | 0,8163 | 0,7767 | 49 |
| Roses | 0,8919 | 0,7500 | 0,8148 | 44 |
| Sunflower | 0,9216 | 0,9792 | 0,9495 | 48 |

![Kurva pelatihan variasi dropout](../figures/exp3_fig1.png)

**Gambar 3.1** Kurva *accuracy*, *loss*, dan *generalization gap* untuk variasi *dropout rate* (0,0–0,5).

![Confusion matrix variasi dropout](../figures/exp3_fig2.png)

**Gambar 3.2** Perbandingan *confusion matrix* pada seluruh variasi *dropout rate*.

## 3.3 Analisis dan Kesimpulan

1. *Dropout* 0,5 memberikan regularisasi paling efektif di antara model CNN *from-scratch*: *validation loss* turun dari 1,0054 menjadi 0,6008 (-0,4046) dan *test loss* turun dari 1,1688 menjadi 0,8264 (-0,3424), sambil mempertahankan *test accuracy* 82,77% dan sedikit menaikkan *macro precision* (+0,42%), *macro recall* (+0,17%), dan *macro F1-score* (+0,01%).
2. *Dropout* 0,3 menghasilkan *validation accuracy* tertinggi (85,71%; puncak 86,13%), tetapi *test accuracy* (82,35%) dan *test loss* (0,9938) sedikit kalah dibanding *p* = 0,5.
3. *Dropout* memperlambat ketergantungan ko-adaptasi neuron pada lapisan `Dense(128)`, namun kapasitas fitur konvolusi yang terbatas tetap membatasi akurasi pada kisaran ~83%.
