# LAPORAN EKSPERIMEN 5
# ANALISIS SENSITIVITAS *LEARNING RATE* PADA CNN

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Referensi: [Flowers299_Exp5_Learning_Rate_Tuning.ipynb](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb)  
Baseline Referensi: [Flowers299_Exp1_Baseline_CNN.ipynb](../Flowers299_Exp1_Baseline_CNN.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, TensorFlow 2.22.0 (CPU), Keras 3.16.0  

## 5.1 Tujuan dan Skenario Eksperimen

Eksperimen 5 menguji sensitivitas optimasi Adam pada arsitektur *baseline* CNN terhadap lima nilai *learning rate* yang berentang empat orde magnitudo: 0,00001, 0,0001, 0,001 (*baseline*), 0,01, dan 0,1. Seluruh skenario dilatih selama 15 *epoch* dengan *batch size* 32 dan `SEED = 42`.

## 5.2 Hasil Eksperimen Lengkap

Ringkasan metrik *accuracy*, *macro precision*, *macro recall*, *macro F1-score*, *loss*, dan waktu pelatihan pada seluruh nilai *learning rate* ditampilkan pada Tabel 5.1.

**Tabel 5.1** Hasil Eksperimen Variasi *Learning Rate* pada *Test Set* (238 Citra)

| Learning Rate | Best Train Acc | Best Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Best Epoch | Min / Final Val Loss | Waktu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,00001 | 75,02% | 70,59% | 64,71% | 67,31% | 64,40% | 64,34% | 15 | 0,8781 / 0,8781 | 79,15 |
| 0,0001 | 97,57% | 79,41% | 77,73% | 80,06% | 77,67% | 77,93% | 11 | 0,6062 / 0,6180 | 81,33 |
| 0,001 | 100,00% | 83,61% | 82,77% | 83,20% | 82,60% | 82,75% | 10 | 0,6038 / 1,0054 | 80,72 |
| 0,01 | 22,18% | 21,43% | 21,43% | 4,29% | 20,00% | 7,06% | 1 | 1,6078 / 1,6078 | 82,49 |
| 0,1 | 21,28% | 20,59% | 20,59% | 4,12% | 20,00% | 6,83% | 1 | 1,6113 / 1,6144 | 85,67 |

Keterangan: Pada `LR = 0,0001`, *test loss* tercatat 0,7103. Konfigurasi terbaik berdasarkan *test accuracy* dan *macro F1-score* adalah `LR = 0,001`, dengan *weighted precision/recall/F1-score* masing-masing 83,12% / 82,77% / 82,79% (rincian per kelas identik dengan Tabel 1.2).

![Kurva pelatihan variasi learning rate](../figures/exp5_fig1.png)

**Gambar 5.1** Perbandingan kurva *training* dan *validation* pada lima nilai *learning rate*.

![Confusion matrix variasi learning rate](../figures/exp5_fig2.png)

**Gambar 5.2** *Trade-off* konvergensi dan *confusion matrix* lintas variasi *learning rate*.

## 5.3 Analisis dan Kesimpulan

1. *Learning rate* terlalu kecil (0,00001) menyebabkan *underfitting* (*test accuracy* 64,71%) karena pembaruan bobot terlalu kecil untuk konvergen dalam 15 *epoch*.
2. *Learning rate* 0,0001 memberikan kurva paling mulus tanpa lonjakan *validation loss* tajam (*final val loss* 0,6180, *test loss* 0,7103), namun sedikit lambat mencapai akurasi puncak (77,73%).
3. *Learning rate* 0,001 mencapai *test accuracy* tertinggi (82,77%) dan *macro F1-score* 82,75%, meskipun mengalami *loss rebound* di akhir pelatihan (*val loss* 0,6038 pada *epoch* ke-6 naik menjadi 1,0054).
4. *Learning rate* terlalu besar (0,01 dan 0,1) menyebabkan kegagalan optimasi total (*model collapse*): prediksi terjebak pada satu kelas dengan *test accuracy* sebanding tebakan acak (21,43% dan 20,59%).
