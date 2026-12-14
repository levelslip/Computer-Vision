# LAPORAN EKSPERIMEN 7
# *VISION TRANSFORMER* (*ViT*) `google/vit-base-patch16-224`

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Notebook Eksperimen: [Flowers299_Exp7_ViT.ipynb](../Flowers299_Exp7_ViT.ipynb)  
Referensi Pembanding: [Exp 1](../Flowers299_Exp1_Baseline_CNN.ipynb), [Exp 2](../Flowers299_Exp2_Data_Augmentation.ipynb), [Exp 3](../Flowers299_Exp3_Dropout.ipynb), [Exp 4](../Flowers299_Exp4_Batch_Normalization.ipynb), [Exp 5](../Flowers299_Exp5_Learning_Rate_Tuning.ipynb), [Exp 6](../Flowers299_Exp6_Transfer_Learning.ipynb)  
Lingkungan Eksekusi: Python 3.13.18, PyTorch 2.15.0 (Apple M1 MPS), Transformers 4.57.6  

## 7.1 Tujuan dan Konfigurasi Eksperimen

Eksperimen 7 mengevaluasi arsitektur *Vision Transformer* pralatih google/vit-base-patch16-224 pada subset 5 kelas Flowers299 dengan protokol *stratified split* yang identik dengan Eksperimen 1–6 (70% *train* / 15% *val* / 15% *test*, `SEED = 42`). Konfigurasi pelatihan mencakup *resize* 224×224 piksel via `ViTImageProcessor`, *optimizer* AdamW (*learning rate* 5e-5, *weight decay* 0,01) dengan *cosine schedule* (*warmup* 10%), *batch size* 16, 5 *epoch*, dan seluruh 85.802.501 parameter bersifat *trainable* (*full fine-tuning*).

## 7.2 Hasil Eksperimen *Vision Transformer*

Pelatihan 5 *epoch* pada GPU Apple M1 (MPS) selesai dalam 937,69 detik (~15 menit 38 detik). *Checkpoint* terbaik dipilih berdasarkan *validation accuracy* tertinggi, yakni 98,32% (dicapai pertama kali pada *epoch* ke-2 dengan *train accuracy* 99,64% dan *validation loss* 0,0601). Ringkasan evaluasi pada *test set* (238 citra) ditampilkan pada Tabel 7.1.

**Tabel 7.1** Ringkasan Metrik *Test Set* Eksperimen 7 (`google/vit-base-patch16-224`)

| Metrik Evaluasi | Nilai (*Test Set* 238 Citra) |
| :--- | :---: |
| Test Loss | 0,0451 |
| Test Accuracy | 99,16% |
| Macro Precision | 99,17% |
| Macro Recall | 99,20% |
| Macro F1-Score | 99,18% |
| Weighted Precision | 99,17% |
| Weighted Recall | 99,16% |
| Weighted F1-Score | 99,16% |

Rincian performa per kelas ditampilkan pada Tabel 7.2.

**Tabel 7.2** Laporan Klasifikasi Per Kelas Eksperimen 7 (*Vision Transformer*)

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Daisy | 0,9787 | 1,0000 | 0,9892 | 46 |
| Lotus | 1,0000 | 0,9804 | 0,9901 | 51 |
| Orchid | 0,9796 | 0,9796 | 0,9796 | 49 |
| Roses | 1,0000 | 1,0000 | 1,0000 | 44 |
| Sunflower | 1,0000 | 1,0000 | 1,0000 | 48 |

![Kurva pelatihan ViT](../figures/exp7_fig1.png)

**Gambar 7.1** Kurva *training* dan *validation accuracy* serta *loss* *Vision Transformer* (5 *epoch*).

![Confusion matrix ViT](../figures/exp7_fig2.png)

**Gambar 7.2** *Confusion matrix* *Vision Transformer* pada *test set* (238 citra; hanya 2 kesalahan klasifikasi).

## 7.3 Perbandingan Menyeluruh Eksperimen 1–7

Seluruh angka dari eksekusi aktual TensorFlow 2.22.0 CPU (Exp 1–6) dan PyTorch 2.15.0 MPS (Exp 7) disatukan pada Tabel 7.3 dan Tabel 7.4.

**Tabel 7.3** Tabel Komparasi Lintas Eksperimen 1–7 pada *Dataset* Flowers299 (`SEED = 42`)

| Eksperimen | Metode | Total Params | Trainable | Train Acc | Val Acc | Test Acc | Macro P | Macro R | Macro F1 | Val Loss | Test Loss | Gap | Waktu (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Baseline CNN | Simple CNN (*from-scratch*) | 7.392.965 | 7.392.965 | 100,00% | 83,19% | 82,77% | 83,20% | 82,60% | 82,75% | 1,0054 | 1,1688 | 16,81% | 66,16 |
| Exp 2: Data Augmentation | Flip + Rot + Zoom + Bright | 7.392.965 | 7.392.965 | 94,41% | 80,25% | 79,83% | 80,26% | 79,66% | 79,64% | 0,7184 | 0,8492 | 14,16% | 73,00 |
| Exp 3: Dropout (p=0,5) | Regularisasi struktural *dense* | 7.392.965 | 7.392.965 | 99,10% | 84,45% | 82,77% | 83,62% | 82,77% | 82,76% | 0,6008 | 0,8264 | 14,64% | 77,11 |
| Exp 4: Batch Normalization | Normalisasi aktivasi internal | 7.393.861 | 7.393.413 | 100,00% | 80,67% | 78,99% | 81,37% | 78,59% | 79,11% | 0,6472 | 0,6175 | 19,33% | 131,28 |
| Exp 5: LR Tuning (LR=1e-4) | Optimasi *step size* stabil | 7.392.965 | 7.392.965 | 97,57% | 79,41% | 77,73% | 80,06% | 77,67% | 77,93% | 0,6180 | 0,7103 | 18,16% | 81,33 |
| Exp 6 (Tahap 1): *Feature Extraction* | MobileNetV2 *frozen* + *head* | 2.427.717 | 167.173 | 99,64% | 93,70% | 89,92% | 90,31% | 89,78% | 89,83% | 0,1677 | 0,3648 | 5,94% | 67,28 |
| Exp 6 (Tahap 2): *Fine-Tuning* | MobileNetV2 layer 100–153 (*36 trainable*) | 2.427.717 | 2.006.789 | 99,82% | 97,48% | 93,70% | 93,78% | 93,66% | 93,62% | 0,0689 | 0,2541 | 2,34% | 160,57 |
| Exp 7: *Vision Transformer* | google/vit-base-patch16-224 (MPS) | 85.802.501 | 85.802.501 | 99,64% | 98,32% | 99,16% | 99,17% | 99,20% | 99,18% | 0,0601 | 0,0451 | 1,32% | 937,69 |

Keterangan: Baris Exp 5 menampilkan varian stabil `LR = 0,0001` (varian `LR = 0,001` identik dengan Exp 1: *test accuracy* 82,77%, *macro F1* 82,75%). Baris Exp 7 mencantumkan *train/val* dari *checkpoint* terbaik (*epoch* ke-2) dan total waktu pelatihan 5 *epoch*.

**Tabel 7.4** Perbandingan *F1-Score* Per Kelas Lintas Eksperimen 1–7 (*Test Set* 238 Citra)

| Kelas Bunga | Exp 1 | Exp 2 | Exp 3 (0,5) | Exp 4 | Exp 6 (T1) | Exp 6 (T2) | Exp 7 (ViT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Daisy (n=46) | 86,05% | 75,27% | 78,00% | 72,94% | 89,80% | 91,84% | 98,92% |
| Lotus (n=51) | 80,77% | 78,35% | 81,72% | 79,65% | 89,32% | 95,05% | 99,01% |
| Orchid (n=49) | 75,73% | 76,64% | 77,67% | 72,73% | 90,00% | 92,63% | 97,96% |
| Roses (n=44) | 75,29% | 75,00% | 81,48% | 78,95% | 86,42% | 89,66% | 100,00% |
| Sunflower (n=48) | 95,92% | 92,93% | 94,95% | 91,30% | 93,62% | 98,95% | 100,00% |

## 7.4 Analisis dan Kesimpulan

1. *Vision Transformer* (`google/vit-base-patch16-224`) mencapai performa tertinggi secara mutlak dengan *test accuracy* 99,16% dan *macro F1-score* 99,18% (melampaui target *success criteria* ≥ 92%), naik +16,39% dibanding *baseline* CNN (82,77%) dan +5,46% dibanding *fine-tuning* MobileNetV2 (93,70%).
2. *Test loss* turun drastis menjadi 0,0451 (turun 26× dibanding *baseline* 1,1688 dan 5,6× dibanding MobileNetV2 *fine-tuning* 0,2541), dengan *generalization gap* terendah sebesar 1,32%.
3. Dua kelas (Roses dan Sunflower) mencapai *F1-score* sempurna 100,00%, sedangkan kelas tersulit (Orchid) tetap mencapai 97,96% (hanya 2 citra salah klasifikasi dari total 238 citra uji).
4. Konsekuensi utama ViT adalah ukuran model dan biaya komputasi: 85.802.501 parameter (35,3× lebih besar dari MobileNetV2 dan 11,6× lebih besar dari CNN *from-scratch*) dengan waktu latih 937,69 detik meskipun menggunakan akselerasi MPS GPU. Pemilihan model untuk aplikasi produksi (poin 6) dapat mempertimbangkan *trade-off* antara akurasi puncak (ViT 99,16%) dan efisiensi ukuran/inferensi (MobileNetV2 93,70%, 2,43 juta parameter).
