# BAB I
# PROBLEM STATEMENT
# KLASIFIKASI CITRA BUNGA FLOWERS299 BERBASIS *DEEP LEARNING*

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Dataset: Flowers299 (subset 5 kelas: Daisy, Lotus, Orchid, Roses, Sunflower)  
Dokumen: Problem Statement (Poin 1 Penilaian Akhir)  

## 1.1 Context (Latar Belakang)

Klasifikasi citra flora secara otomatis merupakan salah satu tugas fundamental dalam bidang *computer vision* yang relevan bagi keanekaragaman hayati, pertanian presisi, edukasi botani, serta sistem katalogisasi digital. Identifikasi spesies bunga secara manual membutuhkan keahlian taksonomi, waktu inspeksi yang relatif panjang, serta rentan terhadap ketidakkonsistenan antarpenilai ketika jumlah citra berskala besar.

*Dataset* Flowers299 menyediakan 115.944 citra berformat JPEG RGB dalam 299 kelas bunga dengan total ukuran sekitar 2,01 GB (1,87 GiB). Hasil pemeriksaan metadata menunjukkan tidak ada berkas yang korup, namun terdapat variasi dimensi yang lebar (lebar 1–1.200 piksel dan tinggi 1–828 piksel), rasio aspek ekstrem (0,275–6,000), ketidakseimbangan jumlah sampel antarkelas sebesar 2,18× (222 citra pada kelas Holly hingga 483 citra pada kelas Ageratum), 3 grup duplikat persis lintas kelas berdasarkan *hash* MD5, serta 58 citra kabur (*blur*, variansi Laplacian < 100) pada sampel kualitas terstratifikasi sebanyak 5.980 citra. Untuk evaluasi eksperimental yang terkontrol dan dapat dibandingkan secara adil pada perangkat Apple M1 (16 GB RAM), seluruh pemodelan difokuskan pada subset 5 kelas representatif (Daisy: 306, Lotus: 339, Orchid: 327, Roses: 290, Sunflower: 323; total 1.585 citra tanpa error maupun duplikat internal).

## 1.2 Problem (Masalah Utama)

Meskipun klasifikasi citra bunga dapat diselesaikan dengan jaringan saraf konvolusional (*Convolutional Neural Network* atau CNN), model sederhana yang dilatih dari awal (*from-scratch*) pada jumlah data terbatas cenderung mengalami *overfitting*, sensitif terhadap pemilihan *learning rate*, dan memiliki daya generalisasi yang rendah terhadap variasi pencahayaan, sudut pengambilan gambar, maupun latar belakang alami. Selain itu, variasi resolusi, orientasi, dan kualitas citra dapat memengaruhi kestabilan pelatihan apabila tidak didahului oleh analisis data eksploratif (*Exploratory Data Analysis* atau EDA) dan *preprocessing* yang tepat.

Oleh karena itu, masalah utama dalam tugas akhir ini dirumuskan sebagai berikut:

1. Bagaimana karakteristik, kualitas, serta anomali *dataset* Flowers299 yang perlu dimitigasi sebelum proses pelatihan model?
2. Sejauh mana teknik regularisasi dan optimasi pada CNN *from-scratch* — meliputi *data augmentation*, *dropout*, *batch normalization*, dan *learning-rate tuning* — mampu menurunkan *overfitting* serta meningkatkan performa klasifikasi dibanding model *baseline*?
3. Seberapa besar peningkatan performa klasifikasi yang dihasilkan oleh pendekatan *transfer learning* dua tahap (*feature extraction* dan *fine-tuning*) menggunakan arsitektur MobileNetV2 pralatih serta arsitektur *Vision Transformer* (google/vit-base-patch16-224) dibandingkan CNN *from-scratch* pada pembagian data uji yang identik?

## 1.3 Impact (Dampak dan Urgensi Masalah)

Penyelesaian permasalahan ini memiliki dampak teknis dan praktis yang penting:

1. Efisiensi dan konsistensi klasifikasi: sistem otomatis mampu mengklasifikasikan citra bunga dalam jumlah besar secara cepat dan konsisten tanpa bergantung penuh pada inspeksi manual.
2. Ketangguhan metodologi eksperimen: perbandingan sistematis dari *baseline* CNN hingga *transfer learning* dan *Vision Transformer* dengan kontrol *ceteris paribus* (subset, *seed*, dan pembagian data yang sama) memberikan bukti empiris mengenai manfaat nyata tiap intervensi regularisasi, optimasi, dan *pre-training*.
3. Pencegahan kegagalan diam-diam pada produksi: audit *data integrity* dan analisis *confusion matrix* per kelas mengidentifikasi *class confusion*, duplikat lintas kelas, serta *generalization gap* sebelum model digunakan dalam aplikasi nyata (seperti katalog botani atau sistem edukasi tanaman).

## 1.4 Success Criteria (Indikator Keberhasilan)

Keberhasilan penyelesaian masalah diukur secara objektif menggunakan indikator kuantitatif pada *test set* terisolasi serta standar kualitas dan reproduksibilitas eksperimen. Seluruh eksperimen wajib dievaluasi pada pembagian *stratified split* 70% *train* (1.109 citra), 15% *validation* (238 citra), dan 15% *test* (238 citra) dengan `SEED = 42`.

**Tabel 1.1** Indikator Keberhasilan Proyek Klasifikasi Citra Bunga Flowers299

| Dimensi | Indikator | Target Keberhasilan | Sumber Verifikasi |
| :--- | :--- | :--- | :--- |
| Kualitas dan *integrity* data | Audit inventori, distribusi kelas, karakteristik citra, kualitas, dan duplikat MD5 | 100% berkas terbaca; 0 error dan 0 duplikat pada subset 5 kelas (1.585 citra) | Notebook EDA dan *cache* metadata `.parquet` |
| Performa *baseline* CNN | *Test accuracy*, *macro precision*, *macro recall*, dan *macro F1-score* | Seluruh metrik tercatat lengkap sebagai titik acuan (*reference point*) | Notebook dan laporan Eksperimen 1 |
| Efek regularisasi dan optimasi CNN | *Generalization gap* (*train*–*val*), *validation loss*, dan metrik *test set* | Pola pengaruh *augmentation*, *dropout*, *batch normalization*, dan *learning rate* terukur serta menurunkan *overfitting* dibanding *baseline* | Notebook dan laporan Eksperimen 2–5 |
| Performa *transfer learning* (MobileNetV2) | *Test accuracy* dan *macro F1-score* setelah *feature extraction* dan *fine-tuning* | Melampaui CNN *from-scratch* dengan target *test accuracy* ≥ 90% dan *macro F1-score* ≥ 90% | Notebook dan laporan Eksperimen 6 |
| Performa *Vision Transformer* (ViT) | *Test accuracy*, *macro precision*, *macro recall*, dan *macro F1-score* model google/vit-base-patch16-224 | Terimplementasi pada split identik; target setelah dieksekusi: *test accuracy* ≥ 92% dan *macro F1-score* ≥ 92% | Notebook dan laporan Eksperimen 7 (selesai dieksekusi) |
| Reproduksibilitas dan mutu kode | Path relatif, pemeriksaan linter, dokumentasi, dan sinkronisasi laporan | 0 error *lint* Ruff, seluruh tautan laporan valid, serta seluruh angka berasal dari eksekusi nyata | `mise run lint`, `mise run check`, dan `Laporan/` |

Keterangan: Target pada baris *transfer learning* dan *Vision Transformer* merupakan ambang indikator keberhasilan (*success criteria*), bukan hasil akhir yang diklaim sebelum seluruh eksperimen selesai dieksekusi.

### 1.4.1 Kriteria Kuantitatif Evaluasi Model

Evaluasi seluruh model tidak hanya mengandalkan *accuracy*, melainkan wajib menyertakan *precision*, *recall*, dan *F1-score* (baik *macro-average* maupun per kelas) serta *confusion matrix* pada *test set*. Penggunaan keempat metrik secara bersamaan mencegah bias evaluasi apabila terdapat perbedaan jumlah sampel antarkelas atau kesalahan sistematis pada pasangan kelas bunga yang serupa secara visual.

### 1.4.2 Kriteria Kualitas Eksperimen dan Reproduksibilitas

Setiap eksperimen dikendalikan pada subset 5 kelas, *random seed* (`SEED = 42`), dan partisi data yang identik sehingga perubahan performa dapat diatribusikan kepada modifikasi metode (bukan fluktuasi data). Seluruh skrip dan *notebook* menggunakan *relative path*, lolos pemeriksaan statis Ruff melalui `mise run lint`, dan melaporkan angka hasil langsung dari keluaran eksekusi tanpa fabrikasi. Pengujian aplikasi akhir *computer vision* (poin 6) berada di luar cakupan dokumen tahap ini.
