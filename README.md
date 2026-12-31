# Klasifikasi Citra Bunga Flowers299

Repositori tugas akhir mata kuliah Computer Vision (Dosen Pengampu: Nurochman). Proyek ini membandingkan tujuh pendekatan klasifikasi citra pada subset 5 kelas dari dataset Flowers299 (`Daisy`, `Lotus`, `Orchid`, `Roses`, `Sunflower`; 1.585 citra; pembagian *stratified* 70% *train* / 15% *val* / 15% *test* dengan `SEED = 42`), serta menyediakan aplikasi web interaktif untuk perbandingan inferensi.

Demo daring (berjalan langsung di browser melalui ONNX Runtime Web):
https://romakelapa-flowers299-cv.static.hf.space

Video demo aplikasi (27 detik, dengan narasi Bahasa Indonesia dan teks keterangan):
[demo_flowers299.mp4](demo_flowers299.mp4)

## Ringkasan Hasil Evaluasi

Seluruh model dievaluasi pada *test set* yang identik (238 citra). Eksperimen 1–6 dijalankan pada TensorFlow 2.22.0 (CPU) dan Eksperimen 7 pada PyTorch 2.15.0 (Apple M1 MPS).

| Eksperimen | Arsitektur / Metode | Total Parameter | Test Acc | Macro F1 | Test Loss | Waktu Latih (s) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: |
| Exp 1 | Baseline CNN (*from-scratch*) | 7.392.965 | 82,77% | 82,75% | 1,1688 | 66,16 |
| Exp 2 | CNN + *Data Augmentation* | 7.392.965 | 79,83% | 79,64% | 0,8492 | 73,00 |
| Exp 3 | CNN + *Dropout* (`p = 0,5`) | 7.392.965 | 82,77% | 82,76% | 0,8264 | 77,11 |
| Exp 4 | CNN + *Batch Normalization* | 7.393.861 | 78,99% | 79,11% | 0,6175 | 131,28 |
| Exp 5 | CNN + *Learning-Rate Tuning* (`1e-4`) | 7.392.965 | 77,73% | 77,93% | 0,7103 | 81,33 |
| Exp 6 (Tahap 1) | MobileNetV2 (*Feature Extraction*) | 2.427.717 | 89,92% | 89,83% | 0,3648 | 67,28 |
| Exp 6 (Tahap 2) | MobileNetV2 (*Fine-Tuning*) | 2.427.717 | 93,70% | 93,62% | 0,2541 | 160,57 |
| Exp 7 | Vision Transformer (`google/vit-base-patch16-224`) | 85.802.501 | 99,16% | 99,18% | 0,0451 | 937,69 |

## Struktur Repositori

```text
.
├── Flowers299_Exploratory_Data_Analysis.ipynb
├── Flowers299_Exp1_Baseline_CNN.ipynb
├── Flowers299_Exp2_Data_Augmentation.ipynb
├── Flowers299_Exp3_Dropout.ipynb
├── Flowers299_Exp4_Batch_Normalization.ipynb
├── Flowers299_Exp5_Learning_Rate_Tuning.ipynb
├── Flowers299_Exp6_Transfer_Learning.ipynb
├── Flowers299_Exp7_ViT.ipynb
├── Laporan/
│   ├── Problem_Statement.md
│   ├── Laporan_EDA.md
│   ├── Laporan_Exp1_*.md ... Laporan_Exp7_ViT.md
│   └── Laporan_Aplikasi.md
├── figures/                  # Grafik eksperimen dan tangkapan layar aplikasi
├── scripts/
│   └── export_models.py      # Ekspor model Exp 1–7 ke format ONNX + manifest
├── app/
│   ├── backend/              # Server Rust (Axum + ONNX Runtime CoreML/CPU)
│   └── frontend/             # Antarmuka Vite + React + TypeScript (mendukung mode statis WebGPU/WASM)
├── Dockerfile                # Konfigurasi container opsional (build CPU)
└── mise.toml                 # Tugas pengembangan dan verifikasi lingkungan
```

Dataset mentah `Flowers299/` (2,1 GB) dan artefak model `models/` tidak disertakan di Git.

## Dataset

Dataset yang digunakan adalah **Flowers299** (299 kelas, 115.944 citra JPEG, sekitar 2,01 GB) oleh Bogdan Cretu, dapat diunduh melalui Kaggle:

- Sumber dataset: https://www.kaggle.com/datasets/bogdancretu/flower299

Setelah diunduh dan diekstrak, letakkan direktori kelas langsung di dalam folder `Flowers299/` pada root repositori:

```text
Flowers299/
├── Daisy/
├── Lotus/
├── Orchid/
├── Roses/
├── Sunflower/
└── ... (kelas lainnya)
```

Seluruh eksperimen pemodelan menggunakan subset 5 kelas (`Daisy`, `Lotus`, `Orchid`, `Roses`, `Sunflower`; total 1.585 citra).

## Menjalankan Secara Lokal

Prasyarat: `mise` (Python 3.13 pada `~/.venvs/shared`), `bun`, dan `cargo` (Rust).

```bash
mise trust
mise run check           # Verifikasi dependensi Python dan berkas dataset/cache
mise run lint            # Pemeriksaan kode Python dan notebook dengan Ruff
mise run export-models   # Ekspor ketujuh model ke models/*.onnx dan manifest
mise run app-build       # Build frontend (Vite) dan backend rilis (Rust)
mise run app             # Jalankan aplikasi di http://127.0.0.1:8080
```

Untuk membangun versi statis (inferensi langsung di browser menggunakan `onnxruntime-web`):

```bash
cd app/frontend && bun run build:static
```

## Dokumen Laporan

- [Problem Statement](Laporan/Problem_Statement.md)
- [Laporan EDA](Laporan/Laporan_EDA.md)
- Laporan Eksperimen: [Exp 1](Laporan/Laporan_Exp1_Baseline_CNN.md), [Exp 2](Laporan/Laporan_Exp2_Data_Augmentation.md), [Exp 3](Laporan/Laporan_Exp3_Dropout.md), [Exp 4](Laporan/Laporan_Exp4_Batch_Normalization.md), [Exp 5](Laporan/Laporan_Exp5_Learning_Rate_Tuning.md), [Exp 6](Laporan/Laporan_Exp6_Transfer_Learning.md), [Exp 7](Laporan/Laporan_Exp7_ViT.md)
- [Laporan Aplikasi](Laporan/Laporan_Aplikasi.md)
