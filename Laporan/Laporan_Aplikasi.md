# LAPORAN IMPLEMENTASI APLIKASI
# APLIKASI SISTEM *COMPUTER VISION* FLOWERS299
# RUST AXUM, ONNX RUNTIME (COREML), DAN VITE REACT

Mata Kuliah: Computer Vision  
Dosen Pengampu: Nurochman  
Backend: Rust 1.100.1 (Axum 0.8.9 + ORT 2.0.0-rc.15 ONNX Runtime / CoreML)  
Frontend: Vite 6 + React 19 + TypeScript (dibangun melalui Bun 1.4.5)  
Model: Seluruh 7 model (Exp 1–Exp 7) dalam format ONNX + backup native  
Demo Daring: https://romakelapa-flowers299-cv.static.hf.space (ONNX Runtime Web)

## 1. Kode Program dan Arsitektur Sistem

Aplikasi sistem *computer vision* dirancang untuk menyajikan inferensi klasifikasi citra bunga Flowers299 (subset 5 kelas: Daisy, Lotus, Orchid, Roses, Sunflower) secara cepat tanpa ketergantungan *runtime* Python saat melayani permintaan pengguna. Seluruh 7 model hasil pelatihan dari TensorFlow/Keras (Eksperimen 1–6) dan PyTorch/Transformers (Eksperimen 7) diekspor satu kali ke format standar ONNX menggunakan `scripts/export_models.py`, lalu dimuat ke memori oleh *server* tunggal Rust berbasis Axum dan ONNX Runtime (*execution provider* CoreML pada Apple Silicon M1 dengan *fallback* otomatis ke CPU).

Struktur kode aplikasi dipisahkan secara ringkas menjadi tiga komponen: `scripts/export_models.py` (pelatihan, pencadangan `.keras`/safetensors, ekspor `.onnx`, dan pembuatan manifest), `app/backend/src/main.rs` (*API server*, *preprocessing* citra, serta penyajian file statis `dist/` dan *test set*), serta `app/frontend/src/App.tsx` (antarmuka interaktif berbasis Vite, React, dan TypeScript). Daftar tujuh model ONNX yang dimuat, hasil verifikasi *parity* terhadap model asli, serta median latensi inferensi aktual pada *server* Rust CoreML disajikan pada Tabel 1.

**Tabel 1** Daftar 7 Model ONNX Terverifikasi dan Latensi Aktual Server Rust CoreML

| Model | Framework | ONNX (MB) | Test Acc | Macro F1 | Max Diff | Median (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Baseline CNN | TF/Keras | 29,58 | 82,77% | 82,75% | 9,5e-7 | 2,26 |
| Exp 2: CNN + Augmentation | TF/Keras | 29,58 | 78,57% | 78,40% | 3,3e-7 | 2,25 |
| Exp 3: CNN + Dropout (p=0,5) | TF/Keras | 29,58 | 82,77% | 82,76% | 6,0e-8 | 2,13 |
| Exp 4: CNN + BatchNorm | TF/Keras | 29,58 | 78,99% | 79,11% | 1,8e-7 | 2,03 |
| Exp 5: LR Tuning (LR=1e-4) | TF/Keras | 29,58 | 77,73% | 77,93% | 2,7e-7 | 2,23 |
| Exp 6: MobileNetV2 (FT) | TF/Keras | 9,59 | 93,70% | 93,62% | 6,0e-8 | 1,19 |
| Exp 7: ViT (`vit-base-patch16-224`) | PyTorch | 343,35 | 99,16% | 99,18% | 2,7e-6 | 66,95 |

Keterangan: Latensi diukur sebagai median dari 5 permintaan berurutan pasca *warm-up* pada Apple M1. Uji *end-to-end* pada seluruh 238 citra *test set* melalui `POST /api/compare` menghasilkan akurasi identik terhadap notebook: MobileNetV2 223/238 (93,70%) dan ViT 236/238 (99,16%), dengan 13 kasus di mana MobileNetV2 salah sedangkan ViT benar. Pada Exp 2, ekspor mandiri menghasilkan 78,57% (dibanding 79,83% pada eksekusi notebook) karena perbedaan posisi *random state* lapisan augmentasi sebelum pelatihan.

Berkas sumber lengkap tersedia pada [export_models.py](../scripts/export_models.py), [main.rs](../app/backend/src/main.rs), dan [App.tsx](../app/frontend/src/App.tsx).

### 1.1 Cuplikan Inti Inferensi Backend Rust

```rust
async fn run_one_model(
    model: &LoadedModel,
    classes: &[String],
    img: &DynamicImage,
    ground_truth: Option<&str>,
) -> Result<PredictionResult, ApiError> {
    let t0 = Instant::now();
    let (shape, data) = preprocess_image(img, &model.meta);
    let tensor = Tensor::from_array((shape, data))?;
    let raw_out: Vec<f32> = {
        let mut sess = model.session.lock().await;
        let outputs = sess.run(ort::inputs![model.input_name.as_str() => tensor])?;
        outputs[0].try_extract_tensor::<f32>()?.1.to_vec()
    };
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let probs = if model.meta.output_type == "logits" { softmax(&raw_out) } else { raw_out };
    // Ambil kelas tertinggi, bandingkan dengan ground_truth bila tersedia
    ...
}
```

### 1.2 Strategi Penyimpanan Citra dan Metadata

Citra mentah *dataset* tidak disalin ke dalam *BLOB database*. Berkas JPEG tetap disimpan di direktori `Flowers299/` dan disajikan sebagai *streaming* file statis melalui `ServeDir` pada rute `/test-images/<rel_path>`. Daftar 238 citra *test set* (3,41 MB JPEG dari subset 5 kelas sebesar 22,81 MB) diindeks menggunakan berkas ringan `models/test_manifest.json` (24,8 KB) yang dimuat sekali ke memori saat *server* aktif. Citra *upload* maupun *webcam* di-decode dan diprediksi langsung di RAM tanpa penulisan berkas sementara ke disk. Apabila pada tahap lanjutan diperlukan penyimpanan riwayat prediksi pengguna atau filter metadata 115.944 citra, pola *hybrid* (gambar tetap di *filesystem*, metadata dan riwayat di SQLite) dapat ditambahkan tanpa mengubah alur inferensi.

## 2. Tampilan dan Fungsi Program

Antarmuka aplikasi dirancang dalam dua panel utama agar alur pemilihan citra dan perbandingan dua model secara berdampingan (*side-by-side*) mudah diamati. Seluruh fitur inti mencakup:

1. Tab *Test Set* (238 citra): menyediakan filter kelas (Semua, Daisy, Lotus, Orchid, Roses, Sunflower) dan galeri *thumbnail* dengan label *ground truth* otomatis.
2. Tab *Upload*: menerima berkas gambar lokal (JPG, PNG, WebP) melalui klik atau *drag-and-drop*, dilengkapi pilihan label asli opsional untuk verifikasi benar atau salah.
3. Tab *Webcam*: mengakses kamera perangkat secara langsung melalui API browser `getUserMedia`, mengambil foto instan ke kanvas JPEG, dan langsung menjalankan perbandingan dua model.
4. Panel perbandingan *side-by-side*: menyediakan pemilih Model A dan Model B dari seluruh 7 model ONNX, pratinjau citra, lencana status BENAR (hijau) atau SALAH (merah beserta label asli), nilai *confidence* tertinggi, latensi inferensi dalam milidetik, serta grafik batang probabilitas 5 kelas.
5. Tabel ringkasan model: menampilkan parameter, ukuran ONNX (MB), *test accuracy*, *macro F1-score*, dan *max diff* seluruh 7 model langsung dari endpoint `GET /api/models`.

![Tampilan utama aplikasi](../figures/app_fig1.png)

**Gambar 1** Tampilan utama aplikasi pada citra uji #0 (Lotus): kedua model benar beserta tabel ringkasan 7 model ONNX.

![Perbandingan side-by-side citra #27](../figures/app_fig2.png)

**Gambar 2** Perbandingan *side-by-side* pada citra uji #27 (Orchid): MobileNetV2 salah memprediksi Roses (91,75%), sedangkan ViT benar Orchid (97,20%).

![Tampilan tab Upload](../figures/app_fig3.png)

**Gambar 3** Tampilan tab *Upload* dengan area *drag-and-drop* dan pilihan label asli opsional untuk verifikasi benar atau salah.

## 3. Alur Demo Program

Alur demonstrasi aplikasi dari awal hingga verifikasi prediksi berlangsung dalam lima langkah berikut:

1. Ekspor model (satu kali, bila folder `models/` belum tersedia): jalankan `mise run export-models` untuk melatih, mencadangkan, dan mengekspor seluruh 7 model ke format `.onnx` beserta `models_manifest.json` dan `test_manifest.json`.
2. Kompilasi aplikasi: jalankan `mise run app-build` untuk membangun *bundle* statis Vite (`app/frontend/dist/`) dan mengompilasi *binary* rilis Rust (`app/backend/target/release/flowers-cv-backend`, 29,4 MB).
3. Jalankan *server*: eksekusi `mise run app` dari root repositori hingga ketujuh model termuat dan pesan alamat `http://127.0.0.1:8080` muncul.
4. Demonstrasi galeri *test set* dan perbandingan kesalahan: buka peramban ke `http://127.0.0.1:8080`, pilih Model A (`Exp 6: MobileNetV2`) dan Model B (`Exp 7: ViT`), klik citra #0 (keduanya benar) lalu citra #27 (Orchid) untuk menunjukkan keunggulan ViT (97,20% benar) dibanding MobileNetV2 (91,75% salah memprediksi Roses) beserta selisih latensi.
5. Demonstrasi *upload* dan *webcam*: beralih ke tab *Upload* untuk menarik berkas bunga eksternal atau tab *Webcam* untuk menangkap foto langsung, tentukan label asli opsional, lalu tekan tombol Bandingkan untuk menampilkan status benar atau salah secara langsung.
