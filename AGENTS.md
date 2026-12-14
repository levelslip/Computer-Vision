# AGENTS.md

## Project Overview

Flowers299 image classification coursework (Computer Vision / Digital Image Processing on Apple M1, 16 GB RAM).

- `Flowers299_Exploratory_Data_Analysis.ipynb` — dataset EDA and cache generation.
- `Flowers299_Exp1_Baseline_CNN.ipynb` through `Flowers299_Exp6_Transfer_Learning.ipynb` — progressive CNN experiments (baseline, augmentation, dropout, batch normalization, learning-rate tuning, two-stage MobileNetV2 transfer learning).
- `Flowers299_Exp7_ViT.ipynb` — pretrained Vision Transformer (`google/vit-base-patch16-224`, PyTorch/MPS).
- `Laporan/` — `Problem_Statement.{md,docx}`, `Laporan_EDA.md`, `Laporan_Exp1_*.md` through `Laporan_Exp7_ViT.md`, and `Laporan_Aplikasi.{md,docx}` (Bahasa Indonesia, following `/Users/leaves/Sandbox/skripsi` academic formatting).
- `figures/` — exported experiment plots and live UI screenshots (`exp{1..7}_fig*.png`, `app_fig{1..3}.png`, 21 files).
- `scripts/export_models.py` — trains/exports all 7 models (Exp 1–7) to ONNX + `.keras`/safetensors backups under `models/` (git-ignored and XERJ-ignored) plus `models/models_manifest.json` and `models/test_manifest.json` (238 test images, `SEED = 42`).
- `app/backend/` — Rust (`axum` + `ort` ONNX Runtime with CoreML/CPU) inference & static server (`flowers-cv-backend`, port `8080`).
- `app/frontend/` — Vite + React + TypeScript demo UI (Test Set 238 gallery, Upload, Webcam, side-by-side 2-model comparison, ground-truth check).
- `flowers299_metadata.parquet` (115,944 rows) and `flowers299_sample_quality.parquet` (5,980 rows) — precomputed dataset caches.
- `Flowers299/` — raw dataset (299 classes, 115,944 `.jpg` files, ~2.1 GB); excluded from Git and XERJ.

## Environment (`mise` + Shared Venv)

- `mise.toml` activates the existing shared virtualenv at `~/.venvs/shared` (`create = false`). Do **not** create a project-local `.venv` or modify `~/.venvs/shared` without asking, because it is shared across projects.
- Fallback for shells without `mise` activation: `source ~/.venvs/shared/bin/activate`.
- Installed stack (verified `arm64`): Python `3.13.18`, TensorFlow `2.22.0` (**CPU-only**; `tensorflow-metal` is not installed and only supports up to TF `2.18`), Keras `3.16.0`, PyTorch `2.15.0` (**MPS available**), Transformers `4.57.6`, NumPy `2.5.5`, Pandas `2.3.3`, Matplotlib `3.11.2`, Seaborn `0.13.2`, SciPy `1.18.1`, scikit-learn `1.9.1`, Pillow `10.4.0`, PyArrow `23.0.1`, `python-docx` `1.2.0`, `ipykernel` `7.4.0`, Ruff `0.17.6`.
- Jupyter runner: use the `python3` kernelspec from `~/.venvs/shared/share/jupyter/kernels/python3` in VS Code / Antigravity notebooks.

## Common Commands

```bash
mise trust          # first time after cloning/opening this repo
mise run check      # verify ~/.venvs/shared, imports, TF devices, and dataset/parquet files
mise run lint       # check Python code and notebooks with ruff via mise
mise run export-models # train/export all 7 models to models/*.onnx + backups (auto-resumes)
mise run app-build  # build Vite frontend (bun) and Rust backend release binary
mise run app        # serve full app at http://127.0.0.1:8080
mise run index      # re-index notebooks and Laporan/*.md in local XERJ
```

Always check Python/notebook edits with `mise run lint` (uses `ruff` from `~/.venvs/shared`). For targeted or iterative fixes, run `mise exec -- ruff check <path>` or follow the repo-local `ruff-recursive-fix` skill.

## Project Skills (`.agents/skills/`)

Repo-local skills installed strictly in this repository (tracked in `skills-lock.json`):

- `jupyter-notebook` (`openai/skills`) — creating/refactoring `.ipynb` experiment notebooks.
- `exploratory-data-analysis` (`K-Dense-AI/scientific-agent-skills`) — EDA, metadata, and leakage audits.
- `scientific-visualization` (`K-Dense-AI/scientific-agent-skills`) — Matplotlib/Seaborn figure design and validation.
- `scikit-learn` (`K-Dense-AI/scientific-agent-skills`) — `1.9.1` splits, preprocessing, and evaluation metrics.
- `ruff-recursive-fix` (`github/awesome-copilot`) — iterative Ruff linting and reviewed autofixes.

## XERJ Code & Doc Search

- Local node: `http://127.0.0.1:9200` (managed by LaunchAgent `org.xerj.node.plist`).
- Project prefix: **`computer-vision`** (do **not** use the default `ax` prefix — it belongs to `/Users/leaves/Sandbox/sanggar-nuun`).
- Scope: text/code project files (`.ipynb`, `Laporan/*.md`, `AGENTS.md`, `mise.toml`). `.xerjignore` excludes `Flowers299/`, `figures/`, `*.parquet`, `.venv/`, `.xerj/`, `.ipynb_checkpoints/`, and `__pycache__/`.
- Prefer XERJ before opening large notebooks directly:
  - `xerj search --prefix computer-vision "<query>"` (or MCP `xerj_search` on `computer-vision-docs`).
  - `xerj def --prefix computer-vision "<symbol>"` (or MCP `xerj_def`).
  - Refresh after editing notebooks or reports: `mise run index`.

## Conventions & Known Quirks

- Experiments use `SEED = 42` and a stratified 70/15/15 train/val/test split across runs for comparability.
- Keep `Flowers299/`, `.venv/`, `.xerj/`, and caches out of Git (`.gitignore`).
- Notebook markdown and `Laporan/*.md` are in Bahasa Indonesia; keep new report edits consistent with existing language.
- Notebook metadata targets `Python 3 (ipykernel)` (`3.13.18`) and notebook/`Laporan/*.md` links use relative paths; run notebooks from the repo root.
- All 8 notebooks (`EDA` + `Exp1`–`Exp7`) have been executed on `~/.venvs/shared` (`Exp1`–`Exp6` on TF `2.22.0` CPU; `Exp7` on PyTorch `2.15.0` MPS). Existing `.parquet` caches still store absolute `path` strings from the original EDA scan; `Exp7` resolves relative paths safely via `DATASET_ROOT / class / filename`.
- `Laporan/*.md` and `Problem_Statement.docx` follow `/Users/leaves/Sandbox/skripsi` conventions: formal passive Bahasa Indonesia (no first-person pronouns), italic foreign terms, no bold in body paragraphs/lists, table captions above tables (`keepNext` in DOCX), figure captions below figures, and relative links.
