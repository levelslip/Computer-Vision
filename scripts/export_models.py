#!/usr/bin/env python3
"""Train and export all 7 Flowers299 models (Exp 1-7) to ONNX + native backups.

Also emits:
- models/models_manifest.json (verified metrics, preprocessing, ONNX parity diffs)
- models/test_manifest.json (238 stratified test images with ground-truth labels)
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import tensorflow as tf
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models, optimizers
from torch.utils.data import DataLoader, Dataset
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    get_cosine_schedule_with_warmup,
)

SEED = 42
DATASET_ROOT = Path("Flowers299")
METADATA_PATH = Path("flowers299_metadata.parquet")
MODELS_DIR = Path("models")
SELECTED_CLASSES = sorted(["Daisy", "Lotus", "Orchid", "Roses", "Sunflower"])
CLASS_TO_IDX = {name: idx for idx, name in enumerate(SELECTED_CLASSES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}


def seed_all() -> None:
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    torch.manual_seed(SEED)


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    df_all = pd.read_parquet(METADATA_PATH)
    df = df_all[df_all["class"].isin(SELECTED_CLASSES)].copy()
    df = df[(df["width"] >= 50) & (df["height"] >= 50)].drop_duplicates(subset=["md5"]).reset_index(drop=True)
    df["rel_path"] = df["path"].map(lambda p: DATASET_ROOT / Path(p).parent.name / Path(p).name)
    df["label"] = df["class"].map(CLASS_TO_IDX).astype(np.int32)

    images = []
    for p in df["rel_path"]:
        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        images.append(arr)
    x_all = np.stack(images, axis=0)
    y_all = df["label"].to_numpy(dtype=np.int32)
    idx_all = np.arange(len(df))

    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(idx_all, y_all, test_size=0.30, random_state=SEED, stratify=y_all)
    idx_va, idx_te, y_va, y_te = train_test_split(idx_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)

    test_df = df.iloc[idx_te].reset_index(drop=True)
    return df, x_all[idx_tr], y_tr, x_all[idx_va], y_va, x_all[idx_te], y_te, test_df


def build_cnn_baseline() -> models.Sequential:
    return models.Sequential([
        layers.Input(shape=(128, 128, 3), name="input_layer"),
        layers.Conv2D(32, (3, 3), activation="relu", name="conv2d_1"),
        layers.MaxPooling2D((2, 2), name="maxpool_1"),
        layers.Conv2D(64, (3, 3), activation="relu", name="conv2d_2"),
        layers.MaxPooling2D((2, 2), name="maxpool_2"),
        layers.Flatten(name="flatten"),
        layers.Dense(128, activation="relu", name="dense_128"),
        layers.Dense(len(SELECTED_CLASSES), activation="softmax", name="output_layer"),
    ], name="Baseline_CNN")


def build_cnn_aug() -> models.Sequential:
    aug = models.Sequential([
        layers.RandomFlip("horizontal", seed=SEED, name="aug_hflip"),
        layers.RandomRotation(15.0 / 360.0, fill_mode="reflect", seed=SEED, name="aug_rotation"),
        layers.RandomZoom((-0.1, 0.1), fill_mode="reflect", seed=SEED, name="aug_zoom"),
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0), seed=SEED, name="aug_brightness"),
    ], name="data_augmentation")
    return models.Sequential([
        layers.Input(shape=(128, 128, 3), name="input_layer"),
        aug,
        layers.Conv2D(32, (3, 3), activation="relu", name="conv2d_1"),
        layers.MaxPooling2D((2, 2), name="maxpool_1"),
        layers.Conv2D(64, (3, 3), activation="relu", name="conv2d_2"),
        layers.MaxPooling2D((2, 2), name="maxpool_2"),
        layers.Flatten(name="flatten"),
        layers.Dense(128, activation="relu", name="dense_128"),
        layers.Dense(len(SELECTED_CLASSES), activation="softmax", name="output_layer"),
    ], name="CNN_Data_Augmentation")


def build_cnn_dropout(rate: float = 0.5) -> models.Sequential:
    return models.Sequential([
        layers.Input(shape=(128, 128, 3), name="input_layer"),
        layers.Conv2D(32, (3, 3), activation="relu", name="conv2d_1"),
        layers.MaxPooling2D((2, 2), name="maxpool_1"),
        layers.Conv2D(64, (3, 3), activation="relu", name="conv2d_2"),
        layers.MaxPooling2D((2, 2), name="maxpool_2"),
        layers.Flatten(name="flatten"),
        layers.Dense(128, activation="relu", name="dense_128"),
        layers.Dropout(rate, seed=SEED, name=f"dropout_{int(rate * 10)}"),
        layers.Dense(len(SELECTED_CLASSES), activation="softmax", name="output_layer"),
    ], name=f"CNN_Dropout_{int(rate * 10)}")


def build_cnn_bn() -> models.Sequential:
    return models.Sequential([
        layers.Input(shape=(128, 128, 3), name="input_layer"),
        layers.Conv2D(32, (3, 3), padding="valid", name="conv2d_1"),
        layers.BatchNormalization(name="bn_1"),
        layers.ReLU(name="relu_1"),
        layers.MaxPooling2D((2, 2), name="maxpool_1"),
        layers.Conv2D(64, (3, 3), padding="valid", name="conv2d_2"),
        layers.BatchNormalization(name="bn_2"),
        layers.ReLU(name="relu_2"),
        layers.MaxPooling2D((2, 2), name="maxpool_2"),
        layers.Flatten(name="flatten"),
        layers.Dense(128, name="dense_128"),
        layers.BatchNormalization(name="bn_3"),
        layers.ReLU(name="relu_3"),
        layers.Dense(len(SELECTED_CLASSES), activation="softmax", name="output_layer"),
    ], name="CNN_Batch_Normalization")


def export_keras_and_verify(
    model: tf.keras.Model,
    model_id: str,
    x_sample: np.ndarray,
    inference_model: tf.keras.Model | None = None,
) -> tuple[Path, Path, float]:
    keras_path = MODELS_DIR / f"{model_id}.keras"
    onnx_path = MODELS_DIR / f"{model_id}.onnx"
    if not keras_path.exists():
        model.save(keras_path)

    target = inference_model if inference_model is not None else model
    # Keras 3 ONNX exporter requires the model to have been called at least once
    _ = target(x_sample[:1], training=False)
    ref = model.predict(x_sample, verbose=0)
    target.export(str(onnx_path), format="onnx", opset_version=15)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    got = sess.run(None, {in_name: x_sample.astype(np.float32)})[0]
    diff = float(np.max(np.abs(ref - got)))
    print(f"  [ONNX] {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) | max_diff={diff:.2e}", flush=True)
    assert diff < 1e-3, f"ONNX mismatch for {model_id}: {diff}"
    return keras_path, onnx_path, diff


def build_mobilenetv2_inference_clone(trained: tf.keras.Model, base_model: tf.keras.Model) -> tf.keras.Model:
    """Drop training-only Random* augmentation layers for clean ONNX export."""
    inp = layers.Input(shape=(128, 128, 3), name="input_image")
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenetv2_rescaling")(inp)
    x = base_model(x, training=False)
    for lname in ("global_avg_pool", "head_bn", "head_dropout_1", "head_dense_128", "head_dropout_2", "output_softmax"):
        x = trained.get_layer(lname)(x)
    return models.Model(inputs=inp, outputs=x, name="Flowers299_MobileNetV2_Infer")


def build_aug_inference_clone(trained: tf.keras.Model) -> tf.keras.Model:
    inp = layers.Input(shape=(128, 128, 3), name="input_layer")
    x = inp
    for lname in ("conv2d_1", "maxpool_1", "conv2d_2", "maxpool_2", "flatten", "dense_128", "output_layer"):
        x = trained.get_layer(lname)(x)
    return models.Model(inputs=inp, outputs=x, name="CNN_Aug_Infer")


def eval_keras(model: tf.keras.Model, x_te: np.ndarray, y_te: np.ndarray) -> dict[str, float]:
    loss, acc = model.evaluate(x_te, y_te, verbose=0)
    preds = np.argmax(model.predict(x_te, verbose=0), axis=1)
    pm, rm, fm, _ = precision_recall_fscore_support(y_te, preds, average="macro", zero_division=0)
    return {
        "test_loss": round(float(loss), 4),
        "test_acc": round(float(acc * 100), 2),
        "macro_precision": round(float(pm * 100), 2),
        "macro_recall": round(float(rm * 100), 2),
        "macro_f1": round(float(fm * 100), 2),
    }


def train_export_keras_models(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
) -> list[dict]:
    specs = [
        ("exp1_baseline_cnn", "Exp 1: Baseline CNN", "CNN (From Scratch)", build_cnn_baseline, 1e-3, 15, False),
        ("exp2_data_augmentation", "Exp 2: CNN + Augmentation", "Flip + Rot + Zoom + Bright", build_cnn_aug, 1e-3, 15, True),
        ("exp3_dropout", "Exp 3: CNN + Dropout (p=0.5)", "Dense Dropout 0.5", lambda: build_cnn_dropout(0.5), 1e-3, 15, False),
        ("exp4_batch_norm", "Exp 4: CNN + BatchNorm", "Conv/Dense + BatchNorm", build_cnn_bn, 1e-3, 15, False),
        ("exp5_lr_tuning", "Exp 5: CNN + LR Tuning (1e-4)", "Adam LR=1e-4 (stabil)", build_cnn_baseline, 1e-4, 15, False),
    ]
    sample = x_te[:8].astype(np.float32)
    entries = []

    for mid, label, method, builder, lr, epochs, drop_aug in specs:
        keras_path = MODELS_DIR / f"{mid}.keras"
        onnx_path = MODELS_DIR / f"{mid}.onnx"
        seed_all()
        if keras_path.exists():
            print(f"\n=== Resuming {mid} from {keras_path.name} ===", flush=True)
            model = tf.keras.models.load_model(keras_path)
            elapsed = 0.0
        else:
            print(f"\n=== Training {mid} ===", flush=True)
            model = builder()
            model.compile(
                optimizer=optimizers.Adam(learning_rate=lr),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            t0 = time.time()
            model.fit(x_tr, y_tr, validation_data=(x_va, y_va), batch_size=32, epochs=epochs, verbose=0)
            elapsed = time.time() - t0
        metrics = eval_keras(model, x_te, y_te)
        if onnx_path.exists():
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ref = model.predict(sample, verbose=0)
            got = sess.run(None, {sess.get_inputs()[0].name: sample})[0]
            diff = float(np.max(np.abs(ref - got)))
            assert diff < 1e-3, f"ONNX mismatch for {mid}: {diff}"
            print(f"  [ONNX cached] {onnx_path.name} | max_diff={diff:.2e}", flush=True)
            backup_p, onnx_p = keras_path, onnx_path
        else:
            infer_clone = build_aug_inference_clone(model) if drop_aug else None
            backup_p, onnx_p, diff = export_keras_and_verify(model, mid, sample, inference_model=infer_clone)
        print(f"  done in {elapsed:.1f}s | acc={metrics['test_acc']}% f1={metrics['macro_f1']}%", flush=True)
        entries.append({
            "id": mid,
            "name": label,
            "method": method,
            "framework": "TensorFlow/Keras",
            "onnx_file": onnx_p.name,
            "backup_path": str(backup_p),
            "onnx_size_mb": round(onnx_p.stat().st_size / 1e6, 2),
            "total_params": int(model.count_params()),
            "input_size": 128,
            "layout": "NHWC",
            "preprocess": "unit_01",
            "output_type": "probabilities",
            "max_onnx_diff": diff,
            "train_time_s": round(elapsed, 2),
            **metrics,
        })
        tf.keras.backend.clear_session()

    # Exp 6: MobileNetV2 two-stage transfer learning
    tl_keras = MODELS_DIR / "exp6_mobilenetv2_ft.keras"
    tl_onnx = MODELS_DIR / "exp6_mobilenetv2_ft.onnx"
    seed_all()
    if tl_keras.exists():
        print(f"\n=== Resuming exp6_mobilenetv2_ft from {tl_keras.name} ===", flush=True)
        tl_model = tf.keras.models.load_model(tl_keras)
        base_model = next(l for l in tl_model.layers if isinstance(l, tf.keras.Model) and "mobilenetv2" in l.name)
        elapsed = 0.0
    else:
        print("\n=== Training exp6_mobilenetv2_ft ===", flush=True)
        base_model = tf.keras.applications.MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights="imagenet")
        base_model.trainable = False
        aug = models.Sequential([
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(factor=15.0 / 360.0, fill_mode="reflect", seed=SEED),
            layers.RandomZoom(height_factor=(-0.10, 0.10), width_factor=(-0.10, 0.10), fill_mode="reflect", seed=SEED),
        ], name="transfer_augmentation")
        inp = layers.Input(shape=(128, 128, 3), name="input_image")
        x = aug(inp)
        x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenetv2_rescaling")(x)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
        x = layers.BatchNormalization(name="head_bn")(x)
        x = layers.Dropout(0.3, seed=SEED, name="head_dropout_1")(x)
        x = layers.Dense(128, activation="relu", name="head_dense_128")(x)
        x = layers.Dropout(0.3, seed=SEED, name="head_dropout_2")(x)
        out = layers.Dense(len(SELECTED_CLASSES), activation="softmax", name="output_softmax")(x)
        tl_model = models.Model(inputs=inp, outputs=out, name="Flowers299_MobileNetV2_TL")

        tl_model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        h_fe = tl_model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=15, batch_size=32, verbose=0)

        base_model.trainable = True
        for i, layer in enumerate(base_model.layers):
            if i < 100 or isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
        tl_model.compile(optimizer=optimizers.Adam(learning_rate=1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        tl_model.fit(
            x_tr,
            y_tr,
            validation_data=(x_va, y_va),
            epochs=30,
            initial_epoch=h_fe.epoch[-1] + 1,
            batch_size=32,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
                callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0),
            ],
            verbose=0,
        )
        elapsed = time.time() - t0
    metrics = eval_keras(tl_model, x_te, y_te)
    if tl_onnx.exists():
        sess = ort.InferenceSession(str(tl_onnx), providers=["CPUExecutionProvider"])
        ref = tl_model.predict(sample, verbose=0)
        got = sess.run(None, {sess.get_inputs()[0].name: sample})[0]
        diff = float(np.max(np.abs(ref - got)))
        assert diff < 1e-3, f"ONNX mismatch for exp6_mobilenetv2_ft: {diff}"
        backup_p, onnx_p = tl_keras, tl_onnx
    else:
        infer_tl = build_mobilenetv2_inference_clone(tl_model, base_model)
        backup_p, onnx_p, diff = export_keras_and_verify(tl_model, "exp6_mobilenetv2_ft", sample, inference_model=infer_tl)
    print(f"  done in {elapsed:.1f}s | acc={metrics['test_acc']}% f1={metrics['macro_f1']}%", flush=True)
    entries.append({
        "id": "exp6_mobilenetv2_ft",
        "name": "Exp 6: MobileNetV2 (Fine-Tuning)",
        "method": "Transfer Learning 2 Tahap",
        "framework": "TensorFlow/Keras",
        "onnx_file": onnx_p.name,
        "backup_path": str(backup_p),
        "onnx_size_mb": round(onnx_p.stat().st_size / 1e6, 2),
        "total_params": int(tl_model.count_params()),
        "input_size": 128,
        "layout": "NHWC",
        "preprocess": "unit_01",
        "output_type": "probabilities",
        "max_onnx_diff": diff,
        "train_time_s": round(elapsed, 2),
        **metrics,
    })
    tf.keras.backend.clear_session()
    return entries


class FlowersViTDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, processor: ViTImageProcessor) -> None:
        self.paths = frame["rel_path"].tolist()
        self.labels = frame["label"].tolist()
        self.processor = processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        px = self.processor(images=rgb, return_tensors="pt")["pixel_values"].squeeze(0)
        return px, int(self.labels[idx])


def train_export_vit(df: pd.DataFrame) -> dict:
    print("\n=== Training exp7_vit (google/vit-base-patch16-224) ===", flush=True)
    seed_all()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_name = "google/vit-base-patch16-224"
    processor = ViTImageProcessor.from_pretrained(model_name)

    tr_df, tmp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label"])
    va_df, te_df = train_test_split(tmp_df, test_size=0.50, random_state=SEED, stratify=tmp_df["label"])
    tr_loader = DataLoader(FlowersViTDataset(tr_df, processor), batch_size=16, shuffle=True)
    va_loader = DataLoader(FlowersViTDataset(va_df, processor), batch_size=16, shuffle=False)
    te_loader = DataLoader(FlowersViTDataset(te_df, processor), batch_size=16, shuffle=False)

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=len(SELECTED_CLASSES),
        id2label=IDX_TO_CLASS,
        label2id=CLASS_TO_IDX,
        ignore_mismatched_sizes=True,
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    epochs = 5
    total_steps = len(tr_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    def eval_loader(loader: DataLoader) -> tuple[float, float, np.ndarray, np.ndarray]:
        model.eval()
        losses, preds, targets = [], [], []
        with torch.no_grad():
            for px, lbl in loader:
                px, lbl = px.to(device), lbl.to(device)
                logits = model(pixel_values=px).logits
                losses.append(criterion(logits, lbl).item() * len(lbl))
                preds.extend(logits.argmax(dim=1).cpu().numpy())
                targets.extend(lbl.cpu().numpy())
        y_t, y_p = np.array(targets), np.array(preds)
        return float(np.sum(losses) / len(y_t)), float(accuracy_score(y_t, y_p)), y_t, y_p

    best_val, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for px, lbl in tr_loader:
            px, lbl = px.to(device), lbl.to(device)
            optimizer.zero_grad()
            loss = criterion(model(pixel_values=px).logits, lbl)
            loss.backward()
            optimizer.step()
            scheduler.step()
        va_loss, va_acc, _, _ = eval_loader(va_loader)
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  ViT Epoch {ep}/{epochs}: val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}%", flush=True)
    elapsed = time.time() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    te_loss, te_acc, y_te, y_pr = eval_loader(te_loader)
    pm, rm, fm, _ = precision_recall_fscore_support(y_te, y_pr, average="macro", zero_division=0)

    backup_dir = MODELS_DIR / "exp7_vit"
    backup_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    model_cpu.save_pretrained(backup_dir)
    processor.save_pretrained(backup_dir)

    # Export ONNX on CPU with a simple wrapper returning logits tensor
    class LogitWrapper(torch.nn.Module):
        def __init__(self, inner: ViTForImageClassification) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).logits

    wrapper = LogitWrapper(model_cpu).eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        ref = wrapper(dummy).numpy()
    onnx_path = MODELS_DIR / "exp7_vit.onnx"
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"pixel_values": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    print(f"  [ONNX] {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) | max_diff={diff:.2e} | acc={te_acc*100:.2f}%", flush=True)
    assert diff < 1e-3, f"ViT ONNX mismatch: {diff}"

    return {
        "id": "exp7_vit",
        "name": "Exp 7: Vision Transformer (ViT)",
        "method": "google/vit-base-patch16-224",
        "framework": "PyTorch/Transformers",
        "onnx_file": onnx_path.name,
        "backup_path": str(backup_dir),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "total_params": int(sum(p.numel() for p in model_cpu.parameters())),
        "input_size": 224,
        "layout": "NCHW",
        "preprocess": "vit_05",
        "output_type": "logits",
        "max_onnx_diff": diff,
        "train_time_s": round(elapsed, 2),
        "test_loss": round(te_loss, 4),
        "test_acc": round(te_acc * 100, 2),
        "macro_precision": round(float(pm * 100), 2),
        "macro_recall": round(float(rm * 100), 2),
        "macro_f1": round(float(fm * 100), 2),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, x_tr, y_tr, x_va, y_va, x_te, y_te, test_df = load_dataset()
    print(f"Loaded dataset: train={len(x_tr)} val={len(x_va)} test={len(x_te)}", flush=True)

    # Emit test_manifest.json with all 238 test images (relative paths inside Flowers299/)
    test_manifest = [
        {
            "id": i,
            "class": str(row["class"]),
            "label_idx": int(row["label"]),
            "rel_path": f"{Path(row['rel_path']).parent.name}/{Path(row['rel_path']).name}",
        }
        for i, row in test_df.iterrows()
    ]
    (MODELS_DIR / "test_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")

    entries = train_export_keras_models(x_tr, y_tr, x_va, y_va, x_te, y_te)
    entries.append(train_export_vit(df))

    manifest = {
        "classes": SELECTED_CLASSES,
        "seed": SEED,
        "test_count": len(test_manifest),
        "models": entries,
    }
    (MODELS_DIR / "models_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL 7 MODELS EXPORTED TO {MODELS_DIR}/ cleanly!", flush=True)


if __name__ == "__main__":
    main()
