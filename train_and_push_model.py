#!/usr/bin/env python3
"""
Pneumonia Model Retraining Pipeline
- Download dataset from Kaggle
- Train lightweight model (MobileNetV2)
- Convert to TFLite (tiny, <5MB)
- Push to Hugging Face
- Update GitHub repo
- Notify Telegram

Run every 2 weeks via cron.
"""
import os, sys, time, json, subprocess, datetime, shutil, traceback
from pathlib import Path

# ── Paths ──
PROJECT_DIR = Path("/opt/pneumonia")
DATA_DIR = Path("/tmp/pneumonia_data")
MODEL_DIR = Path("/tmp/pneumonia_models")
HF_CACHE = Path("/tmp/hf_cache")

# ── Telegram Notification ──
TELEGRAM_BOT_TOKEN = None
TELEGRAM_CHAT_ID = "-1004255087138"  # Topic 19190 chat
TELEGRAM_TOPIC_ID = "19190"

def _env_val(key):
    try:
        import re
        env = open("/root/.hermes/.env").read()
        m = re.search(rf"^{key}=(.*)$", env, re.M)
        return m.group(1).strip().strip('"') if m else ""
    except:
        return ""

TELEGRAM_BOT_TOKEN = _env_val("TELEGRAM_BOT_TOKEN")

def tg_send(msg, topic_id=None):
    """Send message to Telegram topic."""
    try:
        import urllib.request, urllib.parse
        params = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": msg,
            "disable_web_page_preview": "true",
            "parse_mode": "HTML"
        }
        if topic_id:
            params["message_thread_id"] = topic_id
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = urllib.parse.urlencode(params).encode()
        urllib.request.urlopen(url, data=data, timeout=30)
        return True
    except Exception as e:
        print(f"❌ Telegram send failed: {e}")
        return False


def log(msg):
    """Log with timestamp."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")
    return msg


# ── Step 0: Setup directories ──
def setup_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    log(f"Directories ready: {DATA_DIR}, {MODEL_DIR}")


# ── Step 1: Download dataset ──
def download_dataset():
    log("📥 Downloading dataset...")
    try:
        import kagglehub
        path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
        log(f"✅ Dataset downloaded to: {path}")
        return path
    except Exception as e:
        log(f"❌ Kaggle download failed: {e}")
        log("⚠️ Trying fallback...")
        # Try manual download if Kaggle API fails
        kaggle_dir = Path.home() / ".cache" / "kagglehub" / "datasets" / "paultimothymooney" / "chest-xray-pneumonia"
        if kaggle_dir.exists():
            log(f"✅ Found cached dataset at {kaggle_dir}")
            return str(kaggle_dir)
        log("❌ No cached dataset found. Need Kaggle API token.")
        return None


# ── Step 2: Train lightweight model ──
def train_model(dataset_path):
    log("🏗️ Training lightweight model...")

    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.utils import class_weight
    import numpy as np

    tf.random.set_seed(42)
    np.random.seed(42)

    # Paths
    train_dir = os.path.join(dataset_path, 'chest_xray', 'train')
    val_dir = os.path.join(dataset_path, 'chest_xray', 'val')

    # Data augmentation & generators
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 16  # Reduced for VPS memory

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', shuffle=True
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', shuffle=False
    )

    # Lightweight MobileNetV2 model
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # Freeze base first

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )

    model.summary(print_fn=lambda x: log(f"  {x}"))

    # Class weights for imbalance
    class_weights = class_weight.compute_class_weight(
        'balanced', classes=np.unique(train_gen.classes), y=train_gen.classes
    )
    class_weights = dict(enumerate(class_weights))
    log(f"📊 Class weights: {class_weights}")

    # Callbacks
    callbacks_list = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_DIR / 'best_model.h5'),
            monitor='val_accuracy', save_best_only=True
        )
    ]

    # Train (fewer epochs for VPS)
    EPOCHS = 15
    log(f"🚀 Training {EPOCHS} epochs...")
    history = model.fit(
        train_gen, epochs=EPOCHS, validation_data=val_gen,
        class_weight=class_weights, callbacks=callbacks_list, verbose=1
    )

    # Evaluate on test set
    test_dir = os.path.join(dataset_path, 'chest_xray', 'test')
    test_gen = val_datagen.flow_from_directory(
        test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', shuffle=False
    )

    test_loss, test_acc, test_auc, test_prec, test_rec = model.evaluate(test_gen, verbose=0)
    log(f"✅ Test Accuracy: {test_acc:.4f}")
    log(f"✅ Test AUC: {test_auc:.4f}")
    log(f"✅ Test Precision: {test_prec:.4f}")
    log(f"✅ Test Recall: {test_rec:.4f}")
    log(f"✅ Test F1: {2 * test_prec * test_rec / (test_prec + test_rec + 1e-8):.4f}")

    return {
        'accuracy': float(test_acc),
        'auc': float(test_auc),
        'precision': float(test_prec),
        'recall': float(test_rec),
        'f1': float(2 * test_prec * test_rec / (test_prec + test_rec + 1e-8)),
        'model': model,
        'history': history.history
    }


# ── Step 3: Convert to TFLite ──
def convert_to_tflite(model):
    log("🔄 Converting to TFLite...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Try quantization (makes model smaller & faster)
    try:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        tflite_model = converter.convert()
        model_type = "quantized"
    except Exception as e:
        log(f"⚠️ Quantization failed, using float32: {e}")
        tflite_model = converter.convert()
        model_type = "float32"

    # Save model
    model_file = MODEL_DIR / "modelbarukecil.tflite"
    model_file.write_bytes(tflite_model)

    file_size = model_file.stat().st_size / 1024 / 1024
    log(f"✅ TFLite model saved: {model_file} ({file_size:.2f} MB) [type: {model_type}]")

    # Generate assets.json
    assets = {
        "labels": ["Normal", "Pneumonia"],
        "threshold": 0.382,
        "input_size": [1, 224, 224, 3],
        "scale": "x/255",
        "backbone": "MobileNetV2",
        "model_type": model_type,
        "version": f"v{datetime.date.today().isoformat()}"
    }
    assets_file = MODEL_DIR / "assets.json"
    assets_file.write_text(json.dumps(assets, indent=2))
    log(f"✅ Assets generated: {assets_file}")

    return str(model_file), assets


# ── Step 4: Push to Hugging Face ──
def push_to_huggingface(model_path, assets_path, metrics):
    log("☁️ Pushing to Hugging Face...")
    try:
        from huggingface_hub import HfApi, login

        # Try login from env
        hf_token = os.environ.get("HF_TOKEN", "")
        if not hf_token:
            log("⚠️ HF_TOKEN not set, pushing to GitHub instead")
            return False

        api = HfApi(token=hf_token)
        repo_id = "palawakampa/Pneumonia"

        # Upload files
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo="modelbarukecil.tflite",
            repo_id=repo_id,
            repo_type="model"
        )

        api.upload_file(
            path_or_fileobj=assets_path,
            path_in_repo="assets.json",
            repo_id=repo_id,
            repo_type="model"
        )

        # Upload metrics as README
        readme = f"""---
language: en
license: mit
tags:
- pneumonia
- chest-xray
- medical-imaging
- tflite
- mobilenetv2
---

# Pneumonia Detection Model

## Model Info
- **Backbone**: MobileNetV2
- **Input**: 224×224 RGB
- **Output**: Normal / Pneumonia

## Test Metrics (auto-generated {datetime.date.today().isoformat()})
| Metric | Value |
|--------|-------|
| Accuracy | {metrics['accuracy']:.4f} |
| AUC | {metrics['auc']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1 Score | {metrics['f1']:.4f} |

## Usage
```python
# Load model with TFLite
import tflite_runtime.interpreter as tflite
interp = tflite.Interpreter(model_path="modelbarukecil.tflite")
interp.allocate_tensors()
```
"""
        api.upload_file(
            path_or_fileobj=readme.encode(),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model"
        )

        log(f"✅ Pushed to Hugging Face: {repo_id}")
        return True

    except Exception as e:
        log(f"⚠️ HF push failed: {e}")
        return False


# ── Step 5: Update GitHub repo ──
def update_github_repo():
    log("🐙 Updating GitHub repo...")
    try:
        # Clone latest
        repo_path = Path("/opt/pneumonia")

        # Copy new model files to repo
        import shutil
        src_model = MODEL_DIR / "modelbarukecil.tflite"
        src_assets = MODEL_DIR / "assets.json"

        if src_model.exists():
            # Update model in repo (we'll push the TFLite file)
            dest_model = repo_path / "modelbarukecil.tflite"
            shutil.copy2(src_model, dest_model)
            log(f"✅ Copied model to repo: {dest_model}")

        if src_assets.exists():
            dest_assets = repo_path / "assets.json"
            shutil.copy2(src_assets, dest_assets)
            log(f"✅ Copied assets to repo: {dest_assets}")

        # Git commit & push
        subprocess.run(
            ["git", "-C", str(repo_path), "add", "."],
            capture_output=True, text=True
        )

        # Get current model metrics for commit message
        metrics_data = json.load(open(MODEL_DIR / "assets.json"))
        commit_msg = f"🤖 Auto-train: {metrics_data.get('model_type', 'tflite')} model — {datetime.date.today().isoformat()}"

        result = subprocess.run(
            ["git", "-C", str(repo_path), "commit", "-m", commit_msg],
            capture_output=True, text=True
        )

        if "nothing to commit" not in result.stdout.lower():
            push_result = subprocess.run(
                ["git", "-C", str(repo_path), "push"],
                capture_output=True, text=True, timeout=60
            )
            if push_result.returncode == 0:
                log("✅ GitHub repo updated!")
                return True
            else:
                log(f"⚠️ Push failed: {push_result.stderr}")
                return False
        else:
            log("ℹ️ No changes to commit")
            return True

    except Exception as e:
        log(f"❌ GitHub update failed: {e}")
        traceback.print_exc()
        return False


# ── Step 6: Cleanup old files ──
def cleanup_old_models():
    log("🧹 Cleaning up old model files...")

    # Remove old models from repo
    repo_models = Path("/opt/pneumonia")
    for f in repo_models.glob("*.h5"):
        if f.name != "modelbarukecil.tflite":
            f.unlink()
            log(f"  Removed old: {f}")

    # Clean temp training data (save space)
    if DATA_DIR.exists():
        # Keep dataset structure but remove heavy intermediate files
        for f in DATA_DIR.glob("*.h5"):
            f.unlink()
        log(f"🧹 Cleaned {DATA_DIR}")

    # Remove model cache from disk (keep only what's needed)
    for f in MODEL_DIR.glob("*.h5"):
        f.unlink()
        log(f"  Removed temp model: {f}")

    log("✅ Cleanup complete")


# ── Main Pipeline ──
def main():
    log("=" * 60)
    log("🩺 PNEUMONIA MODEL RETRAINING PIPELINE")
    log(f"📅 {datetime.date.today().isoformat()}")
    log("=" * 60)

    start_time = time.time()

    try:
        # Step 0
        setup_dirs()

        # Step 1: Download dataset
        dataset_path = download_dataset()
        if not dataset_path:
            log("❌ Cannot proceed without dataset")
            msg = f"❌ Model retraining FAILED\n\nNo dataset available.\nCheck Kaggle API token or manual download.\n\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            tg_send(msg, TELEGRAM_TOPIC_ID)
            sys.exit(1)

        # Step 2: Train
        metrics = train_model(dataset_path)
        if not metrics:
            log("❌ Training failed")
            msg = f"❌ Model training FAILED\n\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            tg_send(msg, TELEGRAM_TOPIC_ID)
            sys.exit(1)

        # Step 3: Convert to TFLite
        model_path, assets = convert_to_tflite(metrics['model'])

        # Step 4: Push to Hugging Face
        hf_success = push_to_huggingface(model_path, str(assets), metrics)

        # Step 5: Update GitHub
        gh_success = update_github_repo()

        # Step 6: Cleanup
        cleanup_old_models()

        # Build success message
        elapsed = time.time() - start_time
        metrics_html = f"""
<b>🩺 MODEL RETRAINING COMPLETE</b>

<b>📅 Date:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
<b>⏱️ Duration:</b> {elapsed:.0f}s ({elapsed/60:.1f} min)

<b>📊 Test Metrics:</b>
• Accuracy: <b>{metrics['accuracy']:.4f}</b>
• AUC: <b>{metrics['auc']:.4f}</b>
• Precision: <b>{metrics['precision']:.4f}</b>
• Recall: <b>{metrics['recall']:.4f}</b>
• F1 Score: <b>{metrics['f1']:.4f}</b>

<b>📦 Model:</b> TFLite ({model_path.stat().st_size/1024/1024:.2f} MB)
<b>☁️ Hugging Face:</b> {'✅' if hf_success else '❌'}
<b>🐙 GitHub:</b> {'✅' if gh_success else '❌'}

<b>🌐 Live:</b> https://pneumonia.indraseptianto.my.id
"""
        tg_send(metrics_html, TELEGRAM_TOPIC_ID)
        log("✅ Pipeline completed successfully!")

    except Exception as e:
        elapsed = time.time() - start_time
        log(f"❌ Pipeline FAILED after {elapsed:.0f}s: {e}")
        traceback.print_exc()

        msg = f"""❌ MODEL RETRAINING FAILED

⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
⏱️ Ran for {elapsed:.0f}s

Error: {str(e)}

{traceback.format_exc()[-500:]}
"""
        tg_send(msg, TELEGRAM_TOPIC_ID)
        sys.exit(1)


if __name__ == "__main__":
    main()
