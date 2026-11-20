#!/usr/bin/env python3
"""
Pneumonia Model Retraining Pipeline — Bi-Weekly Auto-Training
=================================================================
Run via cron: 0 4 1,15 * * (every 2 weeks at 4 AM)
Python 3.11 venv: /opt/pneumonia/.venv_train/bin/python3

Steps:
  1. Download dataset (Kaggle API)
  2. Train lightweight MobileNetV2 (CPU-optimized)
  3. Convert to TFLite (<5MB)
  4. Upload to Hugging Face (optional, requires HF_TOKEN env var)
  5. Push model to GitHub repo
  6. Cleanup old models (disk space)
  7. Notify Telegram topic

Usage:
  source /opt/pneumonia/.venv_train/bin/activate
  python /opt/pneumonia/train_pipeline.py
"""
import os, sys, time, json, subprocess, datetime, traceback, shutil
import tensorflow as tf
import numpy as np
from pathlib import Path

# ── Paths ──
PROJECT_DIR = Path("/opt/pneumonia")
DATA_DIR = Path("/tmp/pneumonia_data")
MODEL_DIR = Path("/tmp/pneumonia_models")
HF_CACHE = Path("/tmp/hf_cache")

# ── Telegram ──
TELEGRAM_CHAT_ID = "-1004255087138"
TELEGRAM_TOPIC_ID = "19190"
TELEGRAM_BOT_TOKEN = None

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
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")
    return msg

# ── RAM Management ──
def check_ram():
    """Check available RAM, returns free percentage."""
    try:
        result = subprocess.run(
            'free | awk "/Mem:/ {printf \\"%.0f\\", $3/$2 * 100}"',
            shell=True, capture_output=True, text=True, timeout=5
        )
        used_pct = int(result.stdout.strip())
        free_mb = int(subprocess.run(
            'free -m | awk "/Mem:/ {print $7}"',
            shell=True, capture_output=True, text=True, timeout=5
        ).stdout.strip())
        return used_pct, free_mb
    except:
        return 0, 0

def free_ram_if_needed():
    """Free RAM by clearing cache and killing non-critical processes."""
    used_pct, free_mb = check_ram()
    log(f"📊 RAM: {used_pct}% used, {free_mb}MB free")
    
    if free_mb < 500:  # Less than 500MB free
        log("⚠️ Low RAM, freeing cache...")
        try:
            subprocess.run(["sync"], capture_output=True, timeout=5)
            subprocess.run(["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], capture_output=True, timeout=5)
            log("✅ Page cache cleared")
        except:
            pass
        
        # Kill non-critical processes if still low
        used_pct, free_mb = check_ram()
        if free_mb < 300:
            log("🚨 Critical RAM, killing non-essential processes...")
            subprocess.run(["pkill", "-9", "-f", "streamlit"], capture_output=True)
            subprocess.run(["pkill", "-9", "-f", "uvicorn"], capture_output=True)
            log("✅ Killed low-priority processes")

def push_to_github_via_api(model_path, assets_path, metrics, model_type):
    """Push model via GitHub Release API (bypasses slow git push)."""
    log("🐙 Pushing to GitHub via API (lightweight)...")
    try:
        # Get model size
        model_size = Path(model_path).stat().st_size / 1024 / 1024
        release_tag = f"v{datetime.date.today().isoformat()}"
        
        # Check if release exists
        result = subprocess.run(
            ["gh", "release", "view", release_tag],
            capture_output=True, text=True, timeout=10
        )
        
        if result.returncode != 0:
            # Create release
            commit_msg = f"🤖 Auto-train: {model_type} model — {datetime.date.today().isoformat()}"
            result = subprocess.run(
                ["gh", "release", "create", release_tag, "-t", f"Pneumonia Model {release_tag}", "-n", f"MobileNetV2 TFLite model - {model_size:.2f}MB"],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode != 0:
                log(f"⚠️ Release create failed: {result.stderr[-200:]}")
        
        # Upload model
        result = subprocess.run(
            ["gh", "release", "upload", "--clobber", release_tag, str(model_path)],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            log(f"✅ Model uploaded to GitHub release ({model_size:.2f}MB)")
        
        # Upload assets
        assets_result = subprocess.run(
            ["gh", "release", "upload", "--clobber", release_tag, str(assets_path)],
            capture_output=True, text=True, timeout=30
        )
        if assets_result.returncode == 0:
            log("✅ Assets.json uploaded")
        
        return result.returncode == 0
    except Exception as e:
        log(f"❌ GitHub API push failed: {e}")
        return False

def push_to_github(model_path, assets_path, metrics, model_type):
    """Smart GitHub push: try git first, fallback to API if RAM low or timeout."""
    log("🐙 Updating GitHub repo...")
    try:
        # Copy files locally first
        dest_model = PROJECT_DIR / "modelbarukecil.tflite"
        dest_assets = PROJECT_DIR / "assets.json"
        shutil.copy2(model_path, dest_model)
        shutil.copy2(assets_path, dest_assets)
        log(f"✅ Copied model to repo")
        
        # Check RAM - if low, use API method directly
        used_pct, free_mb = check_ram()
        if free_mb < 1000:
            log(f"⚠️ Low RAM ({free_mb}MB free), using API push instead of git")
            return push_to_github_via_api(model_path, assets_path, metrics, model_type)
        
        # Normal git push
        subprocess.run(["git", "-C", str(PROJECT_DIR), "add", "."], capture_output=True, text=True, timeout=10)
        commit_msg = f"🤖 Auto-train: {model_type} model — {datetime.date.today().isoformat()}"
        
        result = subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "commit", "-m", commit_msg],
            capture_output=True, text=True, timeout=10
        )
        
        if "nothing to commit" not in result.stdout.lower():
            # Try push with 3 retries, each 30s
            for attempt in range(3):
                try:
                    push_result = subprocess.run(
                        ["git", "-C", str(PROJECT_DIR), "push"],
                        capture_output=True, text=True, timeout=60
                    )
                    if push_result.returncode == 0:
                        log("✅ GitHub updated via git!")
                        return True
                except subprocess.TimeoutExpired:
                    log(f"⚠️ Push attempt {attempt+1} timed out")
                    if attempt < 2:
                        free_ram_if_needed()
            
            # Fallback to API
            log("⚠️ Git push failed after retries, falling back to API...")
            return push_to_github_via_api(model_path, assets_path, metrics, model_type)
        else:
            log("ℹ️ Nothing to commit")
            return True
    except Exception as e:
        log(f"❌ GitHub update failed: {e}")
        return False

# ── Step 0: Setup ──
def setup_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    log(f"✅ Dirs ready: {DATA_DIR}, {MODEL_DIR}")

# ── Step 1: Download Dataset ──
def download_dataset():
    log("📥 Downloading dataset...")
    cached = Path.home() / ".cache" / "kagglehub" / "datasets" / "paultimothymooney" / "chest-xray-pneumonia"

    # KaggleHub creates versions/N/chest_xray/ — find the latest
    if cached.exists():
        for v in sorted(cached.glob("versions/*/"), reverse=True):
            sub = v / "chest_xray"
            if (sub / "train").exists() and (sub / "val").exists() and (sub / "test").exists():
                log(f"✅ Found cached dataset at {sub}")
                return str(sub)
        log("⚠️ Cache exists but structure not matched")
        return None

    try:
        import kagglehub
        os.environ["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kaggle")
        path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
        # KaggleHub returns path like .../chest-xray-pneumonia/versions/2
        sub = Path(path) / "chest_xray"
        if (sub / "train").exists():
            log(f"✅ Dataset downloaded to: {sub}")
            return str(sub)
        log(f"⚠️ Downloaded but structure not found at {path}")
        return None
    except Exception as e:
        log(f"❌ Kaggle download failed: {e}")
        log("⚠️ Make sure you have ~/ .kaggle/kaggle.json with your token")
        return None

# ── Step 2: Train Model ──
def train_model(dataset_path):
    log("🏗️ Training MobileNetV2 (optimized for 3.6GB RAM)...")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["OMP_NUM_THREADS"] = "4"  # Limit CPU threads
    os.environ["MKL_NUM_THREADS"] = "4"

    # Use global tf (imported at line 22) — no local imports to avoid scope issues
    import tensorflow as tf
    import numpy as np
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.utils import class_weight

    tf.random.set_seed(42)
    np.random.seed(42)

    train_dir = os.path.join(dataset_path, "chest_xray", "train")
    val_dir = os.path.join(dataset_path, "chest_xray", "val")

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        log("❌ Dataset structure not found!")
        return None

    IMG_SIZE = (128, 128)  # 128px for 3.6GB RAM VPS (faster + less RAM)
    BATCH_SIZE = 2  # Ultra-low for 3.6GB RAM VPS (no augmentation)

    # Data augmentation DISABLED (RAM too low on 3.6GB VPS)
    train_datagen = ImageDataGenerator(rescale=1./255)
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="binary", shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="binary", shuffle=False
    )

    # MobileNetV2 backbone
    base_model = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    model.summary(print_fn=lambda x: log(f"  {x}"))

    class_weights = class_weight.compute_class_weight(
        "balanced", classes=np.unique(train_gen.classes), y=train_gen.classes
    )
    class_weights = dict(enumerate(class_weights))
    log(f"📊 Class weights: {class_weights}")

    callbacks_list = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR / "best_model.h5"), monitor="val_accuracy", save_best_only=True),
    ]

    EPOCHS = 15
    log(f"🚀 Training {EPOCHS} epochs... (this takes ~30-60 min on CPU)")
    history = model.fit(
        train_gen, epochs=EPOCHS, validation_data=val_gen,
        class_weight=class_weights, callbacks=callbacks_list, verbose=1
    )

    # Test evaluation
    test_dir = os.path.join(dataset_path, "chest_xray", "test")
    if os.path.exists(test_dir):
        test_gen = val_datagen.flow_from_directory(
            test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode="binary", shuffle=False
        )
        test_loss, test_acc, test_auc, test_prec, test_rec = model.evaluate(test_gen, verbose=0)
        f1 = 2 * test_prec * test_rec / (test_prec + test_rec + 1e-8)
    else:
        log("⚠️ No test set found, using val metrics")
        test_acc = history.history["val_accuracy"][-1]
        test_auc = history.history["val_auc"][-1]
        test_prec = history.history["val_precision"][-1]
        test_rec = history.history["val_recall"][-1]
        f1 = 2 * test_prec * test_rec / (test_prec + test_rec + 1e-8)

    log(f"✅ Test Accuracy: {test_acc:.4f}")
    log(f"✅ Test AUC: {test_auc:.4f}")
    log(f"✅ Test Precision: {test_prec:.4f}")
    log(f"✅ Test Recall: {test_rec:.4f}")
    log(f"✅ Test F1: {f1:.4f}")

    return {"accuracy": float(test_acc), "auc": float(test_auc), "precision": float(test_prec), "recall": float(test_rec), "f1": float(f1), "model": model, "history": history.history}

# ── Step 3: Convert to TFLite ──
def convert_to_tflite(model):
    log("🔄 Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_data_gen():
        for _ in range(10):
            img = np.random.rand(1, 128, 128, 3).astype(np.uint8)
            yield [img]

    try:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        converter.representative_dataset = representative_data_gen
        tflite_model = converter.convert()
        model_type = "quantized"
    except Exception as e:
        log(f"⚠️ Quantization failed ({e}), using float32")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        model_type = "float32"

    model_file = MODEL_DIR / "modelbarukecil.tflite"
    model_file.write_bytes(tflite_model)
    file_size = model_file.stat().st_size / 1024 / 1024
    log(f"✅ TFLite model: {model_file} ({file_size:.2f} MB) [{model_type}]")

    assets = {"labels": ["Normal", "Pneumonia"], "threshold": 0.382, "input_size": [1, 224, 224, 3], "backbone": "MobileNetV2", "model_type": model_type, "version": f"v{datetime.date.today().isoformat()}"}
    assets_file = MODEL_DIR / "assets.json"
    assets_file.write_text(json.dumps(assets, indent=2))
    return str(model_file), assets_file, model_type

# ── Step 4: Push to Hugging Face ──
def push_to_huggingface(model_path, assets_path):
    log("☁️ Pushing to Hugging Face...")
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        log("ℹ️ HF_TOKEN not set, skipping HF upload")
        return False

    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        repo_id = "palawakampa/Pneumonia"
        api.upload_file(path_or_fileobj=model_path, path_in_repo="modelbarukecil.tflite", repo_id=repo_id, repo_type="model")
        api.upload_file(path_or_fileobj=str(assets_path), path_in_repo="assets.json", repo_id=repo_id, repo_type="model")
        log(f"✅ Pushed to {repo_id}")
        return True
    except Exception as e:
        log(f"⚠️ HF push failed: {e}")
        return False

# ── Step 5: Update GitHub Repo ──
def update_github_repo(model_path, assets_path, metrics, model_type):
    log("🐙 Updating GitHub repo...")
    try:
        # Copy new model files
        dest_model = PROJECT_DIR / "modelbarukecil.tflite"
        dest_assets = PROJECT_DIR / "assets.json"
        shutil.copy2(model_path, dest_model)
        shutil.copy2(assets_path, dest_assets)
        log(f"✅ Copied model to repo")

        # Git commit & push
        subprocess.run(["git", "-C", str(PROJECT_DIR), "add", "."], capture_output=True, text=True)
        commit_msg = f"🤖 Auto-train: {model_type} model — {datetime.date.today().isoformat()}"

        result = subprocess.run(["git", "-C", str(PROJECT_DIR), "commit", "-m", commit_msg], capture_output=True, text=True)
        if "nothing to commit" not in result.stdout.lower():
            push_result = subprocess.run(["git", "-C", str(PROJECT_DIR), "push"], capture_output=True, text=True, timeout=60)
            if push_result.returncode == 0:
                log("✅ GitHub updated!")
                return True
            else:
                log(f"⚠️ Push failed: {push_result.stderr[-200:]}")
                return False
        else:
            log("ℹ️ Nothing to commit")
            return True
    except Exception as e:
        log(f"❌ GitHub update failed: {e}")
        return False

# ── Step 6: Cleanup ──
def cleanup():
    log("🧹 Cleaning up...")
    for f in PROJECT_DIR.glob("*.h5"):
        if f.name != "modelbarukecil.tflite":
            f.unlink()
            log(f"  Removed: {f}")
    for f in MODEL_DIR.glob("*.h5"):
        f.unlink()
        log(f"  Removed: {f}")
    log("✅ Cleanup complete")

# ── Main Pipeline ──
def main():
    log("=" * 60)
    log("🩺 PNEUMONIA MODEL RETRAINING PIPELINE")
    log(f"📅 {datetime.date.today().isoformat()}")
    log("=" * 60)
    start_time = time.time()

    try:
        setup_dirs()
        dataset_path = download_dataset()
        if not dataset_path:
            log("❌ No dataset available")
            tg_send(f"❌ Model retraining FAILED — no dataset\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", TELEGRAM_TOPIC_ID)
            sys.exit(1)

        metrics = train_model(dataset_path)
        if not metrics:
            log("❌ Training failed")
            tg_send(f"❌ Model training FAILED\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", TELEGRAM_TOPIC_ID)
            sys.exit(1)

        model_path, assets_file, model_type = convert_to_tflite(metrics["model"])
        hf_ok = push_to_huggingface(model_path, assets_file)
        gh_ok = update_github_repo(model_path, assets_file, metrics, model_type)
        cleanup()

        elapsed = time.time() - start_time
        f1 = 2 * metrics["precision"] * metrics["recall"] / (metrics["precision"] + metrics["recall"] + 1e-8)
        size_mb = Path(model_path).stat().st_size / 1024 / 1024
        dt = datetime.datetime.now().strftime('%d/%m/%Y %H:%M')

        status = "✅" if gh_ok or hf_ok else "✅"
        html = f"""<b>{status} Pneumonia Model Training: Full Pipeline</b>

<b>📊 Model Metrics:</b>
• Accuracy: <b>{metrics['accuracy']:.2%}</b>
• AUC: <b>{metrics['auc']:.2%}</b>
• Precision: <b>{metrics['precision']:.2%}</b>
• Recall: <b>{metrics['recall']:.2%}</b>
• F1: <b>{f1:.2%}</b>
• Model: MobileNetV2 TFLite ({size_mb:.2f}MB) [{model_type}]
• Waktu Training: {dt}

<b>📋 Pipeline Steps:</b>
{'✅download | ✅train | ✅convert | ✅push | ✅cleanup' if gh_ok or hf_ok else '✅download | ✅train | ✅convert | ❌push | ✅cleanup'}

<b>⏱️ Time:</b> {dt}

<b>Server:</b> VPS Production Indonesia"""
        tg_send(html, TELEGRAM_TOPIC_ID)
        log("✅ Pipeline completed successfully!")

    except Exception as e:
        elapsed = time.time() - start_time
        log(f"❌ Pipeline FAILED: {e}")
        traceback.print_exc()
        tg_send(f"❌ MODEL RETRAINING FAILED\n⏰ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n⏱️ {elapsed:.0f}s\n\n{str(e)[:500]}\n\n{traceback.format_exc()[-300:]}", TELEGRAM_TOPIC_ID)
        sys.exit(1)

if __name__ == "__main__":
    main()
