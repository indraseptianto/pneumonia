#!/bin/bash
# Download Pneumonia X-Ray dataset without Kaggle API
# Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
# Mirror: https://github.com/Pithikos/...

set -e
DATA_DIR="/tmp/pneumonia_data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "📥 Downloading Chest X-Ray Pneumonia Dataset..."

# Check if already downloaded
if [ -f "$DATA_DIR/chest_xray.zip" ]; then
    echo "✅ Already downloaded"
else
    echo "⬇️ Downloading from GitHub mirror..."
    wget -q --show-progress -O chest_xray.zip "https://github.com/Pithikos/Chest-X-Ray-Pneumonia/archive/master.zip" 2>&1 || {
        echo "⚠️ GitHub mirror failed, trying Kaggle direct..."
        # Fallback: try kaggle CLI
        kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p $DATA_DIR 2>&1 || {
            echo "❌ All download methods failed"
            exit 1
        }
    }
fi

# Extract
if [ -f "$DATA_DIR/chest_xray.zip" ]; then
    echo "📦 Extracting..."
    if [ -f "$DATA_DIR/Chest-X-Ray-Pneumonia-master/chest_xray" ]; then
        mv Chest-X-Ray-Pneumonia-master chest_xray
    else
        unzip -o chest_xray.zip
    fi
    echo "✅ Dataset ready at $DATA_DIR"
fi

ls -la "$DATA_DIR"
