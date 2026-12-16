#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-data/coco2017}"
mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

echo "[1/3] Downloading COCO 2017 annotations..."
if [ ! -d "annotations" ]; then
  wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q annotations_trainval2017.zip
  rm -f annotations_trainval2017.zip
fi

echo "[2/3] Downloading COCO 2017 val2017 (~1 GB)..."
if [ ! -d "val2017" ]; then
  wget -c http://images.cocodataset.org/zips/val2017.zip
  unzip -q val2017.zip
  rm -f val2017.zip
fi

echo "[3/3] Downloading COCO 2017 train2017 (~18 GB)..."
if [ ! -d "train2017" ]; then
  wget -c http://images.cocodataset.org/zips/train2017.zip
  unzip -q train2017.zip
  rm -f train2017.zip
fi

echo "[Done] COCO 2017 ready at $(pwd)"
