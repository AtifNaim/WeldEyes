#!/bin/bash
# WeldEyes: compile ONE uploaded YOLO .pt into a Hailo-8L .hef
# Usage: compile_script.sh <uploaded .pt> <job work dir>
set -euo pipefail
export PYTHONUNBUFFERED=1

PT_IN="${1:?usage: compile_script.sh <model.pt> <work_dir>}"
WORK="${2:?usage: compile_script.sh <model.pt> <work_dir>}"

[ -s "$PT_IN" ] || { echo "ERROR: input model not found or empty: $PT_IN"; exit 2; }
mkdir -p "$WORK"
cd "$WORK"

# Keep the same file names as before so the .hef network name is unchanged for the IRIV
cp "$PT_IN" best_welding_model.pt

echo "=== Starting Hailo DFC Model Compilation (job $(basename "$WORK")) ==="
echo "Input model: $(stat -c %s best_welding_model.pt) bytes, sha256 $(sha256sum best_welding_model.pt | cut -c1-16)"

echo "Step 1: Exporting PyTorch model to ONNX..."
yolo export model="$WORK/best_welding_model.pt" format=onnx imgsz=224 opset=11

echo "Step 2: Parsing ONNX to Hailo Archive (.har)..."
hailo parser onnx best_welding_model.onnx --hw-arch hailo8l --har-path best_welding_model.har

echo "Step 3: Quantizing & Optimizing model..."
hailo optimize best_welding_model.har --hw-arch hailo8l --use-random-calib-set

echo "Step 4: Compiling to Hailo Executable Format (.hef)..."
hailo compiler best_welding_model_optimized.har --hw-arch hailo8l

[ -s best_welding_model.hef ] || { echo "ERROR: compiler finished but best_welding_model.hef was not created"; exit 3; }
echo "Output: best_welding_model.hef ($(stat -c %s best_welding_model.hef) bytes)"
echo "=== Hailo HEF Compilation Successful! ==="
