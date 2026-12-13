#!/bin/bash

# Dataset and output directories
DATA_DIR="./datasets/DIV2K_LSDIR_valid_HR"
SAVE_DIR="./results/test_folder"

# Device selection: auto, mps, or cpu
DEVICE="auto"

NUM_IMAGES=100
SCALE=4

# Model ID
# 0 = Bicubic
# 1 = Lanczos
# 2 = SPAN
# 3 = SPAN_Quantize INT8 PTQ
# 4 = SPAN_Quantize INT8 QAT

MODEL_ID=4

python3 compilation.py \
    --data_dir "$DATA_DIR" \
    --save_dir "$SAVE_DIR" \
    --num_images "$NUM_IMAGES" \
    --scale "$SCALE" \
    --device "$DEVICE" \
    --model_id "$MODEL_ID"
