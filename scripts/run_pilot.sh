#!/bin/bash
# 试跑 50 条样本

cd "$(dirname "$0")/.."

echo "========================================"
echo "Running Pilot Test (50 samples)"
echo "========================================"

python src/run.py \
    --dataset HOVER \
    --mode open \
    --split dev \
    --pilot_num 50 \
    --output_path output/hover_open_dev_pilot50.jsonl

echo ""
echo "Pilot run completed!"
echo "Check output/hover_open_dev_pilot50.jsonl for results"
