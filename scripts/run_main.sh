#!/bin/bash
# 主实验：HOVER open-book 和 gold 模式

cd "$(dirname "$0")/.."

echo "========================================"
echo "Running Main Experiments"
echo "========================================"

# HOVER Open-book
echo ""
echo "1. HOVER Open-book..."
python src/run.py \
    --dataset HOVER \
    --mode open \
    --split dev \
    --output_path output/hover_open_dev.jsonl \
    --resume

# HOVER Gold
echo ""
echo "2. HOVER Gold..."
python src/run.py \
    --dataset HOVER \
    --mode gold \
    --split dev \
    --output_path output/hover_gold_dev.jsonl \
    --resume

# FEVEROUS Open-book (optional)
echo ""
echo "3. FEVEROUS Open-book (optional)..."
python src/run.py \
    --dataset FEVEROUS \
    --mode open \
    --split dev \
    --output_path output/feverous_open_dev.jsonl \
    --resume

echo ""
echo "Main experiments completed!"
