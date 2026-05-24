#!/bin/bash
# 消融实验

cd "$(dirname "$0")/.."

echo "========================================"
echo "Running Ablation Experiments"
echo "========================================"

# Ablation A: 无 DAG 依赖
echo ""
echo "1. Ablation A: No DAG Dependency..."
python src/run.py \
    --dataset HOVER \
    --mode open \
    --split dev \
    --ablation no_dag \
    --output_path output/hover_open_dev_no_dag.jsonl \
    --resume

# Ablation B: 无逻辑图
echo ""
echo "2. Ablation B: No Logic Graph..."
python src/run.py \
    --dataset HOVER \
    --mode open \
    --split dev \
    --ablation no_graph \
    --output_path output/hover_open_dev_no_graph.jsonl \
    --resume

# Ablation C: 同时无 DAG 和逻辑图
echo ""
echo "3. Ablation C: No DAG and No Logic Graph..."
python src/run.py \
    --dataset HOVER \
    --mode open \
    --split dev \
    --ablation no_both \
    --output_path output/hover_open_dev_no_both.jsonl \
    --resume

echo ""
echo "Ablation experiments completed!"
