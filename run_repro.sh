#!/bin/bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate labram

# 두 A6000만 사용 (CUDA 순서: 0=A6000, 1=A6000, 2=Quadro P400)
export CUDA_VISIBLE_DEVICES=0,1

cd "$(dirname "$(realpath "$0")")"
CKPT=./checkpoints/labram-base.pth
PORT=29600

run() {
    local TAG=$1; shift
    local OUT=./checkpoints/repro_${TAG}
    local LOG=./log/repro_${TAG}
    mkdir -p "$OUT" "$LOG"
    echo "========================================"
    echo "[$TAG] 시작: $(date)"
    echo "========================================"
    OMP_NUM_THREADS=1 torchrun --nnodes=1 --nproc_per_node=2 --master_port=$PORT \
        run_class_finetuning.py \
        --output_dir "$OUT" --log_dir "$LOG" \
        --model labram_base_patch200_200 \
        --finetune "$CKPT" \
        --weight_decay 0.05 --lr 5e-4 \
        --warmup_epochs 5 --epochs 50 \
        --layer_decay 0.65 --drop_path 0.1 \
        --disable_rel_pos_bias --abs_pos_emb --disable_qkv_bias --seed 0 \
        "$@"
    PORT=$((PORT + 1))
    echo "[$TAG] 완료: $(date)"
}

# ── 1. Baseline ────────────────────────────────────────────
# 완료됨 (skip)
# run tuev_base   --dataset TUEV --batch_size 64 --update_freq 4
# run tuab_base   --dataset TUAB --batch_size 64 --update_freq 1

# ── 2. ToMe r=4 ────────────────────────────────────────────
run tuev_tome_r4  --dataset TUEV --batch_size 64 --update_freq 4 --tome_r 4
run tuab_tome_r4  --dataset TUAB --batch_size 64 --update_freq 1 --tome_r 4

# ── 3. Spatial ToMe ────────────────────────────────────────
run tuev_spatial_tome \
    --dataset TUEV --batch_size 64 --update_freq 4 \
    --spatial_tome_schedule "0,0,6,6,6,6,6,6,6,6,6,6" --spatial_tome_alpha 0.3

run tuab_spatial_tome \
    --dataset TUAB --batch_size 64 --update_freq 1 \
    --spatial_tome_schedule "8,8,8,8,8,8,8,8,8,8,8,8" --spatial_tome_alpha 0.3

# ── 4. Spatial ToMe 0686 ───────────────────────────────────
run tuev_spatial_tome_0686 \
    --dataset TUEV --batch_size 64 --update_freq 4 \
    --spatial_tome_schedule "0,0,0,0,0,0,8,8,8,8,8,8" --spatial_tome_alpha 0.3

run tuab_spatial_tome_0686 \
    --dataset TUAB --batch_size 64 --update_freq 1 \
    --spatial_tome_schedule "0,0,0,0,0,0,8,8,8,8,8,8" --spatial_tome_alpha 0.3

echo "========================================"
echo "전체 완료: $(date)"
echo "========================================"
