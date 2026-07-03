#!/usr/bin/env bash
# CBraMod5 — Spatial Channel Reduction (Prune)  4-way method comparison
#
# Phase 2와 동일한 4-way 비교를 CBraMod5 pruning 방식으로 수행.
#
# 사용법:
#   bash run_cbramod5.sh <BEST_SCHEDULE> <RATIO>
#
# 예시:
#   bash run_cbramod5.sh "0,0,0,0,0,0,0,0,0,1,1,1" 0.2
#   bash run_cbramod5.sh "0,0,0,0,0,0,0,1,1,1,1,1" 0.3
#
# 비교 대상:
#   B0 : none             -- baseline (no reduction)
#   C2 : bipartite_merge  -- Standard ToMe (CBraMod4와 동일)
#   C3 : importance_prune -- Fast Prune
#   C4 : spatial_prune    -- Spatial Fast Prune (alpha=0.3)
#
# 실험 중 오류 발생 시: 해당 실험 SKIP + ERRORS.log 기록 후 다음 실험 진행
#
# 환경변수로 덮어쓰기 가능 (master script에서 주입):
#   PYTHON, CUDA, LOG_DIR, CKPT_DIR, EXP_PREFIX

set -uo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <BEST_SCHEDULE> <RATIO>"
    echo "  BEST_SCHEDULE : comma-separated 12 ints, e.g. \"0,0,0,0,0,0,0,0,0,1,1,1\""
    echo "  RATIO         : 0.2 or 0.3"
    exit 1
fi

BEST_SCHEDULE="$1"
RATIO="$2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 환경변수로 덮어쓰기 가능
PYTHON=${PYTHON:-/home/heat/miniconda3/envs/cbramod_paper/bin/python}
CUDA=${CUDA:-0}
LOG_DIR=${LOG_DIR:-./logs}
CKPT_DIR=${CKPT_DIR:-./checkpoints}
EXP_PREFIX=${EXP_PREFIX:-}   # 실험명 prefix (환경별로 분리할 때 사용)

SCRIPT=./cbramod5_spatial_prune.py
WEIGHTS=/home/heat/CBraMod2/pretrained_weights/pretrained_weights.pth
SPATIAL_CFG=./configs/tcp_spatial_prior.json

TUEV_DATA=/home/heat/CBraMod2/processed/tuev_cbramod/processed
TUAB_DATA=/home/heat/CBraMod2/processed/tuab

SEED=3407
EPOCHS=50
BS=64

mkdir -p "$LOG_DIR" "$CKPT_DIR"

echo ""
echo "=================================================="
echo " CBraMod5 START: $(date)"
echo " BEST_SCHEDULE : ${BEST_SCHEDULE}"
echo " RATIO         : ${RATIO}"
echo " EXP_PREFIX    : '${EXP_PREFIX}'"
echo " LOG_DIR       : ${LOG_DIR}"
echo "=================================================="

# ── 단일 실험 실행 ────────────────────────────────────────────────────────────
# 오류 발생 시: SKIP + ERRORS.log 기록 + return 0 (다음 실험 진행)
run_exp() {
    local NAME=$1
    local DS=$2
    local NCLASS=$3
    shift 3
    local EXTRA_ARGS=("$@")

    local CKPT="$CKPT_DIR/${NAME}"
    local LOG="$LOG_DIR/${NAME}.log"
    mkdir -p "$CKPT"

    if [ -f "$LOG" ] && grep -q "Done!!!!!" "$LOG" 2>/dev/null; then
        echo "[SKIP] ${NAME}"
        return 0
    fi

    echo ""
    echo "══════════════════════════════════════════════════════"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: ${NAME}"
    echo "  dataset=${DS}  ${EXTRA_ARGS[*]}"
    echo "══════════════════════════════════════════════════════"

    if [ "$DS" = "TUEV" ]; then
        DATA_DIR="$TUEV_DATA"
    else
        DATA_DIR="$TUAB_DATA"
    fi

    CUDA_VISIBLE_DEVICES=$CUDA $PYTHON "$SCRIPT" \
        --downstream_dataset "$DS" \
        --datasets_dir "$DATA_DIR" \
        --num_of_classes "$NCLASS" \
        --foundation_dir "$WEIGHTS" \
        --model_dir "$CKPT" \
        --seed $SEED \
        --cuda $CUDA \
        --epochs $EPOCHS \
        --batch_size $BS \
        --lr 1e-4 \
        --weight_decay 5e-2 \
        --clip_value 1.0 \
        --label_smoothing 0.1 \
        --multi_lr True \
        --frozen False \
        --use_pretrained_weights True \
        --spatial_prior_config "$SPATIAL_CFG" \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee "$LOG"
    local _exit_code=${PIPESTATUS[0]}

    if [ "$_exit_code" -ne 0 ]; then
        echo ""
        echo "[ERROR] ${NAME} FAILED (exit=${_exit_code})"
        echo "  -> 다음 실험으로 넘어갑니다. 로그: ${LOG}"
        printf '%s\tFAILED\t%s\t(exit=%d)\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "${NAME}" "${_exit_code}" \
            >> "${LOG_DIR}/ERRORS.log"
        return 0
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE: ${NAME}"
}


# ══════════════════════════════════════════════════════════════════════════════
#  TUEV 4-way comparison
# ══════════════════════════════════════════════════════════════════════════════
echo ""; echo "========  CBraMod5: TUEV 4-way comparison  ========"

run_exp "${EXP_PREFIX}c5_tuev_baseline" TUEV 6 \
    --reduction_method none

run_exp "${EXP_PREFIX}c5_tuev_bipartite" TUEV 6 \
    --reduction_method bipartite_merge \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO"

run_exp "${EXP_PREFIX}c5_tuev_importance_prune" TUEV 6 \
    --reduction_method importance_prune \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO"

run_exp "${EXP_PREFIX}c5_tuev_spatial_prune" TUEV 6 \
    --reduction_method spatial_prune \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO" \
    --spatial_alpha 0.3


# ══════════════════════════════════════════════════════════════════════════════
#  TUAB 4-way comparison
# ══════════════════════════════════════════════════════════════════════════════
echo ""; echo "========  CBraMod5: TUAB 4-way comparison  ========"

run_exp "${EXP_PREFIX}c5_tuab_baseline" TUAB 1 \
    --reduction_method none

run_exp "${EXP_PREFIX}c5_tuab_bipartite" TUAB 1 \
    --reduction_method bipartite_merge \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO"

run_exp "${EXP_PREFIX}c5_tuab_importance_prune" TUAB 1 \
    --reduction_method importance_prune \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO"

run_exp "${EXP_PREFIX}c5_tuab_spatial_prune" TUAB 1 \
    --reduction_method spatial_prune \
    --reduction_schedule "$BEST_SCHEDULE" \
    --final_channel_reduction_ratio "$RATIO" \
    --spatial_alpha 0.3


# ── 실패 실험 요약 ─────────────────────────────────────────────────────────────
if [ -f "${LOG_DIR}/ERRORS.log" ]; then
    echo ""
    echo "=================================================="
    echo "[!] 오류로 인해 스킵된 실험:"
    cat "${LOG_DIR}/ERRORS.log"
    echo "=================================================="
fi


# ══════════════════════════════════════════════════════════════════════════════
#  결과 요약
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "=================================================="
echo " CBraMod5 결과 요약: $(date)"
echo "=================================================="

LOG_DIR_PY="$LOG_DIR" EXP_PREFIX_PY="$EXP_PREFIX" $PYTHON - <<'PYEOF'
import os

LOG_DIR = os.environ.get('LOG_DIR_PY', 'logs')
prefix  = os.environ.get('EXP_PREFIX_PY', '')

def extract_test_metrics(log_path, keys):
    if not os.path.exists(log_path):
        return None
    for line in reversed(open(log_path).readlines()):
        if 'Test Evaluation:' in line:
            vals = {}
            for k in keys:
                try:
                    vals[k] = float(line.split(k+':')[1].split(',')[0].split()[0])
                except Exception:
                    pass
            return vals if vals else None
    return None

print(f'\n[TUEV]  BalAcc / kappa / f1  (prefix="{prefix}")')
for name in [prefix+'c5_tuev_baseline', prefix+'c5_tuev_bipartite',
             prefix+'c5_tuev_importance_prune', prefix+'c5_tuev_spatial_prune']:
    m = extract_test_metrics(os.path.join(LOG_DIR, f'{name}.log'), ['acc', 'kappa', 'f1'])
    if m:
        print(f"  {name:<48s}: BalAcc={m.get('acc','?'):.4f}  kappa={m.get('kappa','?'):.4f}  f1={m.get('f1','?'):.4f}")
    else:
        print(f"  {name:<48s}: (not done or failed)")

print(f'\n[TUAB]  BalAcc / pr_auc / roc_auc  (prefix="{prefix}")')
for name in [prefix+'c5_tuab_baseline', prefix+'c5_tuab_bipartite',
             prefix+'c5_tuab_importance_prune', prefix+'c5_tuab_spatial_prune']:
    m = extract_test_metrics(os.path.join(LOG_DIR, f'{name}.log'), ['acc', 'pr_auc', 'roc_auc'])
    if m:
        print(f"  {name:<48s}: BalAcc={m.get('acc','?'):.4f}  pr_auc={m.get('pr_auc','?'):.4f}  roc_auc={m.get('roc_auc','?'):.4f}")
    else:
        print(f"  {name:<48s}: (not done or failed)")
print()
PYEOF

echo "=================================================="
echo "CBraMod5 완료: $(date)"
echo "=================================================="
