#!/usr/bin/env bash
# CBraMod4 — Spatial Token Merging  Phase 1: Standard ToMe Pilot (TUEV)
#
# Phase 1: bipartite로 schedule 유형별 파일럿 (4개)
#   target 20% (R=3): all_12 / last_6
#   target 30% (R=5): all_12 / last_6
#
# Phase 2 (4-way 비교)는 별도 스크립트: run_experiments_phase2.sh
#   Phase 1 결과 확인 후 BEST_SCHEDULE 결정해서 실행
#
# 실험 중 오류 발생 시: 해당 실험 SKIP + ERRORS.log 기록 후 다음 실험 진행
#
# 공통 조건: C_initial=16, seed=3407, BS=64, epochs=50
# GPU: cuda:0 (RTX A6000)
#
# 실행:
#   cd /home/heat/CBraMod4
#   nohup bash run_experiments.sh > logs/run_phase1.log 2>&1 &
#   echo $!

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 환경변수로 덮어쓰기 가능 (master script에서 주입)
PYTHON=${PYTHON:-/home/heat/miniconda3/envs/cbramod_paper/bin/python}
CUDA=${CUDA:-0}
LOG_DIR=${LOG_DIR:-./logs}
CKPT_DIR=${CKPT_DIR:-./checkpoints}
EXP_PREFIX=${EXP_PREFIX:-}   # 실험명 prefix (환경별로 분리할 때 사용)

SCRIPT=./cbramod4_spatial_tome.py
WEIGHTS=/home/heat/CBraMod2/pretrained_weights/pretrained_weights.pth
SPATIAL_CFG=./configs/tcp_spatial_prior.json

TUEV_DATA=/home/heat/CBraMod2/processed/tuev_cbramod/processed
TUAB_DATA=/home/heat/CBraMod2/processed/tuab

SEED=3407
EPOCHS=50
BS=64

mkdir -p "$LOG_DIR" "$CKPT_DIR"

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

    # 이미 완료된 실험 SKIP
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
#  Phase 1: Standard ToMe pilot (TUEV)
#
#  C_initial=16, 두 target 압축률 x 두 schedule 유형 = 4개 실험
#
#  20% target (R=3, C_final=13):
#    all_12 : layers 3,7,11    -> [0,0,0,1,0,0,0,1,0,0,0,1]  (균등 분산)
#    last_6 : layers 9,10,11   -> [0,0,0,0,0,0,0,0,0,1,1,1]  (후반 집중)
#
#  30% target (R=5, C_final=11):
#    all_12 : layers 1,3,5,7,9 -> [0,1,0,1,0,1,0,1,0,1,0,0]  (짝수 레이어)
#    last_6 : layers 7~11      -> [0,0,0,0,0,0,0,1,1,1,1,1]  (후반 집중)
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "========  Phase 1: Bipartite pilot (TUEV)  ========"
echo "  EXP_PREFIX='${EXP_PREFIX}'  LOG_DIR=${LOG_DIR}"

run_exp "${EXP_PREFIX}p1_tuev_bipartite_r3_all12" TUEV 6 \
    --merge_method bipartite \
    --merge_schedule "0,0,0,1,0,0,0,1,0,0,0,1" \
    --final_channel_reduction_ratio 0.2

run_exp "${EXP_PREFIX}p1_tuev_bipartite_r3_last6" TUEV 6 \
    --merge_method bipartite \
    --merge_schedule "0,0,0,0,0,0,0,0,0,1,1,1" \
    --final_channel_reduction_ratio 0.2

run_exp "${EXP_PREFIX}p1_tuev_bipartite_r5_all12" TUEV 6 \
    --merge_method bipartite \
    --merge_schedule "0,1,0,1,0,1,0,1,0,1,0,0" \
    --final_channel_reduction_ratio 0.3

run_exp "${EXP_PREFIX}p1_tuev_bipartite_r5_last6" TUEV 6 \
    --merge_method bipartite \
    --merge_schedule "0,0,0,0,0,0,0,1,1,1,1,1" \
    --final_channel_reduction_ratio 0.3


# ── 실패 실험 요약 ─────────────────────────────────────────────────────────────
if [ -f "${LOG_DIR}/ERRORS.log" ]; then
    echo ""
    echo "=================================================="
    echo "[!] 오류로 인해 스킵된 실험:"
    cat "${LOG_DIR}/ERRORS.log"
    echo "=================================================="
fi


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 1 완료 — Phase 2는 run_experiments_phase2.sh 에서 실행
#
#  schedule 선택 기준: 아래 요약표의 Val kappa (Best Val 기준)
#  테스트셋은 Phase 2에서만 확인 (selection bias 방지)
#
#  최적 schedule 선정 후:
#    bash run_experiments_phase2.sh "0,0,0,0,0,0,0,0,0,1,1,1" 0.2   # 예시
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "=================================================="
echo " Phase 1 완료: $(date)"
echo "=================================================="

LOG_DIR_PY="$LOG_DIR" EXP_PREFIX_PY="$EXP_PREFIX" $PYTHON - <<'PYEOF'
import os

LOG_DIR = os.environ.get('LOG_DIR_PY', 'logs')
prefix  = os.environ.get('EXP_PREFIX_PY', '')

def extract_val_metrics(log_path, keys):
    """
    Phase 1 schedule 선택 기준: best VALIDATION metrics.
    trainer.py는 kappa 개선 시 'Val Evaluation:' 라인 출력.
    마지막 'Val Evaluation:' 라인 = 훈련 중 달성한 최고 validation 성능.
    (테스트셋은 Phase 2까지 블라인드)
    """
    if not os.path.exists(log_path):
        return None
    best = None
    for line in open(log_path).readlines():
        if 'Val Evaluation:' in line:
            vals = {}
            for k in keys:
                try:
                    vals[k] = float(line.split(k+':')[1].split(',')[0].split()[0])
                except Exception:
                    pass
            if vals:
                best = vals
    return best

print(f'\n[Phase 1] TUEV Best Validation --- BalAcc / kappa / f1  (prefix="{prefix}")')
print('  (schedule 선택 기준: Val kappa. 테스트셋은 Phase 2 완료 후 확인)')
names = [prefix+'p1_tuev_bipartite_r3_all12', prefix+'p1_tuev_bipartite_r3_last6',
         prefix+'p1_tuev_bipartite_r5_all12', prefix+'p1_tuev_bipartite_r5_last6']
results = []
for name in names:
    m = extract_val_metrics(os.path.join(LOG_DIR, f'{name}.log'), ['acc', 'kappa', 'f1'])
    results.append((name, m))
    if m:
        print(f"  {name:<44s}: BalAcc={m.get('acc','?'):.4f}  kappa={m.get('kappa','?'):.4f}  f1={m.get('f1','?'):.4f}")
    else:
        print(f"  {name:<44s}: (not done or failed)")

done = [(n, m) for n, m in results if m and 'kappa' in m]
if done:
    best_name, best_m = max(done, key=lambda x: x[1]['kappa'])
    print(f"\n  ** Best Val kappa: {best_name}  (kappa={best_m['kappa']:.4f})")
print()
PYEOF

echo "=================================================="
echo "Phase 1 결과 확인 후 Phase 2 실행:"
echo "  bash run_experiments_phase2.sh <BEST_SCHEDULE> <RATIO>"
echo "=================================================="
