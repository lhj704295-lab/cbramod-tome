"""
TUEV / TUAB 테스트셋에서 ToMe(Token Merging) 적용 여부에 따른
LaBraM 분류 성능 및 추론 속도를 종합 분석하는 스크립트.

Usage:
    # 기본 실행 (TUEV + TUAB, r = 0·2·4·6·8, batch_size = 64)
    python test_tome_performance.py

    # 특정 데이터셋만
    python test_tome_performance.py --datasets TUEV
    python test_tome_performance.py --datasets TUAB

    # r 값 직접 지정
    python test_tome_performance.py --tome_r 0 4 8 16

    # 배치 크기 변경
    python test_tome_performance.py --batch_size 128

    # 결과를 JSON 파일로 저장
    python test_tome_performance.py --output_path ./results/tome_analysis.json

    # Training-aware 체크포인트 평가 (prop_attn 비활성)
    python test_tome_performance.py --datasets TUEV --no_prop_attn \\
        --checkpoints TUEV=./checkpoints/finetune_tuev_tome_r4/checkpoint-best.pth
"""

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from einops import rearrange
from timm.models import create_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils
import modeling_finetune  # noqa: F401 — timm 모델 등록

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ToMe'))
from tome.patch.labram import apply_patch as apply_tome_patch


# ── 공통 상수 (test_tuev_inference.py와 동일) ────────────────────────────────
CH_NAMES_RAW = [
    'EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF',  'EEG F4-REF',
    'EEG C3-REF',  'EEG C4-REF',  'EEG P3-REF',  'EEG P4-REF',
    'EEG O1-REF',  'EEG O2-REF',  'EEG F7-REF',  'EEG F8-REF',
    'EEG T3-REF',  'EEG T4-REF',  'EEG T5-REF',  'EEG T6-REF',
    'EEG A1-REF',  'EEG A2-REF',  'EEG FZ-REF',  'EEG CZ-REF',
    'EEG PZ-REF',  'EEG T1-REF',  'EEG T2-REF',
]
CH_NAMES = [n.split(' ')[-1].split('-')[0] for n in CH_NAMES_RAW]

N_BLOCKS = 12  # labram_base 레이어 수

DATASET_CFG = {
    'TUEV': {
        'nb_classes':   6,
        'is_binary':    False,
        'metrics':      ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted'],
        'default_ckpt': './checkpoints/finetune_tuev_base/checkpoint-best.pth',
        'default_data': '/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        'prepare_fn':   'prepare_TUEV_dataset',
        'label':        'TUEV 이벤트 분류 (6-class)',
        'n_tokens':     1 + 23 * 5,   # cls + 채널(23) × 시간윈도우(5)
    },
    'TUAB': {
        'nb_classes':   1,
        'is_binary':    True,
        'metrics':      ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy'],
        'default_ckpt': './checkpoints/finetune_tuab_base/checkpoint-best.pth',
        'default_data': '/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        'prepare_fn':   'prepare_TUAB_dataset',
        'label':        'TUAB 이상 감지 (binary)',
        'n_tokens':     1 + 23 * 10,  # cls + 채널(23) × 시간윈도우(10)
    },
}


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def compute_tokens_remaining(n_initial: int, r: int, n_blocks: int = N_BLOCKS) -> int:
    """균등 r일 때 최종 잔여 토큰 수를 정확히 계산."""
    n = n_initial
    for _ in range(n_blocks):
        n -= min(r, (n - 1) // 2)
    return n


def compute_tokens_from_schedule(n_initial: int, schedule: list) -> int:
    """레이어별 r 리스트로 최종 잔여 토큰 수를 계산."""
    n = n_initial
    for r_i in schedule:
        n -= min(r_i, (n - 1) // 2)
    return n


def _compact_schedule(schedule: list) -> str:
    """연속된 같은 값을 '값×개수' 형태로 압축 표현. 예: [0,0,0,0,4,4,4,4,6,6,6,6] → '0×4→4×4→6×4'"""
    if not schedule:
        return '[]'
    groups, cur_val, cur_cnt = [], schedule[0], 1
    for v in schedule[1:]:
        if v == cur_val:
            cur_cnt += 1
        else:
            groups.append(f"{cur_val}×{cur_cnt}")
            cur_val, cur_cnt = v, 1
    groups.append(f"{cur_val}×{cur_cnt}")
    return '→'.join(groups)


def build_model(
    checkpoint: str,
    nb_classes: int,
    device: torch.device,
    model_name: str = 'labram_base_patch200_200',
) -> torch.nn.Module:
    """체크포인트를 로드하여 모델을 반환. (test_tuev_inference.py와 동일 설정)"""
    model = create_model(
        model_name,
        pretrained=False,
        num_classes=nb_classes,
        drop_rate=0.0,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        drop_block_rate=None,
        use_mean_pooling=True,
        init_scale=0.001,
        use_rel_pos_bias=False,
        use_abs_pos_emb=True,
        init_values=0.1,
        qkv_bias=False,
    )
    ckpt  = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    if any(k.startswith('student.') for k in state):
        state = OrderedDict(
            (k[8:], v) for k, v in state.items() if k.startswith('student.')
        )
    for k in list(state.keys()):
        if 'relative_position_index' in k:
            state.pop(k)
    utils.load_state_dict(model, state, prefix='')
    model.to(device)
    model.eval()
    return model


# ── 핵심 추론 함수 ─────────────────────────────────────────────────────────────

@torch.no_grad()
def run_one_config(
    dataset: str,
    r: int,
    test_loader: torch.utils.data.DataLoader,
    n_samples: int,
    checkpoint: str,
    prop_attn: bool,
    warmup_batches: int,
    device: torch.device,
    input_chans: list,
    inflection: float = 0.0,
    r_schedule_override: list = None,   # 직접 지정 스케줄 (list of int, 길이 = N_BLOCKS)
    label: str = None,                  # 테이블 표시용 레이블 (None이면 자동 생성)
    model_name: str = 'labram_base_patch200_200',
) -> dict:
    """
    (dataset, r) 또는 커스텀 스케줄 하나에 대해 추론을 수행하고
    분류 지표 + 속도 지표를 담은 dict를 반환.
    """
    from tome.utils import parse_r
    cfg       = DATASET_CFG[dataset]
    is_binary = cfg['is_binary']
    use_cuda  = device.type == 'cuda'

    # ── r 스케줄 결정 ─────────────────────────────────────────────────────────
    if r_schedule_override is not None:
        # 커스텀 리스트: parse_r에 list를 넘기면 그대로 반환됨
        r_schedule = r_schedule_override
        r_param    = r_schedule_override
        auto_label = f"커스텀 [{_compact_schedule(r_schedule)}]"
    elif r > 0:
        r_param    = (r, inflection) if inflection != 0.0 else r
        r_schedule = parse_r(N_BLOCKS, r_param)
        if inflection == 0.0:
            auto_label = f"r={r} [균등]"
        elif inflection > 0:
            auto_label = f"r={r} [증가형+{inflection}]"
        else:
            auto_label = f"r={r} [감소형{inflection}]"
    else:
        r_param    = 0
        r_schedule = [0] * N_BLOCKS
        auto_label = "기준 (r=0)"

    rec_label = label if label is not None else auto_label

    # ── 모델 빌드 및 ToMe 적용 ────────────────────────────────────────────────
    model = build_model(checkpoint, cfg['nb_classes'], device, model_name)
    if r_param != 0:
        apply_tome_patch(model, prop_attn=prop_attn)
        model.r = r_param

    # ── GPU 상태 초기화 ───────────────────────────────────────────────────────
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # ── 워밍업 ───────────────────────────────────────────────────────────────
    if use_cuda and warmup_batches > 0:
        for i, (eeg, _) in enumerate(test_loader):
            if i >= warmup_batches:
                break
            eeg = eeg.float().to(device, non_blocking=True) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            with torch.amp.autocast('cuda'):
                model(eeg, input_chans=input_chans)
        torch.cuda.synchronize(device)

    # ── 추론 루프 ─────────────────────────────────────────────────────────────
    all_outputs:    list = []
    all_targets:    list = []
    batch_times_ms: list = []

    for eeg, target in test_loader:
        if use_cuda:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
        else:
            t0 = time.perf_counter()

        eeg = eeg.float().to(device, non_blocking=True) / 100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)

        if use_cuda:
            with torch.amp.autocast('cuda'):
                output = model(eeg, input_chans=input_chans)
            ev_e.record()
            torch.cuda.synchronize(device)
            batch_times_ms.append(ev_s.elapsed_time(ev_e))
        else:
            output = model(eeg, input_chans=input_chans)
            batch_times_ms.append((time.perf_counter() - t0) * 1000)

        if is_binary:
            output = torch.sigmoid(output).cpu()
            target = target.float().unsqueeze(-1)
        else:
            output = output.cpu()

        all_outputs.append(output)
        all_targets.append(target)

    # ── 지표 계산 ─────────────────────────────────────────────────────────────
    outputs_np = torch.cat(all_outputs, dim=0).numpy()
    targets_np = torch.cat(all_targets, dim=0).numpy()
    metrics = utils.get_metrics(
        outputs_np, targets_np, cfg['metrics'], is_binary, threshold=0.5
    )

    # ── 속도 통계 ─────────────────────────────────────────────────────────────
    bt        = np.array(batch_times_ms)
    total_ms  = bt.sum()
    ms_per_s  = total_ms / n_samples

    peak_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2
        if use_cuda else float('nan')
    )

    n_tok_final = compute_tokens_from_schedule(cfg['n_tokens'], r_schedule)
    tok_reduced = cfg['n_tokens'] - n_tok_final
    tok_ratio   = tok_reduced / (cfg['n_tokens'] - 1) * 100  # cls 제외

    return {
        'dataset':        dataset,
        'label':          rec_label,
        'r':              r,
        'inflection':     inflection,
        'r_schedule':     r_schedule,
        'prop_attn':      prop_attn,
        'n_samples':      n_samples,
        'n_tokens_init':  cfg['n_tokens'],
        'n_tokens_final': n_tok_final,
        'token_reduction_pct': round(tok_ratio, 1),
        'metrics':        {k: round(float(v), 6) for k, v in metrics.items()},
        'speed': {
            'total_gpu_ms':   round(total_ms, 2),
            'ms_per_sample':  round(ms_per_s, 4),
            'throughput':     round(1000.0 / ms_per_s, 1),
            'batch_ms_mean':  round(float(bt.mean()), 2),
            'batch_ms_std':   round(float(bt.std()),  2),
            'batch_ms_min':   round(float(bt.min()),  2),
            'batch_ms_max':   round(float(bt.max()),  2),
            'peak_gpu_mb':    round(peak_mb, 1),
        },
    }


# ── 출력 헬퍼 ─────────────────────────────────────────────────────────────────

def _delta(val: float, base: float, higher_is_better: bool = True) -> str:
    """기준값 대비 변화량을 ±x.xxxx 형식으로 반환."""
    d = val - base
    if abs(d) < 5e-5:
        return '      '
    sign  = '+' if d > 0 else '-'
    color = '' if (d > 0) == higher_is_better else ''
    return f"({sign}{abs(d):.4f})"


def _speedup(throughput: float, base_throughput: float) -> str:
    if base_throughput <= 0:
        return '   —   '
    ratio = throughput / base_throughput
    return f"×{ratio:.2f}   "


def print_dataset_table(dataset: str, records: list, batch_size: int) -> None:
    """단일 데이터셋에 대한 분류 성능 + 속도 비교 테이블 출력."""
    cfg     = DATASET_CFG[dataset]
    metrics = cfg['metrics']
    n_samp  = records[0]['n_samples']
    base    = records[0]  # r=0 이 첫 번째라고 가정

    W = 120
    sep  = '=' * W
    sep2 = '-' * W

    print(f"\n{sep}")
    print(f"  {cfg['label']}  |  batch_size={batch_size}  |  {n_samp:,} samples")
    print(sep)

    # ── 분류 성능 ────────────────────────────────────────────────────────────
    print(f"  {'[ 분류 성능 ]'}")
    print(sep2)

    # 헤더
    metric_labels = {
        'accuracy':          'Accuracy      ',
        'balanced_accuracy': 'Balanced Acc  ',
        'cohen_kappa':       'Cohen κ       ',
        'f1_weighted':       'F1 (weighted) ',
        'pr_auc':            'PR-AUC        ',
        'roc_auc':           'ROC-AUC       ',
    }
    col_w = 22
    header_metrics = ''.join(f"  {metric_labels.get(m, m):<{col_w}}" for m in metrics)
    print(f"  {'r':>3}  {'잔여 토큰':>10}  {header_metrics}")
    print(sep2)

    LW = 26  # label column width
    for rec in records:
        lbl      = rec['label']
        n_tok    = rec['n_tokens_final']
        is_base  = rec['r'] == 0 and rec.get('r_schedule_override') is None and sum(rec['r_schedule']) == 0
        tok_str  = f"{n_tok} ({rec['token_reduction_pct']:4.1f}%↓)" if not is_base else f"{n_tok} (기준)"

        metric_cols = ''
        for m in metrics:
            val      = rec['metrics'][m]
            base_val = base['metrics'][m]
            delta    = _delta(val, base_val, higher_is_better=True)
            metric_cols += f"  {val:.4f} {delta:<12}"

        print(f"  {lbl:<{LW}}  {tok_str:>12}  {metric_cols}")

    print(sep2)

    # ── 속도 ─────────────────────────────────────────────────────────────────
    print(f"  {'[ 추론 속도 ]'}")
    print(sep2)
    print(
        f"  {'레이블':<{LW}}  {'잔여 토큰':>10}  "
        f"  {'ms/sample':<16}  {'samples/sec':<14}  {'속도 향상':>10}  "
        f"  {'GPU 메모리':>12}  {'배치 평균(ms)':>14}  {'배치 std(ms)':>12}"
    )
    print(sep2)

    base_tp = base['speed']['throughput']
    for rec in records:
        lbl     = rec['label']
        sp      = rec['speed']
        n_tok   = rec['n_tokens_final']
        is_base = sum(rec['r_schedule']) == 0
        tok_str = f"{n_tok} ({rec['token_reduction_pct']:4.1f}%↓)" if not is_base else f"{n_tok} (기준)"
        speedup = '    —     ' if is_base else _speedup(sp['throughput'], base_tp)
        mem_str = f"{sp['peak_gpu_mb']:.1f} MB" if not np.isnan(sp['peak_gpu_mb']) else "  —   "
        print(
            f"  {lbl:<{LW}}  {tok_str:>12}  "
            f"  {sp['ms_per_sample']:>8.4f} ms     "
            f"  {sp['throughput']:>10,.1f}    "
            f"  {speedup:>12}  "
            f"  {mem_str:>10}    "
            f"  {sp['batch_ms_mean']:>8.2f} ms     "
            f"  {sp['batch_ms_std']:>8.2f} ms"
        )

    print(sep)


def print_summary_table(all_records: dict, batch_size: int) -> None:
    """전체 데이터셋 × r 값 요약 테이블 출력."""
    W   = 120
    sep = '=' * W

    print(f"\n{sep}")
    print(f"  [ 종합 요약 ]  batch_size={batch_size}")
    print(sep)

    datasets = list(all_records.keys())
    for ds in datasets:
        records  = all_records[ds]
        cfg      = DATASET_CFG[ds]
        base_rec = records[0]
        base_tp  = base_rec['speed']['throughput']

        LW = 28
        print(f"\n  ▶ {cfg['label']}")
        print(f"  {'레이블':<{LW}}  {'잔여토큰':>8}  {'감소율':>7}  {'처리량(s/s)':>12}  {'속도향상':>9}  ", end='')
        print('  '.join(f"{m:<14}" for m in cfg['metrics']))
        print('  ' + '-' * (W - 4))

        for rec in records:
            lbl     = rec['label']
            is_base = sum(rec['r_schedule']) == 0
            tok_red = f"{rec['token_reduction_pct']:.1f}%" if not is_base else "  —  "
            speedup = '   —    ' if is_base else f"×{rec['speed']['throughput']/base_tp:.2f}"
            metric_s = '  '.join(f"{rec['metrics'][m]:.4f}        " for m in cfg['metrics'])
            print(
                f"  {lbl:<{LW}}  {rec['n_tokens_final']:>8}  {tok_red:>7}  "
                f"{rec['speed']['throughput']:>12,.1f}  {speedup:>9}  {metric_s}"
            )

    print(f"\n{sep}\n")


# ── argparse ──────────────────────────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser('LaBraM × ToMe 성능 분석')
    p.add_argument('--datasets',       nargs='+', default=['TUEV', 'TUAB'],
                   choices=['TUEV', 'TUAB'],
                   help='분석할 데이터셋 목록 (default: TUEV TUAB)')
    p.add_argument('--tome_r',         nargs='+', type=int, default=[0, 2, 4, 6, 8],
                   help='테스트할 r 값 목록 (default: 0 2 4 6 8). 0=ToMe 비활성')
    p.add_argument('--tome_inflection', default=0.0, type=float,
                   help='r 스케줄 기울기. 0.0=균등, +1.0=증가형(초반 0→후반 최대), '
                        '-1.0=감소형(초반 최대→후반 0)')
    p.add_argument('--checkpoints',    nargs='*', default=[],
                   metavar='DS=PATH',
                   help='데이터셋별 체크포인트 override. 예: TUEV=./ckpt/best.pth')
    p.add_argument('--data_paths',     nargs='*', default=[],
                   metavar='DS=PATH',
                   help='데이터셋별 데이터 경로 override. 예: TUEV=/data/tuev')
    p.add_argument('--model',          default='labram_base_patch200_200', type=str)
    p.add_argument('--batch_size',     default=64,  type=int)
    p.add_argument('--num_workers',    default=4,   type=int)
    p.add_argument('--device',         default='cuda', type=str)
    p.add_argument('--warmup_batches', default=10,  type=int)
    p.add_argument('--seed',           default=0,   type=int)
    p.add_argument('--no_prop_attn',   action='store_true',
                   help='ToMe proportional attention 비활성 (training-aware 체크포인트용)')
    p.add_argument('--custom_schedules', nargs='*', default=[], metavar='SCHEDULE',
                   help='레이어별 r을 직접 지정 (12개 정수, 쉼표 구분). '
                        '예: --custom_schedules 0,0,0,0,4,4,4,4,6,6,6,6  0,0,0,0,4,4,4,4,8,8,8,8')
    p.add_argument('--output_path',    default=None, type=str,
                   help='결과 JSON 저장 경로 (미지정 시 저장 안 함)')
    return p.parse_args()


def _parse_kv_list(kv_list: list) -> dict:
    """'KEY=VALUE' 형태의 리스트를 dict로 변환."""
    result = {}
    for item in kv_list:
        if '=' not in item:
            raise ValueError(f"'KEY=VALUE' 형식이 아닙니다: {item!r}")
        k, v = item.split('=', 1)
        result[k.strip()] = v.strip()
    return result


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = get_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    device      = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    input_chans = utils.get_input_chans(CH_NAMES)
    prop_attn  = not args.no_prop_attn
    inflection = args.tome_inflection

    ckpt_overrides = _parse_kv_list(args.checkpoints)
    data_overrides = _parse_kv_list(args.data_paths)

    # r=0 이 반드시 포함되도록 (기준값)
    tome_r_list = sorted(set([0] + args.tome_r))

    # 커스텀 스케줄 파싱
    custom_schedules = []
    for s in args.custom_schedules:
        vals = [int(x) for x in s.split(',')]
        if len(vals) != N_BLOCKS:
            raise ValueError(
                f"커스텀 스케줄은 정확히 {N_BLOCKS}개 값이 필요합니다. "
                f"'{s}' → {len(vals)}개"
            )
        custom_schedules.append(vals)

    schedule_tag = (
        "균등" if inflection == 0.0 else
        f"증가형(inflection=+{inflection})" if inflection > 0 else
        f"감소형(inflection={inflection})"
    )

    print(f"\n{'='*60}")
    print(f"  LaBraM × ToMe 성능 분석")
    print(f"  datasets     : {args.datasets}")
    print(f"  tome_r 목록  : {tome_r_list}")
    print(f"  r 스케줄     : {schedule_tag}")
    print(f"  batch_size   : {args.batch_size}")
    print(f"  prop_attn    : {prop_attn}")
    print(f"  device       : {device}")
    print(f"{'='*60}\n")

    all_records: dict = {}

    for dataset in args.datasets:
        cfg      = DATASET_CFG[dataset]
        ckpt     = ckpt_overrides.get(dataset, cfg['default_ckpt'])
        data_dir = data_overrides.get(dataset, cfg['default_data'])

        print(f"\n{'─'*60}")
        print(f"  데이터셋: {cfg['label']}")
        print(f"  체크포인트: {ckpt}")
        print(f"  데이터 경로: {data_dir}")
        print(f"{'─'*60}")

        # 데이터로더는 모든 r 값에 걸쳐 한 번만 생성
        prepare_fn  = getattr(utils, cfg['prepare_fn'])
        _, test_ds, _ = prepare_fn(data_dir)
        test_loader = torch.utils.data.DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == 'cuda'),
            drop_last=False,
        )
        n_samples = len(test_ds)

        records: list = []

        from tome.utils import parse_r as _parse_r
        for r in tome_r_list:
            if r > 0:
                r_param    = (r, inflection) if inflection != 0.0 else r
                r_schedule = _parse_r(N_BLOCKS, r_param)
                n_tok_final = max(cfg['n_tokens'] - sum(r_schedule), 1)
            else:
                r_schedule  = [0] * N_BLOCKS
                n_tok_final = cfg['n_tokens']
            tok_red  = cfg['n_tokens'] - n_tok_final
            tok_pct  = tok_red / (cfg['n_tokens'] - 1) * 100

            tag = f"r={r}({schedule_tag})" if r > 0 else "r=0 (기준)"
            if r > 0:
                print(f"\n  [{tag}] 스케줄={r_schedule} 합계={sum(r_schedule)}")
                print(f"         토큰: {cfg['n_tokens']} → {n_tok_final} ({tok_pct:.1f}%↓)  ",
                      end='', flush=True)
            else:
                print(f"\n  [{tag}] 토큰: {cfg['n_tokens']}  ", end='', flush=True)

            rec = run_one_config(
                dataset       = dataset,
                r             = r,
                test_loader   = test_loader,
                n_samples     = n_samples,
                checkpoint    = ckpt,
                prop_attn     = prop_attn,
                warmup_batches= args.warmup_batches,
                device        = device,
                input_chans   = input_chans,
                inflection    = inflection,
                model_name    = args.model,
            )
            records.append(rec)

            # 한 줄 요약 출력
            sp = rec['speed']
            m  = rec['metrics']
            first_metric_key = cfg['metrics'][0]
            base_tp = records[0]['speed']['throughput']
            speedup = f"×{sp['throughput']/base_tp:.2f}" if r > 0 else "기준"
            print(
                f"{first_metric_key}={m[first_metric_key]:.4f}  "
                f"throughput={sp['throughput']:.0f} s/s  {speedup}"
            )

        # ── 커스텀 스케줄 실행 ──────────────────────────────────────────────
        base_tp = records[0]['speed']['throughput']
        for sched in custom_schedules:
            n_tok_c   = compute_tokens_from_schedule(cfg['n_tokens'], sched)
            tok_pct_c = (cfg['n_tokens'] - n_tok_c) / (cfg['n_tokens'] - 1) * 100
            compact   = _compact_schedule(sched)
            print(f"\n  [커스텀 {compact}] 스케줄={sched}  합계={sum(sched)}")
            print(f"         토큰: {cfg['n_tokens']} → {n_tok_c} ({tok_pct_c:.1f}%↓)  ",
                  end='', flush=True)
            rec_c = run_one_config(
                dataset             = dataset,
                r                   = max(sched),
                test_loader         = test_loader,
                n_samples           = n_samples,
                checkpoint          = ckpt,
                prop_attn           = prop_attn,
                warmup_batches      = args.warmup_batches,
                device              = device,
                input_chans         = input_chans,
                r_schedule_override = sched,
                model_name          = args.model,
            )
            records.append(rec_c)
            first_key = cfg['metrics'][0]
            print(
                f"{first_key}={rec_c['metrics'][first_key]:.4f}  "
                f"throughput={rec_c['speed']['throughput']:.0f} s/s  "
                f"×{rec_c['speed']['throughput']/base_tp:.2f}"
            )

        all_records[dataset] = records
        print_dataset_table(dataset, records, args.batch_size)

    # 종합 요약
    print_summary_table(all_records, args.batch_size)

    # JSON 저장
    if args.output_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
        output = {
            'config': {
                'datasets':      args.datasets,
                'tome_r_list':   tome_r_list,
                'batch_size':    args.batch_size,
                'warmup_batches':args.warmup_batches,
                'prop_attn':     prop_attn,
                'model':         args.model,
                'device':        str(device),
                'seed':          args.seed,
            },
            'results': {
                ds: [
                    {
                        'label':              rec['label'],
                        'r':                  rec['r'],
                        'r_schedule':         rec['r_schedule'],
                        'n_tokens_initial':   rec['n_tokens_init'],
                        'n_tokens_final':     rec['n_tokens_final'],
                        'token_reduction_pct':rec['token_reduction_pct'],
                        'metrics':            rec['metrics'],
                        'speed':              rec['speed'],
                    }
                    for rec in recs
                ]
                for ds, recs in all_records.items()
            },
        }
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"  결과 저장 완료: {args.output_path}\n")


if __name__ == '__main__':
    main()
