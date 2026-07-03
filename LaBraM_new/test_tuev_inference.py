"""
TUEV / TUAB 테스트 데이터셋 추론 및 속도 측정 스크립트

Usage:
    # TUEV (기본값)
    python test_tuev_inference.py --dataset TUEV
    python test_tuev_inference.py --dataset TUEV --batch_size 128

    # TUAB
    python test_tuev_inference.py --dataset TUAB

    # ToMe 적용 (블록당 r개 토큰 병합)
    python test_tuev_inference.py --dataset TUEV --tome_r 8
    python test_tuev_inference.py --dataset TUAB --tome_r 16
"""

import argparse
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

# ToMe 패치 (ToMe 폴더가 없으면 graceful하게 비활성화)
_TOME_AVAILABLE = False
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ToMe'))
    from tome.patch.labram import apply_patch as apply_tome_patch
    _TOME_AVAILABLE = True
except ImportError:
    pass


# ── 데이터셋별 고정 설정 ────────────────────────────────────────────────────────
CH_NAMES_RAW = [
    'EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF',  'EEG F4-REF',
    'EEG C3-REF',  'EEG C4-REF',  'EEG P3-REF',  'EEG P4-REF',
    'EEG O1-REF',  'EEG O2-REF',  'EEG F7-REF',  'EEG F8-REF',
    'EEG T3-REF',  'EEG T4-REF',  'EEG T5-REF',  'EEG T6-REF',
    'EEG A1-REF',  'EEG A2-REF',  'EEG FZ-REF',  'EEG CZ-REF',
    'EEG PZ-REF',  'EEG T1-REF',  'EEG T2-REF',
]
CH_NAMES = [n.split(' ')[-1].split('-')[0] for n in CH_NAMES_RAW]

DATASET_CFG = {
    'TUEV': {
        'nb_classes':   6,
        'is_binary':    False,
        'metrics':      ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted'],
        'default_ckpt': './checkpoints/finetune_tuev_base/checkpoint-best.pth',
        'default_data': '/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        'prepare_fn':   'prepare_TUEV_dataset',
        'label':        'TUEV 이벤트 분류 (6-class)',
        # 초기 토큰 수: cls(1) + 채널(23) × 시간 윈도우(5)
        'n_tokens':     1 + 23 * 5,
    },
    'TUAB': {
        'nb_classes':   1,
        'is_binary':    True,
        'metrics':      ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy'],
        'default_ckpt': './checkpoints/finetune_tuab_base/checkpoint-best.pth',
        'default_data': '/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        'prepare_fn':   'prepare_TUAB_dataset',
        'label':        'TUAB 이상 감지 (binary)',
        # 초기 토큰 수: cls(1) + 채널(23) × 시간 윈도우(10)
        'n_tokens':     1 + 23 * 10,
    },
}


def get_args():
    p = argparse.ArgumentParser('LaBraM 추론 및 속도 측정')
    p.add_argument('--dataset',        default='TUEV', choices=['TUEV', 'TUAB'],
                   help='평가할 데이터셋 (default: TUEV)')
    p.add_argument('--checkpoint',     default=None, type=str,
                   help='체크포인트 경로 (미지정 시 dataset별 기본값 사용)')
    p.add_argument('--data_path',      default=None, type=str,
                   help='데이터셋 루트 경로 (미지정 시 dataset별 기본값 사용)')
    p.add_argument('--model',          default='labram_base_patch200_200', type=str)
    p.add_argument('--batch_size',     default=64,  type=int)
    p.add_argument('--num_workers',    default=4,   type=int)
    p.add_argument('--device',         default='cuda', type=str)
    p.add_argument('--warmup_batches', default=10,  type=int,
                   help='추론 전 GPU 워밍업 배치 수')
    p.add_argument('--seed',           default=0,   type=int)
    p.add_argument('--tome_r',         default=0,   type=int,
                   help='ToMe: 블록당 병합할 토큰 수 (0=비활성화)')
    p.add_argument('--tome_inflection', default=0.0, type=float,
                   help='ToMe r 스케줄 기울기. '
                        '0.0=균등, +1.0=증가형(초반→후반), -1.0=감소형(초반←후반)')
    p.add_argument('--no_prop_attn',   action='store_true',
                   help='ToMe proportional attention 비활성화')
    args = p.parse_args()

    cfg = DATASET_CFG[args.dataset]
    if args.checkpoint is None:
        args.checkpoint = cfg['default_ckpt']
    if args.data_path is None:
        args.data_path = cfg['default_data']
    return args


def build_model(args, nb_classes: int, device: torch.device) -> torch.nn.Module:
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=nb_classes,
        drop_rate=0.0,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        drop_block_rate=None,
        use_mean_pooling=True,
        init_scale=0.001,
        use_rel_pos_bias=False,  # --disable_rel_pos_bias
        use_abs_pos_emb=True,    # --abs_pos_emb
        init_values=0.1,
        qkv_bias=False,          # --disable_qkv_bias
    )

    ckpt  = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)

    if any(k.startswith('student.') for k in state):
        state = OrderedDict((k[8:], v) for k, v in state.items() if k.startswith('student.'))

    for k in list(state.keys()):
        if 'relative_position_index' in k:
            state.pop(k)

    utils.load_state_dict(model, state, prefix='')
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(args):
    cfg          = DATASET_CFG[args.dataset]
    is_binary    = cfg['is_binary']
    nb_classes   = cfg['nb_classes']
    metrics_list = cfg['metrics']
    n_tokens_init = cfg['n_tokens']
    n_blocks      = 12  # labram_base has 12 transformer blocks

    # ── 초기 설정 ──────────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    device   = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    use_cuda = device.type == 'cuda'

    print(f"데이터셋  : {cfg['label']}")
    print(f"디바이스  : {device}")
    print(f"체크포인트: {args.checkpoint}")

    # ToMe 설정 출력
    tome_r   = args.tome_r
    inflect  = args.tome_inflection
    if tome_r > 0:
        if not _TOME_AVAILABLE:
            raise RuntimeError("ToMe 라이브러리를 찾을 수 없습니다. ToMe 폴더를 확인하세요.")
        prop_attn = not args.no_prop_attn
        # r 스케줄 계산
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ToMe'))
        from tome.utils import parse_r
        r_param   = (tome_r, inflect) if inflect != 0.0 else tome_r
        r_schedule = parse_r(n_blocks, r_param)
        schedule_tag = (
            f"균등" if inflect == 0.0 else
            f"증가형(+{inflect})" if inflect > 0 else
            f"감소형({inflect})"
        )
        print(f"ToMe      : r={tome_r}  inflection={inflect}({schedule_tag})  prop_attn={prop_attn}")
        print(f"r 스케줄  : {r_schedule}  (합계={sum(r_schedule)})")
        print(f"토큰 수   : {n_tokens_init} → 약 {max(n_tokens_init - sum(r_schedule), 1)} (추정)")
    else:
        prop_attn  = not args.no_prop_attn
        r_param    = 0
        r_schedule = [0] * n_blocks
        print("ToMe      : 비활성화")

    input_chans = utils.get_input_chans(CH_NAMES)

    # ── 데이터셋 ───────────────────────────────────────────────────────────────
    prepare_fn = getattr(utils, cfg['prepare_fn'])
    _, test_dataset, _ = prepare_fn(args.data_path)

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=False,
    )
    n_samples = len(test_dataset)
    n_batches = len(test_loader)
    print(f"테스트 샘플: {n_samples:,}  |  배치 수: {n_batches}  |  배치 크기: {args.batch_size}")

    # ── 모델 빌드 + ToMe 적용 ──────────────────────────────────────────────────
    model = build_model(args, nb_classes, device)
    if tome_r > 0:
        apply_tome_patch(model, prop_attn=prop_attn)
        model.r = r_param  # int 또는 (r, inflection) tuple
    n_params = sum(p.numel() for p in model.parameters())
    print(f"파라미터 수: {n_params:,}")

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # ── GPU 워밍업 ─────────────────────────────────────────────────────────────
    if use_cuda and args.warmup_batches > 0:
        print(f"GPU 워밍업 ({args.warmup_batches} 배치)...", flush=True)
        for i, (eeg, _) in enumerate(test_loader):
            if i >= args.warmup_batches:
                break
            eeg = eeg.float().to(device, non_blocking=True) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            with torch.amp.autocast('cuda'):
                model(eeg, input_chans=input_chans)
        torch.cuda.synchronize(device)
        print("워밍업 완료")

    # ── 본 추론 ────────────────────────────────────────────────────────────────
    print("추론 시작...", flush=True)
    all_outputs    = []
    all_targets    = []
    batch_times_ms = []

    wall_start = time.perf_counter()

    for batch_idx, (eeg, target) in enumerate(test_loader):
        if use_cuda:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end   = torch.cuda.Event(enable_timing=True)
            ev_start.record()
        else:
            t0 = time.perf_counter()

        eeg = eeg.float().to(device, non_blocking=True) / 100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)

        if use_cuda:
            with torch.amp.autocast('cuda'):
                output = model(eeg, input_chans=input_chans)
            ev_end.record()
            torch.cuda.synchronize(device)
            elapsed_ms = ev_start.elapsed_time(ev_end)
        else:
            output = model(eeg, input_chans=input_chans)
            elapsed_ms = (time.perf_counter() - t0) * 1000

        batch_times_ms.append(elapsed_ms)

        if is_binary:
            output = torch.sigmoid(output).cpu()
            target = target.float().unsqueeze(-1)
        else:
            output = output.cpu()

        all_outputs.append(output)
        all_targets.append(target)

        if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == n_batches:
            print(f"  [{batch_idx+1:4d}/{n_batches}]  경과: {time.perf_counter()-wall_start:.1f}s",
                  flush=True)

    wall_elapsed = time.perf_counter() - wall_start

    # ── 지표 계산 ──────────────────────────────────────────────────────────────
    all_outputs = torch.cat(all_outputs, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()

    results = utils.get_metrics(all_outputs, all_targets, metrics_list, is_binary, threshold=0.5)

    # ── 속도 통계 ──────────────────────────────────────────────────────────────
    batch_times   = np.array(batch_times_ms)
    total_gpu_ms  = batch_times.sum()
    ms_per_sample = total_gpu_ms / n_samples
    throughput    = 1000.0 / ms_per_sample

    # ── 결과 출력 ──────────────────────────────────────────────────────────────
    sep = '=' * 58
    tome_tag = f" [ToMe r={tome_r}]" if tome_r > 0 else ""
    print(f"\n{sep}")
    print(f"  분류 성능 ({args.dataset} 테스트셋{tome_tag})")
    print(sep)
    for key in metrics_list:
        print(f"  {key:<22}: {results[key]:.4f}")
    print(sep)
    print("  속도 측정 결과")
    print(sep)
    print(f"  총 샘플 수          : {n_samples:,}")
    print(f"  배치 크기           : {args.batch_size}")
    print(f"  총 배치 수          : {n_batches}")
    if tome_r > 0:
        print(f"  ToMe r             : {tome_r}  (블록당 최대 {tome_r}개 병합)")
    print()
    print(f"  GPU 순수 추론 시간  : {total_gpu_ms/1000:.3f} s")
    print(f"  전체 실행 시간      : {wall_elapsed:.3f} s  (데이터 로드 포함)")
    print()
    print(f"  배치당 평균 시간    : {batch_times.mean():.2f} ms")
    print(f"  배치당 표준편차     : {batch_times.std():.2f} ms")
    print(f"  배치당 최솟값       : {batch_times.min():.2f} ms")
    print(f"  배치당 최댓값       : {batch_times.max():.2f} ms")
    print()
    print(f"  샘플당 평균 시간    : {ms_per_sample:.4f} ms")
    print(f"  처리량              : {throughput:.1f} samples/sec")

    if use_cuda:
        peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        print(f"  최대 GPU 메모리     : {peak_mb:.1f} MB")

    print(sep)


if __name__ == '__main__':
    args = get_args()
    run_inference(args)
