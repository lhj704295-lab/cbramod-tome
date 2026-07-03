"""
(1) LaBraM 기준 성능 시험 스크립트 — ToMe 미적용

Usage:
    python test_labram.py
    python test_labram.py --datasets TUEV TUAB --batch_size 128
    python test_labram.py --datasets TUAB --batch_size 256 --num_workers 8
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
import modeling_finetune  # noqa: F401

# ── 공통 상수 ──────────────────────────────────────────────────────────────────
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
        'nb_classes':  6,
        'is_binary':   False,
        'metrics':     ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted'],
        'ckpt':        './checkpoints/finetune_tuev_base/checkpoint-best.pth',
        'data':        '/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        'prepare_fn':  'prepare_TUEV_dataset',
        'label':       'TUEV 이벤트 분류 (6-class)',
    },
    'TUAB': {
        'nb_classes':  1,
        'is_binary':   True,
        'metrics':     ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy'],
        'ckpt':        './checkpoints/finetune_tuab_base/checkpoint-best.pth',
        'data':        '/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        'prepare_fn':  'prepare_TUAB_dataset',
        'label':       'TUAB 이상 감지 (binary)',
    },
}


def get_args():
    p = argparse.ArgumentParser('LaBraM 기준 성능 시험')
    p.add_argument('--datasets',       nargs='+', default=['TUEV', 'TUAB'],
                   choices=['TUEV', 'TUAB'])
    p.add_argument('--batch_size',     default=64,   type=int)
    p.add_argument('--num_workers',    default=4,    type=int)
    p.add_argument('--device',         default='cuda')
    p.add_argument('--warmup_batches', default=10,   type=int)
    p.add_argument('--seed',           default=0,    type=int)
    return p.parse_args()


def build_model(nb_classes, ckpt_path, device):
    model = create_model(
        'labram_base_patch200_200', pretrained=False,
        num_classes=nb_classes,
        drop_rate=0.0, drop_path_rate=0.1, attn_drop_rate=0.0,
        drop_block_rate=None, use_mean_pooling=True, init_scale=0.001,
        use_rel_pos_bias=False, use_abs_pos_emb=True,
        init_values=0.1, qkv_bias=False,
    )
    ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k:
            state.pop(k)
    utils.load_state_dict(model, state, prefix='')
    model.to(device).eval()
    return model


@torch.no_grad()
def evaluate(model, loader, n_samples, device, input_chans, cfg, warmup):
    is_bin   = cfg['is_binary']
    use_cuda = device.type == 'cuda'

    if use_cuda:
        for i, (eeg, _) in enumerate(loader):
            if i >= warmup: break
            eeg = eeg.float().to(device) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            with torch.amp.autocast('cuda'):
                model(eeg, input_chans=input_chans)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    all_out, all_tgt, bt = [], [], []
    wall = time.perf_counter()

    for eeg, tgt in loader:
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
                out = model(eeg, input_chans=input_chans)
            ev_e.record()
            torch.cuda.synchronize(device)
            bt.append(ev_s.elapsed_time(ev_e))
        else:
            out = model(eeg, input_chans=input_chans)
            bt.append((time.perf_counter() - t0) * 1000)

        if is_bin:
            out = torch.sigmoid(out).cpu()
            tgt = tgt.float().unsqueeze(-1)
        else:
            out = out.cpu()
        all_out.append(out); all_tgt.append(tgt)

    wall_elapsed = time.perf_counter() - wall
    outs = torch.cat(all_out).numpy()
    tgts = torch.cat(all_tgt).numpy()
    metrics = utils.get_metrics(outs, tgts, cfg['metrics'], is_bin, threshold=0.5)

    bt_arr       = np.array(bt)
    total_gpu_ms = bt_arr.sum()
    ms_per_s     = total_gpu_ms / n_samples
    throughput   = 1000.0 / ms_per_s
    peak_mb      = (torch.cuda.max_memory_allocated(device) / 1024**2
                    if use_cuda else float('nan'))

    return metrics, {
        'ms_per_sample':  round(ms_per_s, 4),
        'throughput':     round(throughput, 1),
        'total_gpu_ms':   round(total_gpu_ms, 2),
        'wall_elapsed':   round(wall_elapsed, 3),
        'batch_ms_mean':  round(float(bt_arr.mean()), 2),
        'batch_ms_std':   round(float(bt_arr.std()),  2),
        'peak_gpu_mb':    round(peak_mb, 1),
    }


def main():
    args   = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    device      = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    input_chans = utils.get_input_chans(CH_NAMES)

    sep  = '=' * 62
    sep2 = '-' * 62

    for ds in args.datasets:
        cfg = DATASET_CFG[ds]
        print(f'\n{sep}')
        print(f'  {cfg["label"]}  |  batch_size={args.batch_size}')
        print(sep)

        _, test_ds, _ = getattr(utils, cfg['prepare_fn'])(cfg['data'])
        loader = torch.utils.data.DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
            drop_last=False)
        n_samples = len(test_ds)
        print(f'  테스트 샘플: {n_samples:,}  |  체크포인트: {cfg["ckpt"]}')

        model = build_model(cfg['nb_classes'], cfg['ckpt'], device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  파라미터 수: {n_params:,}')

        metrics, speed = evaluate(model, loader, n_samples, device,
                                  input_chans, cfg, args.warmup_batches)

        print(f'\n  [ 분류 성능 ]')
        print(sep2)
        for k in cfg['metrics']:
            print(f'  {k:<24}: {metrics[k]:.4f}')

        print(f'\n  [ 추론 속도 ]')
        print(sep2)
        print(f'  GPU 순수 추론 시간 : {speed["total_gpu_ms"]/1000:.3f} s')
        print(f'  전체 실행 시간     : {speed["wall_elapsed"]:.3f} s  (데이터 로드 포함)')
        print(f'  샘플당 평균 시간   : {speed["ms_per_sample"]:.4f} ms')
        print(f'  처리량             : {speed["throughput"]:,.1f} samples/sec')
        print(f'  배치 평균(ms)      : {speed["batch_ms_mean"]:.2f} ± {speed["batch_ms_std"]:.2f}')
        if not np.isnan(speed['peak_gpu_mb']):
            print(f'  최대 GPU 메모리    : {speed["peak_gpu_mb"]:.1f} MB')
        print(sep)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
