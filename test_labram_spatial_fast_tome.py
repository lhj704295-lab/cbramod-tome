"""
(4) LaBraM + Spatial Fast ToMe 성능 시험 스크립트
    10-20 Montage 공간 prior + CLS attention 기반 token pruning

기본 스케줄 (실험에서 최고 성능 확인):
    TUEV: [6×12]         → 잔여 44토큰, 처리량 ×1.36, Accuracy +0.0056
    TUAB: [8×12]         → 잔여 135토큰, PR-AUC +0.0097, ROC-AUC +0.0055

Usage:
    # 기본 실행 (데이터셋별 권장 스케줄 자동 적용)
    python test_labram_spatial_fast_tome.py

    # 모든 r 값 비교
    python test_labram_spatial_fast_tome.py --tome_r 4 6 8 --batch_size 128

    # 커스텀 스케줄 지정
    python test_labram_spatial_fast_tome.py --datasets TUEV --schedule "0,0,0,0,4,4,4,4,6,6,6,6" --alpha 0.3

    # α 값 변경 (α = CLS attention 가중치, 1-α = spatial 가중치)
    python test_labram_spatial_fast_tome.py --alpha 0.5
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from einops import rearrange
from timm.models import create_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ToMe'))
import utils
import modeling_finetune  # noqa: F401
from tome.patch.labram import apply_patch_spatial_fast, _LABRAM_CH_ORDER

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
        'nb_classes':     6,   'is_binary': False,
        'metrics':        ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted'],
        'ckpt':           './checkpoints/finetune_tuev_base/checkpoint-best.pth',
        'data':           '/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        'prepare_fn':     'prepare_TUEV_dataset',
        'label':          'TUEV 이벤트 분류 (6-class)',
        'n_tokens':       1 + 23 * 5,
        'default_sched':  [6] * 12,      # 권장: [6×12]
    },
    'TUAB': {
        'nb_classes':     1,   'is_binary': True,
        'metrics':        ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy'],
        'ckpt':           './checkpoints/finetune_tuab_base/checkpoint-best.pth',
        'data':           '/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        'prepare_fn':     'prepare_TUAB_dataset',
        'label':          'TUAB 이상 감지 (binary)',
        'n_tokens':       1 + 23 * 10,
        'default_sched':  [8] * 12,      # 권장: [8×12]
    },
}


def get_args():
    p = argparse.ArgumentParser('LaBraM + Spatial Fast ToMe 성능 시험')
    p.add_argument('--datasets',       nargs='+', default=['TUEV', 'TUAB'],
                   choices=['TUEV', 'TUAB'])
    p.add_argument('--tome_r',         nargs='+', type=int, default=None,
                   help='균등 스케줄 r 값 목록. 미지정 시 데이터셋별 권장 스케줄 사용.')
    p.add_argument('--schedule',       default=None, type=str,
                   help='레이어별 r 직접 지정 (쉼표 구분, 12개). '
                        '지정 시 --tome_r 및 기본 스케줄 무시.')
    p.add_argument('--alpha',          default=0.3, type=float,
                   help='CLS attention 가중치 (default=0.3). '
                        '1-alpha = spatial importance 가중치.')
    p.add_argument('--batch_size',     default=64,  type=int)
    p.add_argument('--num_workers',    default=4,   type=int)
    p.add_argument('--device',         default='cuda')
    p.add_argument('--warmup_batches', default=10,  type=int)
    p.add_argument('--seed',           default=0,   type=int)
    return p.parse_args()


def build_model(nb_classes, ckpt_path, device, r_param=None, alpha=0.3):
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
    if r_param is not None:
        apply_patch_spatial_fast(model, ch_names=_LABRAM_CH_ORDER, alpha=alpha)
        model.r = r_param
    model.to(device).eval()
    return model


def n_from_schedule(n_init, schedule):
    n = n_init
    for r in schedule:
        n -= min(r, (n - 1) // 2)
    return n


def compact(s):
    gs, cv, cc = [], s[0], 1
    for v in s[1:]:
        if v == cv: cc += 1
        else: gs.append(f'{cv}×{cc}'); cv, cc = v, 1
    gs.append(f'{cv}×{cc}')
    return '→'.join(gs)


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
            ev_e.record(); torch.cuda.synchronize(device)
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

    outs    = torch.cat(all_out).numpy()
    tgts    = torch.cat(all_tgt).numpy()
    metrics = utils.get_metrics(outs, tgts, cfg['metrics'], is_bin, threshold=0.5)
    bt_arr  = np.array(bt)
    ms_ps   = bt_arr.sum() / n_samples
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1024**2
               if use_cuda else float('nan'))
    return metrics, round(ms_ps, 4), round(1000.0 / ms_ps, 1), round(peak_mb, 1)


def main():
    args   = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    device      = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    input_chans = utils.get_input_chans(CH_NAMES)

    for ds in args.datasets:
        cfg = DATASET_CFG[ds]
        _, test_ds, _ = getattr(utils, cfg['prepare_fn'])(cfg['data'])
        loader = torch.utils.data.DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))
        n_samples = len(test_ds)

        # 스케줄 목록 결정
        if args.schedule is not None:
            custom = [int(x) for x in args.schedule.split(',')]
            assert len(custom) == 12
            r_configs = [(f'커스텀 [{compact(custom)}]', custom)]
        elif args.tome_r is not None:
            r_configs = [(f'r={r} [균등]', [r] * 12) for r in sorted(set(args.tome_r))]
        else:
            sched = cfg['default_sched']
            r_configs = [(f'권장 [{compact(sched)}]', sched)]

        metric_keys = cfg['metrics']
        col  = 8
        sep  = '=' * (32 + col * len(metric_keys) + 35)
        sep2 = '-' * len(sep)

        print(f'\n{sep}')
        print(f'  {cfg["label"]}  |  batch_size={args.batch_size}  |  '
              f'{n_samples:,} samples  |  α={args.alpha}')
        print(f'  spatial weight = {1-args.alpha:.1f}  '
              f'(CLS={args.alpha:.1f} + Spatial={1-args.alpha:.1f})')
        print(sep)
        hdr_m = '  '.join(f'{k[:8]:>{col}}' for k in metric_keys)
        print(f'  {"설정":<26}  {"잔여":>4}  {hdr_m}  {"ms/samp":>8}  {"samp/s":>8}  {"MB":>6}')
        print(sep2)

        # 기준 (r=0)
        model = build_model(cfg['nb_classes'], cfg['ckpt'], device)
        m, ms, tp, mb = evaluate(model, loader, n_samples, device,
                                  input_chans, cfg, args.warmup_batches)
        m_v = '  '.join(f'{m[k]:>{col}.4f}' for k in metric_keys)
        print(f'  {"기준 (Spatial 없음)":<26}  {cfg["n_tokens"]:>4}  '
              f'{m_v}  {ms:>8.4f}  {tp:>8,.0f}  {mb:>6.1f}')
        base_tp = tp
        del model; torch.cuda.empty_cache()

        for label, sched in r_configs:
            n_rem = n_from_schedule(cfg['n_tokens'], sched)
            model = build_model(cfg['nb_classes'], cfg['ckpt'], device,
                                 r_param=sched, alpha=args.alpha)
            m, ms, tp, mb = evaluate(model, loader, n_samples, device,
                                      input_chans, cfg, args.warmup_batches)
            m_v = '  '.join(f'{m[k]:>{col}.4f}' for k in metric_keys)
            vs  = f'×{tp/base_tp:.2f}'
            print(f'  {label:<26}  {n_rem:>4}  {m_v}  {ms:>8.4f}  {tp:>8,.0f}  {mb:>6.1f}  {vs}')
            del model; torch.cuda.empty_cache()

        print(sep)


if __name__ == '__main__':
    main()
