import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import (
    apply_patch_fast, apply_patch_spectral_fast, apply_patch_adaptive_fast
)
from einops import rearrange

device = torch.device('cuda')
torch.backends.cudnn.benchmark = True

ch_names = ['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8',
            'T3','T4','T5','T6','A1','A2','FZ','CZ','PZ','T1','T2']
input_chans = utils.get_input_chans(ch_names)

SCHED_PROTECT4 = [0,0,0,0, 8,8,8,8, 8,8,8,8]  # 초기 4블록 보호, 나머지 8블록 r=8
SCHED_046      = [0,0,0,0, 4,4,4,4, 6,6,6,6]

def load_model(ds, patch_fn=None, schedule=None, r=8, alpha=0.5,
               r_sched=None, thresholds=None, log_ent=False):
    nb = 6 if ds == 'TUEV' else 1
    ckpt_p = (f'./checkpoints/finetune_{"tuev" if ds=="TUEV" else "tuab"}'
              f'_base/checkpoint-best.pth')
    m = create_model('labram_base_patch200_200', pretrained=False,
                     num_classes=nb, use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(ckpt_p, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if patch_fn == 'fast':
        apply_patch_fast(m)
        m.r = schedule if schedule else r
    elif patch_fn == 'spectral':
        apply_patch_spectral_fast(m, alpha=alpha)
        m.r = schedule if schedule else r
    elif patch_fn == 'adaptive':
        apply_patch_adaptive_fast(m, r_schedule=r_sched,
                                  thresholds=thresholds, log_entropy=log_ent)
        m.r = schedule if schedule else r
    m.to(device).eval()
    return m

def run_bench(ds, configs, batch_size=128):
    is_bin   = ds == 'TUAB'
    metrics  = (['pr_auc','roc_auc','accuracy','balanced_accuracy'] if is_bin
                else ['accuracy','balanced_accuracy','cohen_kappa','f1_weighted'])
    prep     = getattr(utils, f'prepare_{"TUAB" if is_bin else "TUEV"}_dataset')
    data_dir = (f'/home/heat/TUH/{"TUAB/v3.0.1" if is_bin else "TUEV/v2.0.1"}'
                f'/edf/processed')
    _, test_ds, _ = prep(data_dir)
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    print(f'\n  ■ {ds}  |  BS={batch_size}  |  {n_samples:,} samples')
    col_w = 7
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in metrics)
    print(f'\n  {"설정":<44}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─' * (44 + col_w*len(metrics) + len(metrics)*2 + 22))

    base_tp = None
    for row in configs:
        label = row[0]; kwargs = row[1]
        model = load_model(ds, **kwargs)
        torch.cuda.synchronize()

        with torch.no_grad(), torch.amp.autocast('cuda'):
            for i, (eeg, _) in enumerate(loader):
                if i >= 10: break
                eeg = eeg.float().to(device)/100
                eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
                model(eeg, input_chans=input_chans)
        torch.cuda.synchronize()

        all_out, all_tgt, bt = [], [], []
        with torch.no_grad():
            for eeg, tgt in loader:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                eeg = eeg.float().to(device, non_blocking=True)/100
                eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
                with torch.amp.autocast('cuda'):
                    out = model(eeg, input_chans=input_chans)
                ev_e.record(); torch.cuda.synchronize()
                bt.append(ev_s.elapsed_time(ev_e))
                if is_bin:
                    out = torch.sigmoid(out).cpu()
                    tgt = tgt.float().unsqueeze(-1)
                else:
                    out = out.cpu()
                all_out.append(out); all_tgt.append(tgt)

        outs = torch.cat(all_out).numpy()
        tgts = torch.cat(all_tgt).numpy()
        m_res = utils.get_metrics(outs, tgts, metrics, is_binary=is_bin)
        tp  = 1000.0/(np.array(bt).sum()/n_samples)
        if base_tp is None: base_tp = tp
        vs  = f'x{tp/base_tp:.2f}'
        m_v = '  '.join(f'{m_res[k]:>{col_w}.4f}' for k in metrics)
        print(f'  {label:<44}  {m_v}  {tp:>11,.0f}  {vs:>7}')

        # entropy 로그 출력 (adaptive 모델)
        if kwargs.get('log_ent') and hasattr(model, '_tome_info'):
            elog = model._tome_info.get('entropy_log', [])
            if elog:
                print(f'    entropy/block: {[f"{e:.2f}" for e in elog]}')
        del model; torch.cuda.empty_cache()


# ── threshold 캘리브레이션 (TUEV entropy 분포 확인) ──────────────────────────
print('\n=== Entropy 분포 캘리브레이션 (TUEV, 기준 모델 + log_entropy) ===')
cal_model = load_model('TUEV', patch_fn='adaptive',
                       schedule=SCHED_PROTECT4,
                       r_sched={"easy":8,"medium":4,"hard":0},
                       thresholds=(9999, 9999),   # 실제 병합 안 함 (threshold 크게)
                       log_ent=True)
_, cal_ds, _ = utils.prepare_TUEV_dataset('/home/heat/TUH/TUEV/v2.0.1/edf/processed')
cal_loader = torch.utils.data.DataLoader(cal_ds, batch_size=128, shuffle=False,
                                          num_workers=4, pin_memory=True)
entropies = []
with torch.no_grad(), torch.amp.autocast('cuda'):
    for i, (eeg, _) in enumerate(cal_loader):
        if i >= 30: break  # 30배치 = 3,840 샘플로 추정
        cal_model._tome_info['entropy_log'] = []
        eeg = eeg.float().to(device)/100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
        cal_model(eeg, input_chans=input_chans)
        elog = cal_model._tome_info.get('entropy_log', [])
        if elog: entropies.append(elog)

if entropies:
    arr = np.array(entropies)   # (n_batches, n_blocks_with_r)
    mean_per_block = arr.mean(0)
    std_per_block  = arr.std(0)
    p25 = np.percentile(arr, 25, axis=0)
    p75 = np.percentile(arr, 75, axis=0)
    print(f'블록별 평균 entropy (r>0 블록): {[f"{v:.2f}" for v in mean_per_block]}')
    print(f'블록별 std:                     {[f"{v:.2f}" for v in std_per_block]}')
    print(f'25th percentile:                {[f"{v:.2f}" for v in p25]}')
    print(f'75th percentile:                {[f"{v:.2f}" for v in p75]}')
    global_mean = arr.mean(); global_std = arr.std()
    θ_easy = global_mean - 0.5*global_std
    θ_hard = global_mean + 0.5*global_std
    print(f'\n→ 권장 threshold: θ_easy={θ_easy:.2f}, θ_hard={θ_hard:.2f}')
else:
    θ_easy, θ_hard = 1.5, 2.5
    print(f'캘리브레이션 실패, 기본값 사용: θ_easy={θ_easy}, θ_hard={θ_hard}')

del cal_model; torch.cuda.empty_cache()

# ── 본 비교 실험 ──────────────────────────────────────────────────────────────
TUEV_CONFIGS = [
    ('기준',
     dict()),
    ('Fast ToMe r=8 [균등]',
     dict(patch_fn='fast', r=8)),
    ('Fast ToMe [0x4→4x4→6x4]',
     dict(patch_fn='fast', schedule=SCHED_046)),
    ('Spectral Fast [0x4→4x4→6x4] α=0.3',
     dict(patch_fn='spectral', schedule=SCHED_046, alpha=0.3)),
    (f'Adaptive Fast [0x4→r_adapt] easy={int(round(θ_easy,1))} hard={int(round(θ_hard,1))}',
     dict(patch_fn='adaptive', schedule=SCHED_PROTECT4,
          r_sched={"easy":8,"medium":4,"hard":0},
          thresholds=(round(θ_easy,2), round(θ_hard,2)))),
    ('Adaptive Fast [0x4→r_adapt] 넓은 범위',
     dict(patch_fn='adaptive', schedule=SCHED_PROTECT4,
          r_sched={"easy":8,"medium":4,"hard":0},
          thresholds=(θ_easy*0.7, θ_hard*1.3))),
]

TUAB_CONFIGS = [
    ('기준',
     dict()),
    ('Fast ToMe r=8 [균등]',
     dict(patch_fn='fast', r=8)),
    ('Fast ToMe [0x4→4x4→8x4]',
     dict(patch_fn='fast', schedule=[0,0,0,0,4,4,4,4,8,8,8,8])),
    (f'Adaptive Fast [0x4→r_adapt]',
     dict(patch_fn='adaptive', schedule=SCHED_PROTECT4,
          r_sched={"easy":8,"medium":4,"hard":0},
          thresholds=(round(θ_easy,2), round(θ_hard,2)))),
]

for bs in [128, 256]:
    print(f'\n{"="*88}\n  BATCH SIZE = {bs}\n{"="*88}')
    run_bench('TUEV', TUEV_CONFIGS, batch_size=bs)
    run_bench('TUAB', TUAB_CONFIGS, batch_size=bs)
