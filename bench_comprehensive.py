import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import (
    apply_patch_fast, apply_patch_spectral_fast,
    apply_patch_spatial_fast, _LABRAM_CH_ORDER
)
from einops import rearrange

device      = torch.device('cuda')
torch.backends.cudnn.benchmark = True
input_chans = utils.get_input_chans(_LABRAM_CH_ORDER)

DS_CFG = {
    'TUEV': dict(
        nb_classes=6, is_binary=False,
        metrics=['accuracy','balanced_accuracy','cohen_kappa','f1_weighted'],
        ckpt='./checkpoints/finetune_tuev_base/checkpoint-best.pth',
        prepare='prepare_TUEV_dataset',
        data='/home/heat/TUH/TUEV/v2.0.1/edf/processed', n_init=116),
    'TUAB': dict(
        nb_classes=1, is_binary=True,
        metrics=['pr_auc','roc_auc','accuracy','balanced_accuracy'],
        ckpt='./checkpoints/finetune_tuab_base/checkpoint-best.pth',
        prepare='prepare_TUAB_dataset',
        data='/home/heat/TUH/TUAB/v3.0.1/edf/processed', n_init=231),
}

def n_rem(n, s):
    for r in s:
        n -= min(r, (n-1)//2)
    return n

def compact(s):
    gs, cv, cc = [], s[0], 1
    for v in s[1:]:
        if v == cv: cc += 1
        else: gs.append(f'{cv}×{cc}'); cv, cc = v, 1
    gs.append(f'{cv}×{cc}')
    return '→'.join(gs)

def load_model(cfg, pfn, sched, alpha):
    m = create_model('labram_base_patch200_200', pretrained=False,
                     num_classes=cfg['nb_classes'], use_abs_pos_emb=True,
                     qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if pfn == 'fast':
        apply_patch_fast(m); m.r = sched
    elif pfn == 'spectral':
        apply_patch_spectral_fast(m, alpha=alpha); m.r = sched
    elif pfn == 'spatial':
        apply_patch_spatial_fast(m, alpha=alpha); m.r = sched
    m.to(device).eval()
    return m

def run(ds_name, schedules, batch_size):
    cfg     = DS_CFG[ds_name]
    is_bin  = cfg['is_binary']
    metrics = cfg['metrics']
    col_w   = 7

    _, test_ds, _ = getattr(utils, cfg['prepare'])(cfg['data'])
    loader  = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    print(f'\n  ■ {ds_name}  |  BS={batch_size}  |  {n_samples:,} samples')
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in metrics)
    print(f'\n  {"방법":<22}  {"스케줄":<20}  {"잔여":>4}  {m_hdr}  {"처리량":>10}  {"vs기준":>7}')
    print('  ' + '─'*(22+20+4+col_w*len(metrics)+len(metrics)*2+22))

    base_tp = None

    # 기준
    model = load_model(cfg, None, None, 0)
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
                out = torch.sigmoid(out).cpu(); tgt = tgt.float().unsqueeze(-1)
            else:
                out = out.cpu()
            all_out.append(out); all_tgt.append(tgt)
    outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
    res  = utils.get_metrics(outs, tgts, metrics, is_binary=is_bin)
    tp   = 1000.0/(np.array(bt).sum()/n_samples)
    base_tp = tp
    m_v  = '  '.join(f'{res[k]:>{col_w}.4f}' for k in metrics)
    print(f'  {"기준":<22}  {"—":<20}  {cfg["n_init"]:>4}  {m_v}  {tp:>10,.0f}  {"—":>7}')
    del model; torch.cuda.empty_cache()

    # ToMe 방법들
    for sched in schedules:
        nr = n_rem(cfg['n_init'], sched)
        sc_str = compact(sched)
        for pfn, alpha, method_label in [
            ('fast',     0.0, 'Fast'),
            ('spectral', 0.3, 'Spectral α=0.3'),
            ('spatial',  0.3, 'Spatial  α=0.3'),
        ]:
            model = load_model(cfg, pfn, sched, alpha)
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
                        out = torch.sigmoid(out).cpu(); tgt = tgt.float().unsqueeze(-1)
                    else:
                        out = out.cpu()
                    all_out.append(out); all_tgt.append(tgt)
            outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
            res  = utils.get_metrics(outs, tgts, metrics, is_binary=is_bin)
            tp   = 1000.0/(np.array(bt).sum()/n_samples)
            vs   = f'x{tp/base_tp:.2f}'
            m_v  = '  '.join(f'{res[k]:>{col_w}.4f}' for k in metrics)
            print(f'  {method_label:<22}  {sc_str:<20}  {nr:>4}  {m_v}  {tp:>10,.0f}  {vs:>7}')
            del model; torch.cuda.empty_cache()

# 스케줄 정의
TUEV_SCHEDULES = [
    [0,0,0,0, 4,4,4,4, 6,6,6,6],    # 0×4→4×4→6×4
    [4]*12,                           # 균등 r=4
    [6]*12,                           # 균등 r=6
    [8]*12,                           # 균등 r=8
]
TUAB_SCHEDULES = [
    [0,0, 8,8,8,8,8,8,8,8,8,8],      # 0×2→8×10
    [4]*12,                           # 균등 r=4
    [6]*12,                           # 균등 r=6
    [8]*12,                           # 균등 r=8
]

for bs in [128, 256, 512]:
    print(f'\n{"="*100}\n  BATCH SIZE = {bs}\n{"="*100}')
    run('TUEV', TUEV_SCHEDULES, bs)
    run('TUAB', TUAB_SCHEDULES, bs)
