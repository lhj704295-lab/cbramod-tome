import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import (
    apply_patch, apply_patch_fast,
    apply_patch_spatial_fast, apply_patch_spatial_standard,
    _LABRAM_CH_ORDER
)
from einops import rearrange

device      = torch.device('cuda')
torch.backends.cudnn.benchmark = True
input_chans = utils.get_input_chans(_LABRAM_CH_ORDER)

SCHED_046   = [0,0,0,0, 4,4,4,4, 6,6,6,6]
SCHED_0_4_6 = [0,0, 4,4,4,4,4,4, 6,6,6,6]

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

def load_model(cfg, pfn, sched, beta=0.5, prop=True):
    m = create_model('labram_base_patch200_200', pretrained=False,
                     num_classes=cfg['nb_classes'], use_abs_pos_emb=True,
                     qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if pfn == 'standard':
        apply_patch(m, prop_attn=prop)
    elif pfn == 'spatial_standard':
        apply_patch_spatial_standard(m, beta=beta, prop_attn=prop)
    elif pfn == 'spatial_fast':
        apply_patch_spatial_fast(m, alpha=1.0 - beta)
    elif pfn == 'fast':
        apply_patch_fast(m)
    if pfn:
        m.r = sched
    m.to(device).eval()
    return m

def n_rem(n, s):
    for r in s:
        n -= min(r, (n-1)//2)
    return n

def run(ds_name, batch_size):
    cfg     = DS_CFG[ds_name]
    is_bin  = cfg['is_binary']
    metrics = cfg['metrics']
    _, test_ds, _ = getattr(utils, cfg['prepare'])(cfg['data'])
    loader  = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    configs = [
        # label,                                     pfn,               sched,      beta
        ('기준',                                     None,              None,       0.0),
        # ── 표준 ToMe ────────────────────────────────────────────────────────
        ('표준 ToMe [0×4→4×4→6×4]',                'standard',        SCHED_046,  0.0),
        ('표준 ToMe [0×2→4×6→6×4]',                'standard',        SCHED_0_4_6,0.0),
        # ── Spatial Standard ToMe (신규) ─────────────────────────────────────
        ('Spatial 표준 [0×4→4×4→6×4] β=0.3  ★',   'spatial_standard',SCHED_046,  0.3),
        ('Spatial 표준 [0×4→4×4→6×4] β=0.5  ★',   'spatial_standard',SCHED_046,  0.5),
        ('Spatial 표준 [0×4→4×4→6×4] β=1.0  ★',   'spatial_standard',SCHED_046,  1.0),
        ('Spatial 표준 [0×2→4×6→6×4] β=0.3  ★',   'spatial_standard',SCHED_0_4_6,0.3),
        ('Spatial 표준 [0×2→4×6→6×4] β=0.5  ★',   'spatial_standard',SCHED_0_4_6,0.5),
        # ── Fast ToMe / Spatial Fast ToMe (비교) ─────────────────────────────
        ('Fast ToMe [0×4→4×4→6×4]',                'fast',            SCHED_046,  0.0),
        ('Spatial Fast [0×4→4×4→6×4] α=0.5',      'spatial_fast',    SCHED_046,  0.5),
    ]

    col_w = 7
    print(f'\n  ■ {ds_name}  |  BS={batch_size}  |  {n_samples:,} samples')
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in metrics)
    print(f'\n  {"설정":<46}  {"잔여":>4}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─'*(46+4+col_w*len(metrics)+len(metrics)*2+24))

    base_tp = None
    for label, pfn, sched, beta in configs:
        model = load_model(cfg, pfn, sched, beta)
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
        m_res = utils.get_metrics(outs, tgts, metrics, is_binary=is_bin)
        tp  = 1000.0/(np.array(bt).sum()/n_samples)
        if base_tp is None: base_tp = tp
        vs  = f'x{tp/base_tp:.2f}'
        m_v = '  '.join(f'{m_res[k]:>{col_w}.4f}' for k in metrics)
        sc  = sched if sched else [0]*12
        nr  = n_rem(cfg['n_init'], sc) if pfn else cfg['n_init']
        print(f'  {label:<46}  {nr:>4}  {m_v}  {tp:>11,.0f}  {vs:>7}')
        del model; torch.cuda.empty_cache()

for bs in [128, 256]:
    print(f'\n{"="*100}\n  BATCH SIZE = {bs}\n{"="*100}')
    run('TUEV', bs)
    run('TUAB', bs)
