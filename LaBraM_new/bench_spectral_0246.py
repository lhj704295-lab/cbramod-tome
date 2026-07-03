import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import apply_patch_fast, apply_patch_spectral_fast
from einops import rearrange

device = torch.device('cuda')
torch.backends.cudnn.benchmark = True

ch_names = ['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8',
            'T3','T4','T5','T6','A1','A2','FZ','CZ','PZ','T1','T2']
input_chans = utils.get_input_chans(ch_names)

# 새 스케줄: r=0×2, r=4×6, r=6×4
SCHED_0_4_6 = [0,0, 4,4,4,4,4,4, 6,6,6,6]

# 비교 대상 기존 스케줄
SCHED_046   = [0,0,0,0, 4,4,4,4, 6,6,6,6]   # 이전 최적

def n_remaining(n_init, schedule):
    n = n_init
    for r in schedule:
        n -= min(r, (n-1)//2)
    return n

def compact(s):
    gs, cv, cc = [], s[0], 1
    for v in s[1:]:
        if v == cv: cc += 1
        else: gs.append(f'{cv}×{cc}'); cv, cc = v, 1
    gs.append(f'{cv}×{cc}')
    return '→'.join(gs)

print(f'새 스케줄  {compact(SCHED_0_4_6)}: TUEV {n_remaining(116, SCHED_0_4_6)}토큰  TUAB {n_remaining(231, SCHED_0_4_6)}토큰  합계={sum(SCHED_0_4_6)}')
print(f'기존 스케줄 {compact(SCHED_046)}:  TUEV {n_remaining(116, SCHED_046)}토큰  TUAB {n_remaining(231, SCHED_046)}토큰  합계={sum(SCHED_046)}')

DS_CFG = {
    'TUEV': dict(
        nb_classes=6, is_binary=False,
        metrics=['accuracy','balanced_accuracy','cohen_kappa','f1_weighted'],
        ckpt='./checkpoints/finetune_tuev_base/checkpoint-best.pth',
        prepare='prepare_TUEV_dataset',
        data='/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        n_init=116,
    ),
    'TUAB': dict(
        nb_classes=1, is_binary=True,
        metrics=['pr_auc','roc_auc','accuracy','balanced_accuracy'],
        ckpt='./checkpoints/finetune_tuab_base/checkpoint-best.pth',
        prepare='prepare_TUAB_dataset',
        data='/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        n_init=231,
    ),
}

def load_model(cfg, patch_fn=None, schedule=None, r=0, alpha=0.5):
    m = create_model('labram_base_patch200_200', pretrained=False,
                     num_classes=cfg['nb_classes'],
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if patch_fn == 'fast':
        apply_patch_fast(m)
        m.r = schedule if schedule is not None else r
    elif patch_fn == 'spectral':
        apply_patch_spectral_fast(m, alpha=alpha)
        m.r = schedule if schedule is not None else r
    m.to(device).eval()
    return m

def run(ds_name, batch_size):
    cfg = DS_CFG[ds_name]
    prepare_fn = getattr(utils, cfg['prepare'])
    _, test_ds, _ = prepare_fn(cfg['data'])
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    configs = [
        ('기준',                                   None,       None,         0,   0.0),
        ('Fast ToMe [0×4→4×4→6×4]',              'fast',     SCHED_046,    0,   0.0),
        ('Fast ToMe [0×2→4×6→6×4]  ★신규',       'fast',     SCHED_0_4_6,  0,   0.0),
        ('Spectral Fast [0×4→4×4→6×4] α=0.5',   'spectral', SCHED_046,    0,   0.5),
        ('Spectral Fast [0×4→4×4→6×4] α=0.3',   'spectral', SCHED_046,    0,   0.3),
        ('Spectral Fast [0×2→4×6→6×4] α=0.5 ★', 'spectral', SCHED_0_4_6,  0,   0.5),
        ('Spectral Fast [0×2→4×6→6×4] α=0.3 ★', 'spectral', SCHED_0_4_6,  0,   0.3),
    ]

    metrics = cfg['metrics']
    is_bin  = cfg['is_binary']
    n_init  = cfg['n_init']
    col_w   = 7

    print(f'\n  ■ {ds_name}  |  BS={batch_size}  |  {n_samples:,} samples')
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in metrics)
    print(f'\n  {"설정":<44}  {"잔여":>4}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─'*(44+4+col_w*len(metrics)+len(metrics)*2+24))

    base_tp = None
    for label, pfn, sched, r, alpha in configs:
        model = load_model(cfg, pfn, sched, r, alpha)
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
        sc  = sched if sched is not None else [r]*12
        n_r = n_remaining(n_init, sc) if pfn else n_init
        print(f'  {label:<44}  {n_r:>4}  {m_v}  {tp:>11,.0f}  {vs:>7}')
        del model; torch.cuda.empty_cache()

for bs in [128, 256, 512]:
    print(f'\n{"="*90}\n  BATCH SIZE = {bs}\n{"="*90}')
    run('TUEV', bs)
    run('TUAB', bs)
