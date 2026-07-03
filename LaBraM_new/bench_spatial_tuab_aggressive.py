import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import apply_patch_fast, apply_patch_spatial_fast, _LABRAM_CH_ORDER
from einops import rearrange

device = torch.device('cuda')
torch.backends.cudnn.benchmark = True
input_chans = utils.get_input_chans(_LABRAM_CH_ORDER)
CKPT    = './checkpoints/finetune_tuab_base/checkpoint-best.pth'
METRICS = ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy']

SCHED_046   = [0,0,0,0, 4,4,4,4, 6,6,6,6]   # 기존 (183)
SCHED_0_4_6 = [0,0, 4,4,4,4,4,4, 6,6,6,6]   # 기존 (183)
SCHED_464   = [0,0,0,0, 6,6,6,6, 8,8,8,8]   # 175
SCHED_488   = [0,0,0,0, 8,8,8,8, 8,8,8,8]   # 167
SCHED_268   = [0,0, 6,6,6,6,6,6, 8,8,8,8]   # 163
SCHED_248   = [0,0, 4,4,4,4,4,4, 8,8,8,8]   # 175
SCHED_2_810 = [0,0, 8,8,8,8,8,8, 8,8,8,8]   # 151
SCHED_266   = [0,0,0,0, 6,6,6,6,6,6,6,6]    # 183 (분포 다름)
SCHED_2_610 = [0,0, 6,6,6,6,6,6,6,6,6,6]    # 171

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

def load_model(pfn, sched, alpha=0.5):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=1,
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if pfn == 'fast':
        apply_patch_fast(m)
    elif pfn == 'spatial':
        apply_patch_spatial_fast(m, alpha=alpha)
    if pfn:
        m.r = sched
    m.to(device).eval()
    return m

_, test_ds, _ = utils.prepare_TUAB_dataset('/home/heat/TUH/TUAB/v3.0.1/edf/processed')

configs = [
    # label,                               pfn,      sched,      alpha
    ('기준',                               None,     None,       0.0),
    # ── 기존 최적 (비교 기준) ──────────────────────────────────────────────
    ('Fast  [0×2→4×6→6×4]    (183)',      'fast',   SCHED_0_4_6,0.0),
    ('Spatial[0×2→4×6→6×4] α=0.5 (183)', 'spatial',SCHED_0_4_6,0.5),
    # ── 공격적 스케줄: 잔여 토큰 175 ──────────────────────────────────────
    ('Fast  [0×4→6×4→8×4]    (175)',      'fast',   SCHED_464,  0.0),
    ('Spatial[0×4→6×4→8×4] α=0.5 (175)', 'spatial',SCHED_464,  0.5),
    ('Spatial[0×4→6×4→8×4] α=0.3 (175)', 'spatial',SCHED_464,  0.3),
    ('Fast  [0×2→4×6→8×4]    (175)',      'fast',   SCHED_248,  0.0),
    ('Spatial[0×2→4×6→8×4] α=0.5 (175)', 'spatial',SCHED_248,  0.5),
    ('Spatial[0×2→4×6→8×4] α=0.3 (175)', 'spatial',SCHED_248,  0.3),
    # ── 공격적 스케줄: 잔여 토큰 171 ──────────────────────────────────────
    ('Spatial[0×2→6×10]     α=0.5 (171)', 'spatial',SCHED_2_610,0.5),
    ('Spatial[0×2→6×10]     α=0.3 (171)', 'spatial',SCHED_2_610,0.3),
    # ── 공격적 스케줄: 잔여 토큰 167 ──────────────────────────────────────
    ('Fast  [0×4→8×8]        (167)',       'fast',  SCHED_488,  0.0),
    ('Spatial[0×4→8×8]      α=0.5 (167)', 'spatial',SCHED_488,  0.5),
    ('Spatial[0×4→8×8]      α=0.3 (167)', 'spatial',SCHED_488,  0.3),
    # ── 공격적 스케줄: 잔여 토큰 163 ──────────────────────────────────────
    ('Fast  [0×2→6×6→8×4]   (163)',        'fast',  SCHED_268,  0.0),
    ('Spatial[0×2→6×6→8×4] α=0.5 (163)', 'spatial',SCHED_268,  0.5),
    ('Spatial[0×2→6×6→8×4] α=0.3 (163)', 'spatial',SCHED_268,  0.3),
    # ── 공격적 스케줄: 잔여 토큰 151 ──────────────────────────────────────
    ('Fast  [0×2→8×10]       (151)',        'fast',  SCHED_2_810,0.0),
    ('Spatial[0×2→8×10]    α=0.5 (151)',  'spatial',SCHED_2_810,0.5),
    ('Spatial[0×2→8×10]    α=0.3 (151)',  'spatial',SCHED_2_810,0.3),
]

col_w = 7
for bs in [128, 256]:
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    print(f'\n{"="*100}\n  TUAB  |  BS={bs}  |  {n_samples:,} samples\n{"="*100}')
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in METRICS)
    print(f'\n  {"설정":<46}  {"잔여":>4}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─'*(46+4+col_w*len(METRICS)+len(METRICS)*2+24))

    base_tp = None
    for label, pfn, sched, alpha in configs:
        model = load_model(pfn, sched, alpha)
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
                out = torch.sigmoid(out).cpu(); tgt = tgt.float().unsqueeze(-1)
                all_out.append(out); all_tgt.append(tgt)

        outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
        m_res = utils.get_metrics(outs, tgts, METRICS, is_binary=True)
        tp  = 1000.0/(np.array(bt).sum()/n_samples)
        if base_tp is None: base_tp = tp
        vs  = f'x{tp/base_tp:.2f}'
        m_v = '  '.join(f'{m_res[k]:>{col_w}.4f}' for k in METRICS)
        nr  = n_rem(231, sched) if sched else 231
        print(f'  {label:<46}  {nr:>4}  {m_v}  {tp:>11,.0f}  {vs:>7}')
        del model; torch.cuda.empty_cache()
