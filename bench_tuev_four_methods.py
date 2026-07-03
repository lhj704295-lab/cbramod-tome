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
CKPT        = './checkpoints/finetune_tuev_base/checkpoint-best.pth'
METRICS     = ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted']
SCHED       = [0,0, 8,8,8,8,8,8,8,8,8,8]   # 0×2→8×10

def n_rem(n, s):
    for r in s:
        n -= min(r, (n-1)//2)
    return n

def load_model(pfn, alpha):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=6,
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if pfn == 'fast':
        apply_patch_fast(m); m.r = SCHED
    elif pfn == 'spectral':
        apply_patch_spectral_fast(m, alpha=alpha); m.r = SCHED
    elif pfn == 'spatial':
        apply_patch_spatial_fast(m, alpha=alpha); m.r = SCHED
    m.to(device).eval()
    return m

configs = [
    ('기준',                          None,      0.0),
    ('Fast [0×2→8×10]',              'fast',    0.0),
    ('Spectral α=0.3 [0×2→8×10]',   'spectral',0.3),
    ('Spatial α=0.3 [0×2→8×10]',    'spatial', 0.3),
]
# spatial_fast: alpha = CLS attention weight → spatial weight = 1-alpha
# spatial importance weight = 0.3 → CLS alpha = 0.7

_, test_ds, _ = utils.prepare_TUEV_dataset('/home/heat/TUH/TUEV/v2.0.1/edf/processed')
n_samples = len(test_ds)
n_tok     = n_rem(116, SCHED)

col_w = 7
for bs in [256, 512]:
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    print(f'\n  TUEV  |  BS={bs}  |  {n_samples:,} samples  |  스케줄 [0×2→8×10] 잔여={n_tok}토큰')
    m_hdr = '  '.join(f'{k[:7]:>{col_w}}' for k in METRICS)
    print(f'\n  {"설정":<36}  {"잔여":>4}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─'*88)

    base_tp = None
    for label, pfn, alpha in configs:
        model = load_model(pfn, alpha)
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
                all_out.append(out.cpu()); all_tgt.append(tgt)

        outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
        res  = utils.get_metrics(outs, tgts, METRICS, is_binary=False)
        tp   = 1000.0/(np.array(bt).sum()/n_samples)
        if base_tp is None: base_tp = tp
        vs   = f'x{tp/base_tp:.2f}'
        m_v  = '  '.join(f'{res[k]:>{col_w}.4f}' for k in METRICS)
        nr   = n_tok if pfn else 116
        print(f'  {label:<36}  {nr:>4}  {m_v}  {tp:>11,.0f}  {vs:>7}')
        del model; torch.cuda.empty_cache()
