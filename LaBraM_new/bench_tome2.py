import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import apply_patch, apply_patch_fast
from einops import rearrange

device = torch.device('cuda')
torch.backends.cudnn.benchmark = True

ch_names = ['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8',
            'T3','T4','T5','T6','A1','A2','FZ','CZ','PZ','T1','T2']
input_chans = utils.get_input_chans(ch_names)
CKPT   = './checkpoints/finetune_tuev_base/checkpoint-best.pth'
METRICS = ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted']

def load_model(patch_fn=None, r=0, compile_mode=None):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=6,
                     use_abs_pos_emb=True, qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if patch_fn is not None:
        patch_fn(m); m.r = r
    m.to(device).eval()
    if compile_mode is not None:
        m = torch.compile(m, mode=compile_mode, dynamic=True)
        dummy = torch.randn(128, 23, 5, 200, device=device)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for _ in range(5): m(dummy, input_chans=input_chans)
    return m

_, test_ds, _ = utils.prepare_TUEV_dataset('/home/heat/TUH/TUEV/v2.0.1/edf/processed')
# drop_last=True: 마지막 불완전 배치 제외 → 고정 shape 보장
loader_fix = torch.utils.data.DataLoader(
    test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
loader_all = torch.utils.data.DataLoader(
    test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
n_fix = (len(test_ds) // 128) * 128
n_all = len(test_ds)

configs = [
    ('기준',                           None,             0, None,            loader_all, n_all),
    ('표준 ToMe r=8',                  apply_patch,      8, None,            loader_all, n_all),
    ('Fast ToMe r=8',                 apply_patch_fast, 8, None,            loader_all, n_all),
    ('기준 + compile(default)',         None,             0, 'default',       loader_fix, n_fix),
    ('표준 ToMe r=8 + compile(default)',apply_patch,      8, 'default',       loader_fix, n_fix),
    ('Fast ToMe r=8 + compile(default)',apply_patch_fast,8, 'default',       loader_fix, n_fix),
]

print('  {:<38}  {:>6}  {:>6}  {:>6}  {:>6}  {:>12}  {:>8}'.format(
    '설정','Acc','BalAcc','Kappa','F1','throughput','vs기준'))
print('  ' + '-'*92)
base_tp = None

for label, patch_fn, r, cmode, loader, n_samp in configs:
    model = load_model(patch_fn, r, cmode)
    torch.cuda.synchronize()
    all_out, all_tgt, bt = [], [], []
    with torch.no_grad():
        for eeg, tgt in loader:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            eeg = eeg.float().to(device, non_blocking=True) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            with torch.amp.autocast('cuda'):
                out = model(eeg, input_chans=input_chans)
            ev_e.record()
            torch.cuda.synchronize()
            bt.append(ev_s.elapsed_time(ev_e))
            all_out.append(out.cpu()); all_tgt.append(tgt)

    outs = torch.cat(all_out).numpy()
    tgts = torch.cat(all_tgt).numpy()
    m    = utils.get_metrics(outs, tgts, METRICS, is_binary=False)
    tp   = 1000.0 / (np.array(bt).sum() / n_samp)
    if base_tp is None: base_tp = tp
    vs = 'x{:.2f}'.format(tp / base_tp)
    print('  {:<38}  {:6.4f}  {:6.4f}  {:6.4f}  {:6.4f}  {:12,.0f}  {:>8}'.format(
        label, m['accuracy'], m['balanced_accuracy'],
        m['cohen_kappa'], m['f1_weighted'], tp, vs))
    del model; torch.cuda.empty_cache()
