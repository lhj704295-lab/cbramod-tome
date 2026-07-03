import sys
sys.path.insert(0, 'ToMe')
import torch, utils, modeling_finetune, numpy as np
from timm.models import create_model
from tome.patch.labram import apply_patch_spectral_fast, _LABRAM_CH_ORDER
from einops import rearrange

device      = torch.device('cuda')
torch.backends.cudnn.benchmark = True
input_chans = utils.get_input_chans(_LABRAM_CH_ORDER)

SCHED = [0,0, 8,8,8,8,8,8,8,8,8,8]   # 0×2→8×10

def n_rem(n, s):
    for r in s:
        n -= min(r, (n-1)//2)
    return n

def load_model(alpha):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=1,
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load('./checkpoints/finetune_tuab_base/checkpoint-best.pth',
                       map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    apply_patch_spectral_fast(m, alpha=alpha)
    m.r = SCHED
    m.to(device).eval()
    return m

METRICS = ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy']
_, test_ds, _ = utils.prepare_TUAB_dataset('/home/heat/TUH/TUAB/v3.0.1/edf/processed')
loader = torch.utils.data.DataLoader(
    test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
n_samples = len(test_ds)
n_tok     = n_rem(231, SCHED)

print(f'\n  TUAB  |  BS=128  |  스케줄: {SCHED}  (잔여 {n_tok}토큰)')
print(f'\n  {"설정":<36}  {"PR-AUC":>7}  {"ROC-AUC":>7}  {"Acc":>6}  {"BalAcc":>6}  {"throughput":>11}')
print('  ' + '─'*80)

# 기준
m = create_model('labram_base_patch200_200', pretrained=False, num_classes=1,
                 use_abs_pos_emb=True, qkv_bias=False,
                 use_rel_pos_bias=False, init_values=0.1)
ckpt  = torch.load('./checkpoints/finetune_tuab_base/checkpoint-best.pth',
                   map_location='cpu', weights_only=False)
state = ckpt.get('model', ckpt)
for k in list(state.keys()):
    if 'relative_position_index' in k: state.pop(k)
utils.load_state_dict(m, state, prefix='')
m.to(device).eval()

all_out, all_tgt, bt = [], [], []
with torch.no_grad(), torch.amp.autocast('cuda'):
    for i, (eeg, _) in enumerate(loader):
        if i >= 10: break
        eeg = eeg.float().to(device)/100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
        m(eeg, input_chans=input_chans)
torch.cuda.synchronize()

with torch.no_grad():
    for eeg, tgt in loader:
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        eeg = eeg.float().to(device, non_blocking=True)/100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
        with torch.amp.autocast('cuda'):
            out = m(eeg, input_chans=input_chans)
        ev_e.record(); torch.cuda.synchronize()
        bt.append(ev_s.elapsed_time(ev_e))
        all_out.append(torch.sigmoid(out).cpu())
        all_tgt.append(tgt.float().unsqueeze(-1))

outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
res  = utils.get_metrics(outs, tgts, METRICS, is_binary=True)
tp   = 1000.0/(np.array(bt).sum()/n_samples)
print(f'  {"기준 (r=0)":<36}  {res["pr_auc"]:7.4f}  {res["roc_auc"]:7.4f}  '
      f'{res["accuracy"]:6.4f}  {res["balanced_accuracy"]:6.4f}  {tp:>11,.0f}')
del m; torch.cuda.empty_cache()

# Spectral α=0.3 [0×2→8×10]
for alpha in [0.5, 0.3]:
    model = load_model(alpha)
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
            all_out.append(torch.sigmoid(out).cpu())
            all_tgt.append(tgt.float().unsqueeze(-1))

    outs = torch.cat(all_out).numpy(); tgts = torch.cat(all_tgt).numpy()
    res  = utils.get_metrics(outs, tgts, METRICS, is_binary=True)
    tp   = 1000.0/(np.array(bt).sum()/n_samples)
    label = f'Spectral Fast [0×2→8×10] α={alpha}'
    print(f'  {label:<36}  {res["pr_auc"]:7.4f}  {res["roc_auc"]:7.4f}  '
          f'{res["accuracy"]:6.4f}  {res["balanced_accuracy"]:6.4f}  {tp:>11,.0f}')
    del model; torch.cuda.empty_cache()
