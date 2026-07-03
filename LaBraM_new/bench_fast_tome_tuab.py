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
CKPT    = './checkpoints/finetune_tuab_base/checkpoint-best.pth'
METRICS = ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy']

def load_model(patch_fn=None, r=0, schedule=None):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=1,
                     use_abs_pos_emb=True, qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if patch_fn is not None:
        patch_fn(m)
        m.r = schedule if schedule is not None else r
    m.to(device).eval()
    return m

_, test_ds, _ = utils.prepare_TUAB_dataset('/home/heat/TUH/TUAB/v3.0.1/edf/processed')
loader = torch.utils.data.DataLoader(
    test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
n_samples = len(test_ds)

# TUAB: 초기 토큰 231 = cls(1) + 23채널 × 10윈도우
# 커스텀 스케줄 (TUEV와 동일 패턴)
SCHED_046 = [0,0,0,0, 4,4,4,4, 6,6,6,6]
SCHED_048 = [0,0,0,0, 4,4,4,4, 8,8,8,8]
SCHED_068 = [0,0,0,0, 0,0,0,0, 8,8,8,8]  # 더 보수적: 후반 4블록만 병합

def compact(s):
    gs, cv, cc = [], s[0], 1
    for v in s[1:]:
        if v == cv: cc += 1
        else: gs.append(f'{cv}x{cc}'); cv, cc = v, 1
    gs.append(f'{cv}x{cc}')
    return '→'.join(gs)

configs = [
    ('기준 (ToMe 없음)',                 None,             0,    None),
    ('표준 ToMe r=8  [균등]',            apply_patch,      8,    None),
    ('Fast ToMe r=8  [균등]',           apply_patch_fast, 8,    None),
    ('Fast ToMe [0x4→4x4→6x4]',        apply_patch_fast, None, SCHED_046),
    ('Fast ToMe [0x4→4x4→8x4]',        apply_patch_fast, None, SCHED_048),
    ('Fast ToMe [0x8→8x4 후반만]',      apply_patch_fast, None, SCHED_068),
]

print('\n  TUAB 이상 감지 (binary)  |  batch_size=128  |  36,945 samples')
print('\n  {:<36}  {:>6}  {:>7}  {:>6}  {:>6}  {:>12}  {:>8}  {:>10}'.format(
    '설정', 'PR-AUC', 'ROC-AUC', 'Acc', 'BalAcc', 'throughput', 'vs기준', 'peak_MB'))
print('  ' + '─'*102)
base_tp = None

for label, patch_fn, r, schedule in configs:
    model = load_model(patch_fn, r, schedule)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    # 워밍업 10배치
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for i, (eeg, _) in enumerate(loader):
            if i >= 10: break
            eeg = eeg.float().to(device) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            model(eeg, input_chans=input_chans)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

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
            out = torch.sigmoid(out).cpu()
            tgt = tgt.float().unsqueeze(-1)
            all_out.append(out); all_tgt.append(tgt)

    outs  = torch.cat(all_out).numpy()
    tgts  = torch.cat(all_tgt).numpy()
    m     = utils.get_metrics(outs, tgts, METRICS, is_binary=True)
    tp    = 1000.0 / (np.array(bt).sum() / n_samples)
    peak  = torch.cuda.max_memory_allocated(device) / 1024**2
    if base_tp is None: base_tp = tp
    vs    = 'x{:.2f}'.format(tp / base_tp)
    sched_str = compact(schedule) if schedule else ('균등 r=8' if r==8 else '—')
    print('  {:<36}  {:6.4f}  {:7.4f}  {:6.4f}  {:6.4f}  {:12,.0f}  {:>8}  {:>8.1f} MB'.format(
        label, m['pr_auc'], m['roc_auc'], m['accuracy'], m['balanced_accuracy'],
        tp, vs, peak))
    del model; torch.cuda.empty_cache()
