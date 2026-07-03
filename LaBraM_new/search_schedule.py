"""
Spatial Fast ToMe 레이어별 스케줄 탐색 스크립트 (TUEV)
"""
import sys, os, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ToMe'))

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from einops import rearrange
from timm.models import create_model
import utils, modeling_finetune  # noqa
from tome.patch.labram import apply_patch_spatial_fast, _LABRAM_CH_ORDER

device      = torch.device('cuda')
cudnn.benchmark = True
torch.manual_seed(0); np.random.seed(0)

CH_NAMES    = [n.split(' ')[-1].split('-')[0] for n in [
    'EEG FP1-REF','EEG FP2-REF','EEG F3-REF','EEG F4-REF','EEG C3-REF','EEG C4-REF',
    'EEG P3-REF','EEG P4-REF','EEG O1-REF','EEG O2-REF','EEG F7-REF','EEG F8-REF',
    'EEG T3-REF','EEG T4-REF','EEG T5-REF','EEG T6-REF','EEG A1-REF','EEG A2-REF',
    'EEG FZ-REF','EEG CZ-REF','EEG PZ-REF','EEG T1-REF','EEG T2-REF']]
input_chans = utils.get_input_chans(CH_NAMES)
CKPT        = './checkpoints/finetune_tuev_base/checkpoint-best.pth'
METRICS     = ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted']
BS, ALPHA   = 256, 0.3
N_INIT      = 116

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

def load_model(sched):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=6,
                     use_abs_pos_emb=True, qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    apply_patch_spatial_fast(m, ch_names=_LABRAM_CH_ORDER, alpha=ALPHA)
    m.r = sched
    m.to(device).eval()
    return m

_, test_ds, _ = utils.prepare_TUEV_dataset('/home/heat/TUH/TUEV/v2.0.1/edf/processed')
loader   = torch.utils.data.DataLoader(test_ds, batch_size=BS, shuffle=False,
                                        num_workers=4, pin_memory=True)
n_samples = len(test_ds)

@torch.no_grad()
def evaluate(model):
    for i, (eeg, _) in enumerate(loader):
        if i >= 10: break
        eeg = eeg.float().to(device)/100
        eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
        with torch.amp.autocast('cuda'): model(eeg, input_chans=input_chans)
    torch.cuda.synchronize()
    all_out, all_tgt, bt = [], [], []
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
    return res, tp

# ── 탐색 스케줄 생성 ──────────────────────────────────────────────────────────
schedules = []

# 2단계: 초기 N블록 보호(r=0) + 나머지 균등 r
for n_protect in range(0, 8):         # 0~7 블록 보호
    for r_active in [4, 5, 6, 7, 8]:
        sched = [0]*n_protect + [r_active]*(12-n_protect)
        schedules.append(sched)

# 3단계: 초기 N1 보호 + 중간 r1 + 후반 r2
for n1 in [0, 2, 4]:
    for n2 in [2, 4, 6]:
        if n1 + n2 > 12: continue
        n3 = 12 - n1 - n2
        for r1 in [4, 6]:
            for r2 in [6, 8]:
                if r2 < r1: continue
                sched = [0]*n1 + [r1]*n2 + [r2]*n3
                if sched not in schedules:
                    schedules.append(sched)

# 중복 제거 및 잔여 토큰 필터 (최소 10개 이상)
seen = set()
filtered = []
for s in schedules:
    key = tuple(s)
    if key not in seen and n_rem(N_INIT, s) >= 10:
        seen.add(key); filtered.append(s)
schedules = filtered

print(f'탐색 스케줄 수: {len(schedules)}  |  BS={BS}  |  α={ALPHA}')
print(f'\n  {"스케줄":<28}  {"잔여":>4}  {"Accuracy":>9}  {"Bal.Acc":>9}  '
      f'{"Cohen κ":>9}  {"F1":>9}  {"samp/s":>8}')
print('  ' + '─'*90)

results = []
for i, sched in enumerate(schedules):
    nr    = n_rem(N_INIT, sched)
    label = compact(sched)
    model = load_model(sched)
    res, tp = evaluate(model)
    results.append((res['accuracy'], res['balanced_accuracy'],
                    res['cohen_kappa'], res['f1_weighted'], tp, label, nr, sched))
    print(f'  {label:<28}  {nr:>4}  {res["accuracy"]:9.4f}  {res["balanced_accuracy"]:9.4f}  '
          f'{res["cohen_kappa"]:9.4f}  {res["f1_weighted"]:9.4f}  {tp:8,.0f}',
          flush=True)
    del model; torch.cuda.empty_cache()

# ── 정렬 출력 ─────────────────────────────────────────────────────────────────
print(f'\n{"="*92}')
print('  TOP 10 — Accuracy 기준')
print('="*92')
for row in sorted(results, key=lambda x: -x[0])[:10]:
    acc, bal, kap, f1, tp, lbl, nr, _ = row
    print(f'  {lbl:<28}  {nr:>4}  {acc:9.4f}  {bal:9.4f}  {kap:9.4f}  {f1:9.4f}  {tp:8,.0f}')

print(f'\n{"="*92}')
print('  TOP 10 — Balanced Accuracy 기준')
print('="*92')
for row in sorted(results, key=lambda x: -x[1])[:10]:
    acc, bal, kap, f1, tp, lbl, nr, _ = row
    print(f'  {lbl:<28}  {nr:>4}  {acc:9.4f}  {bal:9.4f}  {kap:9.4f}  {f1:9.4f}  {tp:8,.0f}')

print(f'\n{"="*92}')
print('  TOP 10 — Cohen κ 기준')
print('="*92')
for row in sorted(results, key=lambda x: -x[2])[:10]:
    acc, bal, kap, f1, tp, lbl, nr, _ = row
    print(f'  {lbl:<28}  {nr:>4}  {acc:9.4f}  {bal:9.4f}  {kap:9.4f}  {f1:9.4f}  {tp:8,.0f}')
