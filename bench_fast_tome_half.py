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

# 초기 4블록 0, 나머지 8블록 균등 스케줄
SCHED_4_4  = [0,0,0,0, 4,4,4,4,4,4,4,4]   # 후반 8블록 r=4
SCHED_4_6  = [0,0,0,0, 6,6,6,6,6,6,6,6]   # 후반 8블록 r=6
SCHED_4_8  = [0,0,0,0, 8,8,8,8,8,8,8,8]   # 후반 8블록 r=8

def compact(s):
    gs, cv, cc = [], s[0], 1
    for v in s[1:]:
        if v == cv: cc += 1
        else: gs.append(f'{cv}×{cc}'); cv, cc = v, 1
    gs.append(f'{cv}×{cc}')
    return '→'.join(gs)

def compute_remaining(n, schedule):
    for r_i in schedule:
        n -= min(r_i, (n-1)//2)
    return n

def run_dataset(dataset_name):
    if dataset_name == 'TUEV':
        ckpt    = './checkpoints/finetune_tuev_base/checkpoint-best.pth'
        metrics_list = ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted']
        is_bin  = False
        nb_cls  = 6
        n_init  = 116
        _, test_ds, _ = utils.prepare_TUEV_dataset('/home/heat/TUH/TUEV/v2.0.1/edf/processed')
    else:
        ckpt    = './checkpoints/finetune_tuab_base/checkpoint-best.pth'
        metrics_list = ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy']
        is_bin  = True
        nb_cls  = 1
        n_init  = 231
        _, test_ds, _ = utils.prepare_TUAB_dataset('/home/heat/TUH/TUAB/v3.0.1/edf/processed')

    loader   = torch.utils.data.DataLoader(
        test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    def load_model(patch_fn=None, schedule=None, r=0):
        m = create_model('labram_base_patch200_200', pretrained=False, num_classes=nb_cls,
                         use_abs_pos_emb=True, qkv_bias=False, use_rel_pos_bias=False, init_values=0.1)
        ckpt_d = torch.load(ckpt, map_location='cpu', weights_only=False)
        state  = ckpt_d.get('model', ckpt_d)
        for k in list(state.keys()):
            if 'relative_position_index' in k: state.pop(k)
        utils.load_state_dict(m, state, prefix='')
        if patch_fn is not None:
            patch_fn(m)
            m.r = schedule if schedule is not None else r
        m.to(device).eval()
        return m

    configs = [
        ('기준',                           None,             None, 0),
        ('표준 ToMe r=8 [균등]',            apply_patch,      None, 8),
        ('Fast ToMe r=8 [균등]',           apply_patch_fast, None, 8),
        ('Fast ToMe [0×4→4×8]',           apply_patch_fast, SCHED_4_4, 0),
        ('Fast ToMe [0×4→6×8]',           apply_patch_fast, SCHED_4_6, 0),
        ('Fast ToMe [0×4→8×8]',           apply_patch_fast, SCHED_4_8, 0),
    ]

    label_ds = 'TUEV 이벤트 분류 (6-class)' if dataset_name == 'TUEV' else 'TUAB 이상 감지 (binary)'
    print(f'\n  ■ {label_ds}  |  BS=128  |  {n_samples:,} samples')
    print(f'\n  {"설정":<34}  {"잔여토큰":>6}  ' +
          '  '.join(f'{m:>7}' for m in metrics_list) +
          f'  {"throughput":>11}  {"vs기준":>7}  {"peak_MB":>8}')
    print('  ' + '─' * (34 + 6 + len(metrics_list)*10 + 30))

    base_tp = None
    for label, patch_fn, schedule, r in configs:
        model = load_model(patch_fn, schedule, r)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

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
                if is_bin:
                    out = torch.sigmoid(out).cpu()
                    tgt = tgt.float().unsqueeze(-1)
                else:
                    out = out.cpu()
                all_out.append(out); all_tgt.append(tgt)

        outs = torch.cat(all_out).numpy()
        tgts = torch.cat(all_tgt).numpy()
        m    = utils.get_metrics(outs, tgts, metrics_list, is_binary=is_bin)
        tp   = 1000.0 / (np.array(bt).sum() / n_samples)
        peak = torch.cuda.max_memory_allocated(device) / 1024**2
        if base_tp is None: base_tp = tp
        vs   = f'×{tp/base_tp:.2f}'

        sched = schedule if schedule is not None else ([r]*12 if r else [0]*12)
        n_rem = compute_remaining(n_init, sched)

        metric_vals = '  '.join(f'{m[k]:7.4f}' for k in metrics_list)
        print(f'  {label:<34}  {n_rem:>6}  {metric_vals}  {tp:>11,.0f}  {vs:>7}  {peak:>7.1f} MB')
        del model; torch.cuda.empty_cache()

run_dataset('TUEV')
run_dataset('TUAB')
