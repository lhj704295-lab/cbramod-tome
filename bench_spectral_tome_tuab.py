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
METRICS  = ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy']
SCHED_046 = [0,0,0,0, 4,4,4,4, 6,6,6,6]
SCHED_048 = [0,0,0,0, 4,4,4,4, 8,8,8,8]

def load_model(patch_fn=None, schedule=None, r=8, alpha=0.5):
    m = create_model('labram_base_patch200_200', pretrained=False, num_classes=1,
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load('./checkpoints/finetune_tuab_base/checkpoint-best.pth',
                       map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k: state.pop(k)
    utils.load_state_dict(m, state, prefix='')
    if patch_fn == 'fast':
        apply_patch_fast(m)
    elif patch_fn == 'spectral':
        apply_patch_spectral_fast(m, alpha=alpha)
    if patch_fn is not None:
        m.r = schedule if schedule is not None else r
    m.to(device).eval()
    return m

_, test_ds, _ = utils.prepare_TUAB_dataset(
    '/home/heat/TUH/TUAB/v3.0.1/edf/processed')
loader = torch.utils.data.DataLoader(
    test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
n_samples = len(test_ds)

configs = [
    ('기준',                                 None,       None,      0,  0.0),
    ('Fast ToMe r=8 [균등]',                'fast',     None,      8,  0.0),
    ('Fast ToMe [0x4→4x4→6x4]',            'fast',     SCHED_046, 0,  0.0),
    ('Fast ToMe [0x4→4x4→8x4]',            'fast',     SCHED_048, 0,  0.0),
    ('Spectral Fast r=8 α=0.7',            'spectral', None,      8,  0.7),
    ('Spectral Fast r=8 α=0.5',            'spectral', None,      8,  0.5),
    ('Spectral Fast r=8 α=0.3',            'spectral', None,      8,  0.3),
    ('Spectral Fast [0x4→4x4→6x4] α=0.5', 'spectral', SCHED_046, 0,  0.5),
    ('Spectral Fast [0x4→4x4→6x4] α=0.3', 'spectral', SCHED_046, 0,  0.3),
    ('Spectral Fast [0x4→4x4→8x4] α=0.5', 'spectral', SCHED_048, 0,  0.5),
    ('Spectral Fast [0x4→4x4→8x4] α=0.3', 'spectral', SCHED_048, 0,  0.3),
]

print('\n  TUAB  |  BS=128  |  36,945 samples\n')
print('  {:<42}  {:>7}  {:>7}  {:>6}  {:>6}  {:>11}  {:>7}'.format(
    '설정', 'PR-AUC', 'ROC-AUC', 'Acc', 'BalAcc', 'throughput', 'vs기준'))
print('  ' + '─' * 98)
base_tp = None

for label, pfn, sched, r, alpha in configs:
    model = load_model(pfn, sched, r, alpha)
    torch.cuda.synchronize()

    with torch.no_grad(), torch.amp.autocast('cuda'):
        for i, (eeg, _) in enumerate(loader):
            if i >= 10: break
            eeg = eeg.float().to(device) / 100
            eeg = rearrange(eeg, 'B N (A T) -> B N A T', T=200)
            model(eeg, input_chans=input_chans)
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
            out = torch.sigmoid(out).cpu()
            tgt = tgt.float().unsqueeze(-1)
            all_out.append(out); all_tgt.append(tgt)

    outs = torch.cat(all_out).numpy()
    tgts = torch.cat(all_tgt).numpy()
    m    = utils.get_metrics(outs, tgts, METRICS, is_binary=True)
    tp   = 1000.0 / (np.array(bt).sum() / n_samples)
    if base_tp is None: base_tp = tp
    vs   = 'x{:.2f}'.format(tp / base_tp)
    print('  {:<42}  {:7.4f}  {:7.4f}  {:6.4f}  {:6.4f}  {:11,.0f}  {:>7}'.format(
        label, m['pr_auc'], m['roc_auc'],
        m['accuracy'], m['balanced_accuracy'], tp, vs))
    del model; torch.cuda.empty_cache()
