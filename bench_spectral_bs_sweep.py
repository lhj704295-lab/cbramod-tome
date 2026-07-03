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

SCHED_046 = [0,0,0,0, 4,4,4,4, 6,6,6,6]
SCHED_048 = [0,0,0,0, 4,4,4,4, 8,8,8,8]

DS_CFG = {
    'TUEV': {
        'nb_classes': 6,
        'is_binary':  False,
        'metrics':    ['accuracy', 'balanced_accuracy', 'cohen_kappa', 'f1_weighted'],
        'ckpt':       './checkpoints/finetune_tuev_base/checkpoint-best.pth',
        'prepare':    'prepare_TUEV_dataset',
        'data':       '/home/heat/TUH/TUEV/v2.0.1/edf/processed',
        'configs': [
            ('기준',                               None,       None,      0,  0.0),
            ('Fast ToMe r=8 [균등]',              'fast',     None,      8,  0.0),
            ('Fast ToMe [0x4→4x4→6x4]',          'fast',     SCHED_046, 0,  0.0),
            ('Spectral Fast r=8 α=0.5',          'spectral', None,      8,  0.5),
            ('Spectral Fast r=8 α=0.3',          'spectral', None,      8,  0.3),
            ('Spectral Fast [0x4→4x4→6x4] α=0.5','spectral', SCHED_046, 0,  0.5),
            ('Spectral Fast [0x4→4x4→6x4] α=0.3','spectral', SCHED_046, 0,  0.3),
        ],
    },
    'TUAB': {
        'nb_classes': 1,
        'is_binary':  True,
        'metrics':    ['pr_auc', 'roc_auc', 'accuracy', 'balanced_accuracy'],
        'ckpt':       './checkpoints/finetune_tuab_base/checkpoint-best.pth',
        'prepare':    'prepare_TUAB_dataset',
        'data':       '/home/heat/TUH/TUAB/v3.0.1/edf/processed',
        'configs': [
            ('기준',                               None,       None,      0,  0.0),
            ('Fast ToMe r=8 [균등]',              'fast',     None,      8,  0.0),
            ('Fast ToMe [0x4→4x4→8x4]',          'fast',     SCHED_048, 0,  0.0),
            ('Spectral Fast r=8 α=0.5',          'spectral', None,      8,  0.5),
            ('Spectral Fast r=8 α=0.3',          'spectral', None,      8,  0.3),
            ('Spectral Fast [0x4→4x4→8x4] α=0.5','spectral', SCHED_048, 0,  0.5),
            ('Spectral Fast [0x4→4x4→8x4] α=0.3','spectral', SCHED_048, 0,  0.3),
        ],
    },
}

def load_model(nb_classes, ckpt_path, patch_fn, schedule, r, alpha):
    m = create_model('labram_base_patch200_200', pretrained=False,
                     num_classes=nb_classes,
                     use_abs_pos_emb=True, qkv_bias=False,
                     use_rel_pos_bias=False, init_values=0.1)
    ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=False)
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

def run(ds_name, batch_size):
    cfg       = DS_CFG[ds_name]
    is_binary = cfg['is_binary']
    metrics   = cfg['metrics']

    prepare_fn = getattr(utils, cfg['prepare'])
    _, test_ds, _ = prepare_fn(cfg['data'])
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)
    n_samples = len(test_ds)

    print(f'\n  ■ {ds_name}  |  BS={batch_size}  |  {n_samples:,} samples')
    col_w = 7
    m_hdr = '  '.join(f'{m[:7]:>{col_w}}' for m in metrics)
    print(f'\n  {"설정":<42}  {m_hdr}  {"throughput":>11}  {"vs기준":>7}')
    print('  ' + '─' * (42 + col_w * len(metrics) + len(metrics)*2 + 22))

    base_tp = None
    for label, pfn, sched, r, alpha in cfg['configs']:
        model = load_model(cfg['nb_classes'], cfg['ckpt'], pfn, sched, r, alpha)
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
                if is_binary:
                    out = torch.sigmoid(out).cpu()
                    tgt = tgt.float().unsqueeze(-1)
                else:
                    out = out.cpu()
                all_out.append(out); all_tgt.append(tgt)

        outs = torch.cat(all_out).numpy()
        tgts = torch.cat(all_tgt).numpy()
        m    = utils.get_metrics(outs, tgts, metrics, is_binary=is_binary)
        tp   = 1000.0 / (np.array(bt).sum() / n_samples)
        if base_tp is None: base_tp = tp
        vs   = 'x{:.2f}'.format(tp / base_tp)
        m_vals = '  '.join(f'{m[k]:>{col_w}.4f}' for k in metrics)
        print(f'  {label:<42}  {m_vals}  {tp:>11,.0f}  {vs:>7}')
        del model; torch.cuda.empty_cache()

for bs in [256, 512]:
    print(f'\n{"="*90}')
    print(f'  BATCH SIZE = {bs}')
    print(f'{"="*90}')
    for ds in ['TUEV', 'TUAB']:
        run(ds, bs)
