import sys, time
import torch
import torch.backends.cudnn as cudnn
sys.path.insert(0, '.')
sys.path.insert(0, './ToMe')
import utils, modeling_finetune
from timm.models import create_model
from tome.patch.labram import apply_patch_spatial_fast

cudnn.benchmark = True
device = torch.device('cuda:0')

CH_NAMES_RAW = [
    'EEG FP1-REF','EEG FP2-REF','EEG F3-REF','EEG F4-REF',
    'EEG C3-REF','EEG C4-REF','EEG P3-REF','EEG P4-REF',
    'EEG O1-REF','EEG O2-REF','EEG F7-REF','EEG F8-REF',
    'EEG T3-REF','EEG T4-REF','EEG T5-REF','EEG T6-REF',
    'EEG A1-REF','EEG A2-REF','EEG FZ-REF','EEG CZ-REF',
    'EEG PZ-REF','EEG T1-REF','EEG T2-REF',
]
CH_NAMES = [n.split(' ')[-1].split('-')[0] for n in CH_NAMES_RAW]
input_chans = utils.get_input_chans(CH_NAMES)

def build_model(nb_classes, ckpt_path):
    model = create_model('labram_base_patch200_200', pretrained=False,
        num_classes=nb_classes, drop_rate=0.0, drop_path_rate=0.1,
        attn_drop_rate=0.0, drop_block_rate=None, use_mean_pooling=True,
        init_scale=0.001, use_rel_pos_bias=False, use_abs_pos_emb=True,
        init_values=0.1, qkv_bias=False)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    for k in list(state.keys()):
        if 'relative_position_index' in k:
            state.pop(k)
    utils.load_state_dict(model, state, prefix='')
    return model.to(device).eval()

def measure(model, dummy, warmup=20, runs=200):
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for _ in range(warmup):
                model(dummy, input_chans=input_chans)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast('cuda'):
            for _ in range(runs):
                model(dummy, input_chans=input_chans)
        torch.cuda.synchronize()
    return dummy.shape[0] * runs / (time.perf_counter() - t0)

CONFIGS = [
    ('Baseline',            'TUEV', 6, 'repro_tuev_base',              None),
    ('ToMe r=4',            'TUEV', 6, 'repro_tuev_tome_r4',           '4,4,4,4,4,4,4,4,4,4,4,4'),
    ('Spatial [0x2->6x10]', 'TUEV', 6, 'repro_tuev_spatial_tome',      '0,0,6,6,6,6,6,6,6,6,6,6'),
    ('Spatial [0x6->8x6]',  'TUEV', 6, 'repro_tuev_spatial_tome_0686', '0,0,0,0,0,0,8,8,8,8,8,8'),
    ('Baseline',            'TUAB', 1, 'repro_tuab_base',              None),
    ('ToMe r=4',            'TUAB', 1, 'repro_tuab_tome_r4',           '4,4,4,4,4,4,4,4,4,4,4,4'),
    ('Spatial [8x12]',      'TUAB', 1, 'repro_tuab_spatial_tome',      '8,8,8,8,8,8,8,8,8,8,8,8'),
    ('Spatial [0x6->8x6]',  'TUAB', 1, 'repro_tuab_spatial_tome_0686', '0,0,0,0,0,0,8,8,8,8,8,8'),
]

BS = 64
dummy_tuev = torch.randn(BS, 23, 5, 200).to(device)
dummy_tuab = torch.randn(BS, 23, 10, 200).to(device)

for name, ds, nb_cls, tag, sched_str in CONFIGS:
    model = build_model(nb_cls, f'./checkpoints/{tag}/checkpoint-best.pth')
    if sched_str:
        from tome.patch.labram import _LABRAM_CH_ORDER
        apply_patch_spatial_fast(model, ch_names=_LABRAM_CH_ORDER, alpha=0.3)
        model.r = [int(x) for x in sched_str.split(',')]
    dummy = dummy_tuev if ds == 'TUEV' else dummy_tuab
    tput = measure(model, dummy)
    print(f'RESULT|{ds}|{name}|{int(tput)}')
    del model
    torch.cuda.empty_cache()
