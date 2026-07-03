"""
CBraMod4 Inference Benchmark

Measures:
  - BS=1  latency   : mean ± std (ms)
  - BS=64 throughput: samples/sec
  - Peak GPU memory : GB

Usage:
  python benchmark_inference.py --exp_dir checkpoints/p1_tuev_bipartite_r3_last6
  python benchmark_inference.py --exp_dir checkpoints/p2_tuev_spatial --cuda 0

The script reads experiment_config.json from exp_dir to reconstruct the model,
then finds the saved .pth checkpoint automatically.
"""

import sys
import os
import json
import argparse
import glob
import time

import torch
import numpy as np

_CBRAMOD4_ROOT = os.path.dirname(os.path.abspath(__file__))
_CBRAMOD2_ROOT = '/home/heat/CBraMod2'
if _CBRAMOD2_ROOT not in sys.path:
    sys.path.insert(0, _CBRAMOD2_ROOT)
if _CBRAMOD4_ROOT not in sys.path:
    sys.path.insert(0, _CBRAMOD4_ROOT)

from cbramod4_spatial_tome import CBraModSpatialToMe


# ── 더미 param 객체 (CBraModSpatialToMe.__init__ 호환) ──────────────────────

class _FakeParam:
    def __init__(self, cuda, num_of_classes, foundation_dir):
        self.cuda = cuda
        self.num_of_classes = num_of_classes
        self.foundation_dir = foundation_dir
        self.use_pretrained_weights = True
        self.classifier = 'avgpooling_patch_reps'


# ── 모델 로드 ─────────────────────────────────────────────────────────────────

def load_model(exp_dir, cuda):
    cfg_path = os.path.join(exp_dir, 'experiment_config.json')
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"experiment_config.json not found in {exp_dir}")

    with open(cfg_path) as f:
        cfg = json.load(f)

    # 저장된 .pth 파일 자동 탐색
    pth_files = glob.glob(os.path.join(exp_dir, '*.pth'))
    if not pth_files:
        raise FileNotFoundError(f"No .pth checkpoint found in {exp_dir}")
    if len(pth_files) > 1:
        print(f"[Warn] Multiple .pth files found, using: {pth_files[0]}")
    ckpt_path = pth_files[0]

    num_classes = cfg.get('num_of_classes', 6)
    method = cfg.get('merge_method', 'none')
    schedule = cfg.get('merge_schedule', [0] * 12)
    alpha = cfg.get('spatial_alpha') or 0.3
    sp_cfg = cfg.get('spatial_prior_config')

    if sp_cfg is None and method == 'spatial_importance':
        sp_cfg = os.path.join(_CBRAMOD4_ROOT, 'configs', 'tcp_spatial_prior.json')

    param = _FakeParam(
        cuda=cuda,
        num_of_classes=num_classes,
        foundation_dir=ckpt_path,   # __init__에서 로드됨
    )

    model = CBraModSpatialToMe(
        param=param,
        merge_schedule=schedule,
        method=method,
        alpha=alpha,
        spatial_prior_config=sp_cfg,
    )
    model.cuda(cuda).eval()
    return model, cfg


# ── 벤치마크 ──────────────────────────────────────────────────────────────────

def benchmark(model, cuda, n_patches, warmup=50, measure=200):
    """
    Args:
        n_patches : int  N  (time patches per sample, e.g. 10 for TUEV)
    """
    device = torch.device(f'cuda:{cuda}')
    C = 16

    # ── BS=1 latency ─────────────────────────────────────────────────────────
    x1 = torch.randn(1, C, n_patches, 200, device=device)

    # warm-up
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x1)
    torch.cuda.synchronize(device)

    # measure
    latencies = []
    with torch.no_grad():
        for _ in range(measure):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(x1)
            torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - t0) * 1000)  # ms

    lat_mean = float(np.mean(latencies))
    lat_std  = float(np.std(latencies))

    # ── BS=64 throughput ─────────────────────────────────────────────────────
    BS = 64
    x64 = torch.randn(BS, C, n_patches, 200, device=device)

    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x64)
    torch.cuda.synchronize(device)

    times_64 = []
    with torch.no_grad():
        for _ in range(measure):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(x64)
            torch.cuda.synchronize(device)
            times_64.append(time.perf_counter() - t0)

    peak_gb  = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    avg_sec  = float(np.mean(times_64))
    throughput = BS / avg_sec  # samples/sec

    return lat_mean, lat_std, throughput, peak_gb


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='CBraMod4 Inference Benchmark')
    parser.add_argument('--exp_dir',    type=str, required=True,
                        help='Checkpoint directory containing experiment_config.json and .pth')
    parser.add_argument('--cuda',       type=int, default=0)
    parser.add_argument('--n_patches',  type=int, default=10,
                        help='Time patches per sample (N). TUEV/TUAB: 10 for 10s@200Hz/200samp-patch')
    parser.add_argument('--warmup',     type=int, default=50)
    parser.add_argument('--measure',    type=int, default=200)
    args = parser.parse_args()

    import platform
    print(f'[Env] Python  : {platform.python_version()}')
    print(f'[Env] PyTorch : {torch.__version__}')
    print(f'[Env] CUDA    : {torch.version.cuda}')
    print(f'[Env] GPU     : {torch.cuda.get_device_name(args.cuda)}')

    print(f'\nLoading model from: {args.exp_dir}')
    model, cfg = load_model(args.exp_dir, args.cuda)

    print(f'  method         : {cfg.get("merge_method")}')
    print(f'  merge_schedule : {cfg.get("merge_schedule")}')
    print(f'  C_initial      : {cfg.get("C_initial")} -> C_final: {cfg.get("C_final")}')
    print(f'  actual_ratio   : {cfg.get("actual_reduction_ratio")}')
    print(f'  n_patches      : {args.n_patches}')
    print(f'  warmup/measure : {args.warmup}/{args.measure} runs')

    torch.cuda.set_device(args.cuda)

    lat_mean, lat_std, throughput, peak_gb = benchmark(
        model, args.cuda, args.n_patches,
        warmup=args.warmup, measure=args.measure,
    )

    print('\n[Benchmark Results]')
    print(f'  BS=1  latency    : {lat_mean:.2f} ± {lat_std:.2f} ms')
    print(f'  BS=64 throughput : {throughput:.1f} samples/sec')
    print(f'  Peak GPU memory  : {peak_gb:.3f} GB  (measured during BS=64 runs)')


if __name__ == '__main__':
    main()
