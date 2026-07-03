"""
CBraMod5 — Spatial Channel-axis Token Reduction (Merge + Prune)

Methods (matching §8.2 of brief):
  none            : baseline, no reduction
  bipartite_merge : Standard ToMe — bipartite soft matching + size-weighted merge  (C2)
  importance_prune: Fast Prune    — attention-received importance + topk + gather  (C3)
  spatial_prune   : Spatial Fast Prune — importance + TCP spatial prior + topk     (C4)

Architecture (CBraMod):
  [B, C, N, D]  C=16, N=time patches, D=200
  Criss-Cross Attention: Spatial on [B*N, C, D/2], Temporal on [B*C, N, D/2]

Reduction position (§4 of brief):
  norm1 → Criss-Cross Attention → attention residual → Token Reduction → norm2 → FFN

Pooling (§5 of brief):
  bipartite_merge : size_ch-weighted pooling
  others          : feats.mean(dim=(1,2))

References:
  CBraMod2/models/criss_cross_transformer.py  (layer structure)
  CBraMod4/cbramod4_spatial_tome.py           (merge logic, §3-§4 reused)
"""

import sys
import os
import json
import math
import copy
import argparse
import random
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CBRAMOD2_ROOT = '/home/heat/CBraMod2'
if _CBRAMOD2_ROOT not in sys.path:
    sys.path.insert(0, _CBRAMOD2_ROOT)

from models.cbramod import CBraMod
from finetune_trainer import Trainer
from datasets.tuev_dataset import LoadDataset as TuevLoader
from datasets.tuab_dataset import LoadDataset as TuabLoader


# ══════════════════════════════════════════════════════════════════════════════
#  §1  Spatial prior  (reused from CBraMod4)
# ══════════════════════════════════════════════════════════════════════════════

TCP_BIPOLAR_CHANNELS = [
    'FP1-F7', 'F7-T3',  'T3-T5',  'T5-O1',
    'FP2-F8', 'F8-T4',  'T4-T6',  'T6-O2',
    'FP1-F3', 'F3-C3',  'C3-P3',  'P3-O1',
    'FP2-F4', 'F4-C4',  'C4-P4',  'P4-O2',
]


def _load_spatial_prior(config_path, device):
    with open(config_path) as f:
        cfg = json.load(f)
    neutral = cfg.get('neutral_prior', 0.5)
    scores_map = cfg.get('channel_scores', {})
    scores = [scores_map.get(ch, neutral) for ch in TCP_BIPOLAR_CHANNELS]
    t = torch.tensor(scores, dtype=torch.float32, device=device)
    if t.min().item() < 0.0 or t.max().item() > 1.0:
        raise ValueError(
            f"spatial_prior values must be in [0,1]; got min={t.min():.4f} max={t.max():.4f}")
    return t


# ══════════════════════════════════════════════════════════════════════════════
#  §2  Key extraction & attention importance  (reused from CBraMod4)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_spatial_keys(attn_s, xs_flat, B, N, C):
    """Extract head-averaged, time-averaged keys: [B, C, Dh]"""
    E = attn_s.embed_dim
    H = attn_s.num_heads
    Dh = E // H
    W = attn_s.in_proj_weight
    b_bias = attn_s.in_proj_bias
    W_k = W[E:2 * E, :]
    b_k = b_bias[E:2 * E]
    keys = F.linear(xs_flat, W_k, b_k)           # [B*N, C, E]
    keys = keys.view(B, N, C, H, Dh)
    return keys.mean(dim=(1, 3))                   # [B, C, Dh]


def _compute_attn_received(attn_s, xs_flat, B, N, C):
    """
    Forward spatial attention with need_weights=True.
    Returns (xs_out [B*N, C, E], attn_importance [B, C]) where
    importance = mean attention-received (diagonal excluded, min-max normalized).
    """
    xs_out, attn_w = attn_s(
        xs_flat, xs_flat, xs_flat,
        need_weights=True,
        average_attn_weights=False,
    )   # attn_w: [B*N, H, C, C]
    H = attn_s.num_heads

    with torch.no_grad():
        attn_4d = attn_w.view(B, N, H, C, C).float()

        # zero diagonal (exclude self-attention)
        eye = torch.eye(C, device=attn_4d.device, dtype=torch.bool)
        attn_4d = attn_4d.masked_fill(eye.view(1, 1, 1, C, C), 0.0)

        # received = sum over query dim / (C-1), then mean over head and time
        recv = attn_4d.sum(dim=-2) / max(C - 1, 1)   # [B, N, H, C_k]
        recv = recv.mean(dim=(1, 2))                   # [B, C]

        # min-max normalize per sample
        r_min = recv.min(dim=1, keepdim=True)[0]
        r_max = recv.max(dim=1, keepdim=True)[0]
        diff  = (r_max - r_min).clamp_min(1e-8)
        attn_importance = (recv - r_min) / diff

        # if max - min <= eps, set all to 0 (flat importance)
        flat_mask = (r_max - r_min) <= 1e-8
        attn_importance = attn_importance.masked_fill(flat_mask, 0.0)

    return xs_out, attn_importance


# ══════════════════════════════════════════════════════════════════════════════
#  §3  Token reduction functions
# ══════════════════════════════════════════════════════════════════════════════

def _bipartite_channel_merge(feats, size_ch, key_ch, r):
    """
    Standard ToMe: bipartite soft matching on channel axis.
    Source A = even indices, Dest B = odd indices.
    Size-weighted merge of top-r most similar (A,B) pairs into B.
    (Reused from CBraMod4 — no changes)
    """
    B, C, N, D = feats.shape
    r = min(r, C // 2)
    if r <= 0:
        return feats, size_ch

    with torch.no_grad():
        a_key = key_ch[:, ::2, :]
        b_key = key_ch[:, 1::2, :]
        a_norm = F.normalize(a_key, p=2, dim=-1)
        b_norm = F.normalize(b_key, p=2, dim=-1)
        scores = torch.bmm(a_norm, b_norm.transpose(1, 2))   # [B, n_a, n_b]
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)
        src_idx  = edge_idx[:, :r]
        unm_idx  = edge_idx[:, r:]
        dst_idx  = node_idx.gather(1, src_idx)

    feats_a = feats[:, ::2, :, :]
    feats_b = feats[:, 1::2, :, :]
    size_a  = size_ch[:, ::2]
    size_b  = size_ch[:, 1::2]

    src_f = feats_a.gather(1, src_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))
    unm_f = feats_a.gather(1, unm_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))
    src_s = size_a.gather(1, src_idx)
    unm_s = size_a.gather(1, unm_idx)

    dst_f_w = size_b.unsqueeze(-1).unsqueeze(-1) * feats_b
    dst_s_w = size_b.clone()
    dst_expand = dst_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D)
    dst_f_w.scatter_add_(1, dst_expand, src_s.unsqueeze(-1).unsqueeze(-1) * src_f)
    dst_s_w.scatter_add_(1, dst_idx, src_s)

    feats_b_merged = dst_f_w / dst_s_w.unsqueeze(-1).unsqueeze(-1).clamp_min(1e-8)
    feats_out = torch.cat([unm_f, feats_b_merged], dim=1)
    size_out  = torch.cat([unm_s, dst_s_w], dim=1)
    return feats_out, size_out


def _importance_channel_prune(feats, importance, r, spatial_prior=None, alpha=0.3):
    """
    Fast Prune / Spatial Fast Prune: top-(C-r) channels by importance score.

    Uses topk + sort + gather only.
    No merging, no size_ch, no scatter_add.

    Tie-break: small negative offset per index → lower channel index wins.
    Channel order: keep_pos sorted ascending to preserve original order.

    Args:
        feats         : [B, C, N, D]
        importance    : [B, C]  attention-received, min-max normalized [0,1]
        r             : channels to prune
        spatial_prior : [B, C] or None  (for spatial_prune)
        alpha         : attention weight in combined score

    Returns:
        feats_out  : [B, C-r, N, D]
        keep_pos   : [B, C-r]  positions in current tensor (ascending)
        prior_out  : [B, C-r] or None
    """
    B, C, N, D = feats.shape
    r = min(r, C - 1)
    if r <= 0:
        keep_pos = torch.arange(C, device=feats.device).unsqueeze(0).expand(B, -1).clone()
        return feats, keep_pos, spatial_prior

    keep_k = C - r

    with torch.no_grad():
        if spatial_prior is not None:
            score = alpha * importance + (1.0 - alpha) * spatial_prior
        else:
            score = importance.clone()

        # Deterministic tie-break: lower channel index wins on tie
        tie_break = torch.arange(C, device=score.device, dtype=score.dtype) * (-1e-6)
        score = score + tie_break

        # top-keep_k by score
        _, keep_pos = score.topk(keep_k, dim=1, largest=True, sorted=False)  # [B, keep_k]
        keep_pos = keep_pos.sort(dim=1).values   # ascending: preserve channel order

    # gather features
    kp_feat = keep_pos.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D)
    feats_out = feats.gather(1, kp_feat)          # [B, keep_k, N, D]

    # gather spatial prior
    prior_out = spatial_prior.gather(1, keep_pos) if spatial_prior is not None else None

    return feats_out, keep_pos, prior_out


# ══════════════════════════════════════════════════════════════════════════════
#  §4  Single-layer forward with token reduction
# ══════════════════════════════════════════════════════════════════════════════

def _forward_layer_with_reduction(layer, feats, size_ch, original_keep_idx,
                                   method, r, spatial_prior=None, alpha=0.3):
    """
    Forward one TransformerEncoderLayer with channel-axis token reduction inserted
    after the attention residual and before the FFN.

    Args:
        layer              : TransformerEncoderLayer
        feats              : [B, C, N, D]
        size_ch            : [B, C]  — used only by bipartite_merge
        original_keep_idx  : [B, C]  — tracks original channel IDs (for pruning)
        method             : 'none' | 'bipartite_merge' | 'importance_prune' | 'spatial_prune'
        r                  : int
        spatial_prior      : [B, C] or None
        alpha              : float

    Returns:
        feats, size_ch, original_keep_idx, spatial_prior
    """
    B, C, N, D = feats.shape
    half = D // 2

    # ── norm1 ──────────────────────────────────────────────────────────────────
    normed = layer.norm1(feats)
    xs = normed[:, :, :, :half]   # [B, C, N, D/2]
    xt = normed[:, :, :, half:]   # [B, C, N, D/2]

    # ── spatial attention ──────────────────────────────────────────────────────
    xs_flat = xs.transpose(1, 2).contiguous().view(B * N, C, half)

    need_importance = (r > 0) and (method in ('importance_prune', 'spatial_prune'))

    if need_importance:
        xs_out, attn_importance = _compute_attn_received(layer.self_attn_s, xs_flat, B, N, C)
    else:
        xs_out = layer.self_attn_s(xs_flat, xs_flat, xs_flat, need_weights=False)[0]
        attn_importance = None

    xs_out = xs_out.view(B, N, C, half).transpose(1, 2)   # [B, C, N, D/2]

    # ── temporal attention ─────────────────────────────────────────────────────
    xt_flat = xt.contiguous().view(B * C, N, half)
    xt_out  = layer.self_attn_t(xt_flat, xt_flat, xt_flat, need_weights=False)[0]
    xt_out  = xt_out.view(B, C, N, half)

    # ── combine + dropout + residual ──────────────────────────────────────────
    x_attn = torch.cat([xs_out, xt_out], dim=3)
    x_attn = layer.dropout1(x_attn)
    feats  = feats + x_attn   # attention residual done

    # ── token reduction ────────────────────────────────────────────────────────
    if r > 0 and method != 'none':

        if method == 'bipartite_merge':
            with torch.no_grad():
                key_ch = _extract_spatial_keys(layer.self_attn_s, xs_flat, B, N, C)
            feats, size_ch = _bipartite_channel_merge(feats, size_ch, key_ch, r)

        else:  # 'importance_prune' or 'spatial_prune'
            sp = spatial_prior if method == 'spatial_prune' else None
            feats, keep_pos, spatial_prior = _importance_channel_prune(
                feats, attn_importance, r, sp, alpha
            )
            original_keep_idx = original_keep_idx.gather(1, keep_pos)

    # ── norm2 + FFN + residual ─────────────────────────────────────────────────
    feats = feats + layer.dropout2(
        layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(feats)))))
    )

    return feats, size_ch, original_keep_idx, spatial_prior


# ══════════════════════════════════════════════════════════════════════════════
#  §5  Model
# ══════════════════════════════════════════════════════════════════════════════

class CBraModReduction(nn.Module):
    """
    CBraMod with channel-axis token reduction.

    B0 (none)            : no reduction
    C2 (bipartite_merge) : Standard ToMe merging
    C3 (importance_prune): Fast Prune
    C4 (spatial_prune)   : Spatial Fast Prune
    """

    def __init__(self, param, reduction_schedule, method='none', alpha=0.3,
                 spatial_prior_config=None):
        super().__init__()
        self.reduction_schedule = reduction_schedule
        self.method = method
        self.alpha  = alpha
        self._C_initial = 16

        # ── backbone ────────────────────────────────────────────────────────────
        self.backbone = CBraMod(
            in_dim=200, out_dim=200, d_model=200,
            dim_feedforward=800, seq_len=30, n_layer=12, nhead=8
        )
        if param.use_pretrained_weights:
            map_loc = torch.device(f'cuda:{param.cuda}')
            self.backbone.load_state_dict(
                torch.load(param.foundation_dir, map_location=map_loc)
            )
        self.backbone.proj_out = nn.Identity()

        # ── spatial prior buffer (file I/O only at init) ───────────────────────
        if method in ('spatial_prune',) and spatial_prior_config is not None:
            sp = _load_spatial_prior(spatial_prior_config, torch.device('cpu'))
            self.register_buffer('_spatial_prior_base', sp)
        else:
            self._spatial_prior_base = None

        # ── classification head ────────────────────────────────────────────────
        if param.num_of_classes > 1:
            self.head = nn.Linear(200, param.num_of_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(200, 1),
                nn.Flatten(0),
            )

    def _size_weighted_pool(self, feats, size_ch):
        """Size-weighted pooling over (C, N) — for bipartite_merge only."""
        B, C, N, D = feats.shape
        weight       = size_ch.unsqueeze(-1).unsqueeze(-1)
        weighted_sum = (feats * weight).sum(dim=(1, 2))
        total_weight = size_ch.sum(dim=1) * N
        return weighted_sum / total_weight.unsqueeze(-1).clamp_min(1e-8)

    def channel_count_trace(self):
        """Return C after each layer (length = 13)."""
        C = self._C_initial
        counts = [C]
        for r in self.reduction_schedule:
            C -= r
            counts.append(C)
        return counts

    def forward(self, x):
        device = x.device

        feats = self.backbone.patch_embedding(x)   # [B, C, N, D]
        B, C, N, D = feats.shape

        # ── initialize tracking state ──────────────────────────────────────────
        # size_ch: used only by bipartite_merge
        size_ch = torch.ones(B, C, device=device, dtype=feats.dtype)

        # original_keep_idx: used only by pruning methods
        original_keep_idx = torch.arange(C, device=device).unsqueeze(0).expand(B, -1).clone()

        # spatial_prior
        if self.method == 'spatial_prune':
            assert self._spatial_prior_base is not None, \
                "spatial_prior_config required for method='spatial_prune'"
            spatial_prior = self._spatial_prior_base.unsqueeze(0).expand(B, -1).clone()
        else:
            spatial_prior = None

        # ── layer-by-layer forward ─────────────────────────────────────────────
        for i, layer in enumerate(self.backbone.encoder.layers):
            r = self.reduction_schedule[i]
            feats, size_ch, original_keep_idx, spatial_prior = _forward_layer_with_reduction(
                layer, feats, size_ch, original_keep_idx,
                self.method, r, spatial_prior, self.alpha
            )

        if self.backbone.encoder.norm is not None:
            feats = self.backbone.encoder.norm(feats)

        # ── pooling (§5 of brief) ─────────────────────────────────────────────
        if self.method == 'bipartite_merge':
            pooled = self._size_weighted_pool(feats, size_ch)   # size-weighted
        else:
            pooled = feats.mean(dim=(1, 2))                      # simple mean

        return self.head(pooled)


# ══════════════════════════════════════════════════════════════════════════════
#  §6  Validation helpers
# ══════════════════════════════════════════════════════════════════════════════

def validate_reduction_config(C_initial, reduction_schedule, method):
    """
    Validate reduction schedule before training.
    Raises ValueError on constraint violation.
    Returns (R_total, C_final).
    """
    C = C_initial
    for i, r in enumerate(reduction_schedule):
        if r < 0:
            raise ValueError(f"Layer {i}: r={r} < 0")
        if r == 0:
            continue
        if method == 'bipartite_merge':
            max_r = C // 2
            if r > max_r:
                raise ValueError(
                    f"Layer {i}: r={r} > |A|={max_r} (bipartite: r <= floor(C/2))")
        else:  # prune methods
            if r > C - 1:
                raise ValueError(
                    f"Layer {i}: r={r} > C-1={C - 1} (prune: r <= C_current-1)")
        C -= r
        if C < 4:
            raise ValueError(
                f"Layer {i}: C_current after reduction = {C} < 4 (safety minimum)")
    return C_initial - C, C


# ══════════════════════════════════════════════════════════════════════════════
#  §7  Main
# ══════════════════════════════════════════════════════════════════════════════

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description='CBraMod5 Spatial Channel Reduction')

    # ── training ──────────────────────────────────────────────────────────────
    parser.add_argument('--seed',               type=int,   default=3407)
    parser.add_argument('--cuda',               type=int,   default=0)
    parser.add_argument('--epochs',             type=int,   default=50)
    parser.add_argument('--batch_size',         type=int,   default=64)
    parser.add_argument('--lr',                 type=float, default=1e-4)
    parser.add_argument('--weight_decay',       type=float, default=5e-2)
    parser.add_argument('--dropout',            type=float, default=0.1)
    parser.add_argument('--clip_value',         type=float, default=1.0)
    parser.add_argument('--label_smoothing',    type=float, default=0.1)
    parser.add_argument('--optimizer',          type=str,   default='AdamW')
    parser.add_argument('--num_workers',        type=int,   default=16)
    parser.add_argument('--warmup_epochs',      type=int,   default=0)
    parser.add_argument('--use_pretrained_weights',
                        type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument('--foundation_dir',     type=str,
                        default='pretrained_weights/pretrained_weights.pth')
    parser.add_argument('--frozen',
                        type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument('--multi_lr',
                        type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument('--classifier',         type=str,   default='avgpooling_patch_reps')

    # ── dataset ───────────────────────────────────────────────────────────────
    parser.add_argument('--downstream_dataset', type=str, required=True,
                        choices=['TUEV', 'TUAB'])
    parser.add_argument('--datasets_dir',       type=str, required=True)
    parser.add_argument('--num_of_classes',     type=int, required=True)
    parser.add_argument('--model_dir',          type=str, required=True)

    # ── reduction ─────────────────────────────────────────────────────────────
    parser.add_argument('--reduction_method',   type=str, default='none',
                        choices=['none', 'bipartite_merge', 'importance_prune', 'spatial_prune'])
    parser.add_argument('--reduction_schedule', type=str, default=None,
                        help='Per-layer reduction counts, comma-separated 12 values. '
                             'Example: "0,0,0,0,0,0,0,0,0,1,1,1"')
    parser.add_argument('--final_channel_reduction_ratio', type=float, default=None)
    parser.add_argument('--spatial_alpha',      type=float, default=0.3)
    parser.add_argument('--spatial_prior_config', type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             'configs', 'tcp_spatial_prior.json'))

    params = parser.parse_args()

    # ── basic validation ───────────────────────────────────────────────────────
    if not (0.0 <= params.spatial_alpha <= 1.0):
        parser.error(f'--spatial_alpha must be in [0,1], got {params.spatial_alpha}')

    # ── parse schedule ─────────────────────────────────────────────────────────
    if params.reduction_method == 'none':
        reduction_schedule = [0] * 12
    else:
        if params.reduction_schedule is None:
            parser.error('--reduction_schedule required when reduction_method != none')
        reduction_schedule = [int(x) for x in params.reduction_schedule.split(',')]
        if len(reduction_schedule) != 12:
            raise ValueError(f'reduction_schedule must have 12 values, got {len(reduction_schedule)}')

    # ── validate ───────────────────────────────────────────────────────────────
    C_initial = 16
    R_total, C_final = validate_reduction_config(C_initial, reduction_schedule, params.reduction_method)
    actual_ratio = 1.0 - C_final / C_initial

    if params.final_channel_reduction_ratio is not None:
        C_target = round(C_initial * (1.0 - params.final_channel_reduction_ratio))
        R_target = C_initial - C_target
        if R_total != R_target:
            raise ValueError(
                f'sum(reduction_schedule)={R_total} != R_total from ratio={R_target}')

    # ── environment info ───────────────────────────────────────────────────────
    print(f'[Env] Python  : {platform.python_version()}')
    print(f'[Env] PyTorch : {torch.__version__}')
    print(f'[Env] CUDA    : {torch.version.cuda}')
    print(f'[Env] GPU     : {torch.cuda.get_device_name(params.cuda)}')

    print(params)
    print(f'[Reduction] method    : {params.reduction_method}')
    print(f'[Reduction] schedule  : {reduction_schedule}')
    print(f'[Reduction] R_total   : {R_total}')
    print(f'[Reduction] C_initial : {C_initial}')
    print(f'[Reduction] C_final   : {C_final}')
    print(f'[Reduction] actual    : {actual_ratio:.4f}')
    if params.reduction_method == 'spatial_prune':
        print(f'[Reduction] alpha     : {params.spatial_alpha}')
    trace_str = ' '.join(f'L{i}:{r}' for i, r in enumerate(reduction_schedule) if r > 0)
    print(f'[Reduction] merges    : {trace_str if trace_str else "(none)"}')

    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    os.makedirs(params.model_dir, exist_ok=True)

    # ── save experiment config ─────────────────────────────────────────────────
    exp_config = {
        'reduction_method': params.reduction_method,
        'reduction_schedule': reduction_schedule,
        'R_total': R_total,
        'C_initial': C_initial,
        'C_final': C_final,
        'target_reduction_ratio': params.final_channel_reduction_ratio,
        'actual_reduction_ratio': round(actual_ratio, 4),
        'spatial_alpha': params.spatial_alpha if params.reduction_method == 'spatial_prune' else None,
        'spatial_prior_config': params.spatial_prior_config if params.reduction_method == 'spatial_prune' else None,
        'seed': params.seed,
        'epochs': params.epochs,
        'batch_size': params.batch_size,
        'lr': params.lr,
        'weight_decay': params.weight_decay,
        'downstream_dataset': params.downstream_dataset,
        'num_of_classes': params.num_of_classes,
    }
    with open(os.path.join(params.model_dir, 'experiment_config.json'), 'w') as f:
        json.dump(exp_config, f, indent=2)

    # ── model ──────────────────────────────────────────────────────────────────
    model = CBraModReduction(
        param=params,
        reduction_schedule=reduction_schedule,
        method=params.reduction_method,
        alpha=params.spatial_alpha,
        spatial_prior_config=params.spatial_prior_config,
    )

    counts = model.channel_count_trace()
    print(f'[Reduction] C trace   : {counts}')

    # ── data + train ───────────────────────────────────────────────────────────
    torch.cuda.reset_peak_memory_stats(params.cuda)
    t_start = time.time()

    if params.downstream_dataset == 'TUEV':
        loader = TuevLoader(params)
        data_loader = loader.get_data_loader()
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    else:
        loader = TuabLoader(params)
        data_loader = loader.get_data_loader()
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()

    elapsed_h = (time.time() - t_start) / 3600.0
    peak_gb   = torch.cuda.max_memory_allocated(params.cuda) / 1024 ** 3
    print(f'[Efficiency] Training time   : {elapsed_h:.2f}h')
    print(f'[Efficiency] Peak GPU memory : {peak_gb:.2f}GB')

    print('Done!!!!!')


if __name__ == '__main__':
    main()
