"""
CBraMod4 — Spatial (channel-axis) Token Merging

Three methods (matching LaBraM_New2 experiments):
  none              : baseline, no merging
  bipartite         : Standard ToMe — bipartite soft matching with size-weighted merge
  importance        : Fast Merge — attention-received importance + key cosine similarity
  spatial_importance: Spatial Fast Merge — attention + TCP montage prior + key cosine similarity

Architecture notes (CBraMod):
  Input to encoder: [B, C, N, D]  (C=16 channels, N=5/10 time patches, D=200)
  Criss-Cross Attention:
    - Spatial:  xs = feats[:,:,:,:D/2] → [B*N, C, D/2] → self_attn_s
    - Temporal: xt = feats[:,:,:,D/2:] → [B*C, N, D/2] → self_attn_t
  Merging position: after attention residual, before FFN (per §2.1 of brief)

References:
  - CBraMod2/models/cbramod.py  (backbone)
  - CBraMod2/models/criss_cross_transformer.py  (layer structure)
  - LaBraM_New2/ToMe/tome/patch/labram.py  (merge logic patterns)
"""

import sys
import os
import json
import math
import copy
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── CBraMod2 import ───────────────────────────────────────────────────────────
_CBRAMOD2_ROOT = '/home/heat/CBraMod2'
if _CBRAMOD2_ROOT not in sys.path:
    sys.path.insert(0, _CBRAMOD2_ROOT)

from models.cbramod import CBraMod
from finetune_trainer import Trainer
from finetune_evaluator import Evaluator
from datasets.tuev_dataset import LoadDataset as TuevLoader
from datasets.tuab_dataset import LoadDataset as TuabLoader


# ══════════════════════════════════════════════════════════════════════════════
#  §1  Spatial prior
# ══════════════════════════════════════════════════════════════════════════════

# 16 TCP bipolar channels in TUEV/TUAB order (from CBraMod2 preprocessing)
TCP_BIPOLAR_CHANNELS = [
    'FP1-F7', 'F7-T3',  'T3-T5',  'T5-O1',   # left lateral chain
    'FP2-F8', 'F8-T4',  'T4-T6',  'T6-O2',   # right lateral chain
    'FP1-F3', 'F3-C3',  'C3-P3',  'P3-O1',   # left parasagittal chain
    'FP2-F4', 'F4-C4',  'C4-P4',  'P4-O2',   # right parasagittal chain
]


def _load_spatial_prior(config_path, device):
    """
    Load TCP bipolar spatial prior from JSON config.
    Returns: Tensor [C_initial] with scores in [0.1, 1.0].
    Channels not in config get neutral_prior value.
    """
    with open(config_path) as f:
        cfg = json.load(f)
    neutral = cfg.get('neutral_prior', 0.5)
    scores_map = cfg.get('channel_scores', {})
    scores = [scores_map.get(ch, neutral) for ch in TCP_BIPOLAR_CHANNELS]
    t = torch.tensor(scores, dtype=torch.float32, device=device)
    if t.min().item() < 0.0 or t.max().item() > 1.0:
        raise ValueError(
            f"spatial_prior values must be in [0, 1]; got min={t.min():.4f} max={t.max():.4f}")
    return t


# ══════════════════════════════════════════════════════════════════════════════
#  §2  Key extraction & attention importance
# ══════════════════════════════════════════════════════════════════════════════

def _extract_spatial_keys(attn_s, xs_flat, B, N, C):
    """
    Extract spatial attention keys for cosine-similarity matching.

    Uses the key projection weight (W_k) directly — avoids a second forward pass.

    Args:
        attn_s  : nn.MultiheadAttention (batch_first=True)
                  embed_dim = D/2,  num_heads = nhead/2
        xs_flat : [B*N, C, E]   E = embed_dim = D/2
        B, N, C : int

    Returns:
        key_ch  : [B, C, Dh]   head-averaged keys, time-patch-averaged
    """
    E = attn_s.embed_dim
    H = attn_s.num_heads
    Dh = E // H

    W = attn_s.in_proj_weight          # [3E, E]
    b_bias = attn_s.in_proj_bias       # [3E]
    W_k = W[E:2 * E, :]               # [E, E]
    b_k = b_bias[E:2 * E]             # [E]

    # keys: [B*N, C, E]
    keys = F.linear(xs_flat, W_k, b_k)

    # reshape: [B, N, C, H, Dh] → average over N and H → [B, C, Dh]
    keys = keys.view(B, N, C, H, Dh)
    key_ch = keys.mean(dim=(1, 3))     # [B, C, Dh]
    return key_ch


def _compute_attn_received(attn_s, xs_flat, B, N, C):
    """
    Forward spatial attention with need_weights=True.
    Returns attention output and normalized channel importance.

    Args:
        attn_s  : nn.MultiheadAttention (batch_first=True)
        xs_flat : [B*N, C, E]
        B, N, C : int

    Returns:
        xs_out          : [B*N, C, E]   attention output (with grad)
        attn_importance : [B, C]         min-max normalized received importance
    """
    # need_weights=True with average_attn_weights=False → [B*N, H, C, C]
    xs_out, attn_w = attn_s(
        xs_flat, xs_flat, xs_flat,
        need_weights=True,
        average_attn_weights=False,
    )
    H = attn_s.num_heads

    with torch.no_grad():
        # [B*N, H, C, C] → [B, N, H, C_q, C_k]
        attn_4d = attn_w.view(B, N, H, C, C).float()

        # zero diagonal (exclude self-attention)
        eye = torch.eye(C, device=attn_4d.device, dtype=torch.bool)
        attn_4d = attn_4d.masked_fill(eye.view(1, 1, 1, C, C), 0.0)

        # received = average over query dim → [B, N, H, C_k]
        recv = attn_4d.mean(dim=-2)
        # average over head and time → [B, C]
        recv = recv.mean(dim=(1, 2))

        # min-max normalize per sample
        r_min = recv.min(dim=1, keepdim=True)[0]
        r_max = recv.max(dim=1, keepdim=True)[0]
        attn_importance = (recv - r_min) / (r_max - r_min + 1e-8)

    return xs_out, attn_importance


# ══════════════════════════════════════════════════════════════════════════════
#  §3  Merging functions
# ══════════════════════════════════════════════════════════════════════════════

def _bipartite_channel_merge(feats, size_ch, key_ch, r):
    """
    Standard ToMe bipartite soft matching on the channel axis.

    Source A = current_tokens[::2]   (even indices)
    Dest  B = current_tokens[1::2]   (odd indices)
    Top-r most-similar (A,B) pairs are merged into B using size-weighted average.

    Args:
        feats   : [B, C, N, D]
        size_ch : [B, C]
        key_ch  : [B, C, Dh]
        r       : channels to merge this layer

    Returns:
        feats   : [B, C-r, N, D]
        size_ch : [B, C-r]
    """
    B, C, N, D = feats.shape
    r = min(r, C // 2)
    if r <= 0:
        return feats, size_ch
    assert r <= (C // 2), f"r={r} > |A|={C // 2} (bipartite constraint)"

    with torch.no_grad():
        a_key = key_ch[:, ::2, :]    # [B, n_a, Dh]
        b_key = key_ch[:, 1::2, :]   # [B, n_b, Dh]

        a_norm = F.normalize(a_key, p=2, dim=-1)
        b_norm = F.normalize(b_key, p=2, dim=-1)
        scores = torch.bmm(a_norm, b_norm.transpose(1, 2))  # [B, n_a, n_b]

        # for each a_i: best b_j + similarity score
        node_max, node_idx = scores.max(dim=-1)   # [B, n_a]
        # top-r a-indices (most similar to some b) → merge them into b
        edge_idx = node_max.argsort(dim=-1, descending=True)  # [B, n_a]
        src_idx = edge_idx[:, :r]           # [B, r]  a-indices to merge
        unm_idx = edge_idx[:, r:]           # [B, n_a-r]
        dst_idx = node_idx.gather(1, src_idx)  # [B, r]  corresponding b-index

    feats_a = feats[:, ::2, :, :]    # [B, n_a, N, D]
    feats_b = feats[:, 1::2, :, :]   # [B, n_b, N, D]
    size_a  = size_ch[:, ::2]         # [B, n_a]
    size_b  = size_ch[:, 1::2]        # [B, n_b]

    src_f = feats_a.gather(1, src_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))  # [B, r, N, D]
    unm_f = feats_a.gather(1, unm_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))  # [B, n_a-r, N, D]
    src_s = size_a.gather(1, src_idx)   # [B, r]
    unm_s = size_a.gather(1, unm_idx)   # [B, n_a-r]

    # size-weighted merge into b: new_b = (size_b*feats_b + Σ size_src*feats_src) / new_size
    dst_f_w = size_b.unsqueeze(-1).unsqueeze(-1) * feats_b   # [B, n_b, N, D]
    dst_s_w = size_b.clone()                                  # [B, n_b]

    # scatter src into dst
    dst_expand = dst_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D)
    dst_f_w.scatter_add_(1, dst_expand, src_s.unsqueeze(-1).unsqueeze(-1) * src_f)
    dst_s_w.scatter_add_(1, dst_idx, src_s)

    feats_b_merged = dst_f_w / dst_s_w.unsqueeze(-1).unsqueeze(-1).clamp_min(1e-8)

    feats_out  = torch.cat([unm_f, feats_b_merged], dim=1)   # [B, C-r, N, D]
    size_out   = torch.cat([unm_s, dst_s_w], dim=1)           # [B, C-r]
    return feats_out, size_out


def _importance_channel_merge(feats, size_ch, key_ch, importance, r,
                               spatial_prior=None, alpha=0.3):
    """
    Importance-guided many-to-one merge (Fast Merge / Spatial Fast Merge).

    Top (C-r) channels by importance → anchors (kept).
    Bottom r channels → merge candidates (merged into nearest anchor by key cosine sim).

    Args:
        feats         : [B, C, N, D]
        size_ch       : [B, C]
        key_ch        : [B, C, Dh]
        importance    : [B, C]  attention-received importance (normalized [0,1])
        r             : channels to merge
        spatial_prior : [B, C] or None  — if given, combined with importance
        alpha         : weight of attention in combined score

    Returns:
        feats_out     : [B, C-r, N, D]
        size_out      : [B, C-r]
        prior_out     : [B, C-r] or None
    """
    B, C, N, D = feats.shape
    r = min(r, C - 1)
    if r <= 0:
        return feats, size_ch, spatial_prior
    assert r <= C - 1, f"r={r} >= C={C} (importance constraint)"

    with torch.no_grad():
        if spatial_prior is not None:
            # Spatial Fast Merge: combine attention + spatial prior
            # Both are already [0,1] normalized
            score = alpha * importance + (1.0 - alpha) * spatial_prior  # [B, C]
        else:
            score = importance  # [B, C]

        anchor_k = C - r
        # single argsort → guaranteed no overlap between anchor and merge sets
        order      = score.argsort(dim=1, descending=True, stable=True)  # [B, C]
        anchor_idx = order[:, :anchor_k]   # [B, anchor_k]  high score → kept
        merge_idx  = order[:, anchor_k:]   # [B, r]          low score → merged

        Dh = key_ch.shape[-1]
        key_anchor = key_ch.gather(1, anchor_idx.unsqueeze(-1).expand(-1, -1, Dh))  # [B, anchor_k, Dh]
        key_merge  = key_ch.gather(1, merge_idx.unsqueeze(-1).expand(-1, -1, Dh))   # [B, r, Dh]

        ka_n = F.normalize(key_anchor, p=2, dim=-1)
        km_n = F.normalize(key_merge,  p=2, dim=-1)
        sim  = torch.bmm(km_n, ka_n.transpose(1, 2))   # [B, r, anchor_k]
        dest_idx = sim.argmax(dim=-1)                    # [B, r]

    feats_anchor = feats.gather(1, anchor_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))  # [B, anchor_k, N, D]
    feats_merge  = feats.gather(1, merge_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D))   # [B, r, N, D]
    size_anchor  = size_ch.gather(1, anchor_idx)  # [B, anchor_k]
    size_merge   = size_ch.gather(1, merge_idx)   # [B, r]

    # size-weighted accumulate: anchor_weighted = size_anchor*feats_anchor + Σ size_merge*feats_merge
    anchor_w = size_anchor.unsqueeze(-1).unsqueeze(-1) * feats_anchor   # [B, anchor_k, N, D]
    size_new = size_anchor.clone()

    dest_expand = dest_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, D)
    anchor_w.scatter_add_(1, dest_expand, size_merge.unsqueeze(-1).unsqueeze(-1) * feats_merge)
    size_new.scatter_add_(1, dest_idx, size_merge)

    feats_out = anchor_w / size_new.unsqueeze(-1).unsqueeze(-1).clamp_min(1e-8)

    # Update spatial prior (size-weighted average)
    if spatial_prior is not None:
        prior_anchor = spatial_prior.gather(1, anchor_idx)   # [B, anchor_k]
        prior_merge  = spatial_prior.gather(1, merge_idx)    # [B, r]
        prior_w = size_anchor * prior_anchor
        prior_w.scatter_add_(1, dest_idx, size_merge * prior_merge)
        prior_out = prior_w / size_new.clamp_min(1e-8)
    else:
        prior_out = None

    return feats_out, size_new, prior_out


# ══════════════════════════════════════════════════════════════════════════════
#  §4  Single-layer forward with optional token merging
# ══════════════════════════════════════════════════════════════════════════════

def _forward_layer_with_merge(layer, feats, size_ch, method, r,
                               spatial_prior=None, alpha=0.3):
    """
    Forward one TransformerEncoderLayer with spatial channel merging inserted
    between the attention residual and the FFN.

    Sequence:
      norm1 → Criss-Cross Attention → dropout1 → residual
      [Token Merging if r > 0]
      norm2 → FFN → dropout2 → residual

    Args:
        layer         : TransformerEncoderLayer (from CBraMod2)
        feats         : [B, C, N, D]
        size_ch       : [B, C]
        method        : str  — 'none' / 'bipartite' / 'importance' / 'spatial_importance'
        r             : int  — channels to merge (0 = skip)
        spatial_prior : [B, C] or None
        alpha         : float

    Returns:
        feats         : [B, C-r, N, D]
        size_ch       : [B, C-r]
        spatial_prior : [B, C-r] or None
    """
    B, C, N, D = feats.shape

    # ── norm1 ─────────────────────────────────────────────────────────────────
    normed = layer.norm1(feats)   # [B, C, N, D]

    # ── split spatial / temporal components ──────────────────────────────────
    half = D // 2
    xs = normed[:, :, :, :half]   # [B, C, N, D/2]
    xt = normed[:, :, :, half:]   # [B, C, N, D/2]

    # ── spatial attention ─────────────────────────────────────────────────────
    # Reshape: [B*N, C, D/2]  (batch_first=True → [batch, seq, embed])
    xs_flat = xs.transpose(1, 2).contiguous().view(B * N, C, half)

    need_importance = (r > 0) and (method in ('importance', 'spatial_importance'))

    if need_importance:
        xs_out, attn_importance = _compute_attn_received(layer.self_attn_s, xs_flat, B, N, C)
    else:
        xs_out = layer.self_attn_s(xs_flat, xs_flat, xs_flat, need_weights=False)[0]
        attn_importance = None

    xs_out = xs_out.view(B, N, C, half).transpose(1, 2)   # [B, C, N, D/2]

    # ── temporal attention ────────────────────────────────────────────────────
    # Reshape: [B*C, N, D/2]
    xt_flat = xt.contiguous().view(B * C, N, half)
    xt_out = layer.self_attn_t(xt_flat, xt_flat, xt_flat, need_weights=False)[0]
    xt_out = xt_out.view(B, C, N, half)   # [B, C, N, D/2]

    # ── combine + dropout + residual ─────────────────────────────────────────
    x_attn = torch.cat([xs_out, xt_out], dim=3)   # [B, C, N, D]
    x_attn = layer.dropout1(x_attn)
    feats = feats + x_attn   # [B, C, N, D]   ← attention residual done

    # ── token merging ─────────────────────────────────────────────────────────
    if r > 0 and method != 'none':
        with torch.no_grad():
            key_ch = _extract_spatial_keys(layer.self_attn_s, xs_flat, B, N, C)

        if method == 'bipartite':
            feats, size_ch = _bipartite_channel_merge(feats, size_ch, key_ch, r)
            spatial_prior = None   # bipartite does not use spatial prior

        else:  # 'importance' or 'spatial_importance'
            sp = spatial_prior if method == 'spatial_importance' else None
            feats, size_ch, spatial_prior = _importance_channel_merge(
                feats, size_ch, key_ch, attn_importance, r, sp, alpha
            )

    # ── norm2 + FFN + residual ────────────────────────────────────────────────
    feats = feats + layer.dropout2(
        layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(feats)))))
    )

    return feats, size_ch, spatial_prior


# ══════════════════════════════════════════════════════════════════════════════
#  §5  Model
# ══════════════════════════════════════════════════════════════════════════════

class CBraModSpatialToMe(nn.Module):
    """
    CBraMod with spatial (channel-axis) Token Merging.

    Supports methods:
      none              : no merging (baseline, equivalent to standard CBraMod + avgpool)
      bipartite         : Standard ToMe
      importance        : Fast Merge
      spatial_importance: Spatial Fast Merge with TCP montage prior
    """

    def __init__(self, param, merge_schedule, method='none', alpha=0.3,
                 spatial_prior_config=None):
        """
        Args:
            param               : argparse Namespace (same as CBraMod2 finetune_main.py)
            merge_schedule      : list[int] len=12, merge_schedule[i] = r for layer i
            method              : 'none' | 'bipartite' | 'importance' | 'spatial_importance'
            alpha               : float, attention weight in spatial_importance (default 0.3)
            spatial_prior_config: path to tcp_spatial_prior.json (required for spatial_importance)
        """
        super().__init__()
        self.merge_schedule = merge_schedule
        self.method = method
        self.alpha = alpha

        # ── backbone ──────────────────────────────────────────────────────────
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

        # ── spatial prior (cached as buffer; file I/O only at init) ──────────
        if method == 'spatial_importance' and spatial_prior_config is not None:
            sp = _load_spatial_prior(spatial_prior_config, torch.device('cpu'))
            self.register_buffer('_spatial_prior_base', sp)
        else:
            self._spatial_prior_base = None

        # ── classification head (size-weighted pooling + linear) ──────────────
        # Case A: avgpooling_patch_reps, but replaced with size-weighted pooling
        # (handles variable C naturally after merging)
        if param.num_of_classes > 1:
            self.head = nn.Linear(200, param.num_of_classes)
        else:
            self.head = nn.Sequential(
                nn.Linear(200, 1),
                nn.Flatten(0),   # [B, 1] → [B]
            )

        self._C_initial = 16   # fixed for TUEV/TUAB

    def channel_count_trace(self):
        """Return list of channel count after each layer (length = 13 for 12 layers)."""
        C = self._C_initial
        counts = [C]
        for r in self.merge_schedule:
            C -= r
            counts.append(C)
        return counts

    def _size_weighted_pool(self, feats, size_ch):
        """
        Size-weighted average pooling over (C, N) dimensions.
        When size_ch=1 and no merging, identical to AdaptiveAvgPool2d((1,1)).

        Args:
            feats   : [B, C, N, D]
            size_ch : [B, C]

        Returns:
            pooled  : [B, D]
        """
        B, C, N, D = feats.shape
        weight = size_ch.unsqueeze(-1).unsqueeze(-1)           # [B, C, 1, 1]
        weighted_sum = (feats * weight).sum(dim=(1, 2))        # [B, D]
        total_weight = size_ch.sum(dim=1) * N                  # [B]
        pooled = weighted_sum / total_weight.unsqueeze(-1).clamp_min(1e-8)
        return pooled

    def forward(self, x):
        """
        Args:
            x : [B, C, N, patch_size]

        Returns:
            logits : [B, num_classes] or [B] for binary
        """
        device = x.device

        # ── patch embedding ───────────────────────────────────────────────────
        feats = self.backbone.patch_embedding(x)   # [B, C, N, D]
        B, C, N, D = feats.shape

        # ── init size and spatial prior ───────────────────────────────────────
        size_ch = torch.ones(B, C, device=device, dtype=feats.dtype)  # [B, C]

        if self.method == 'spatial_importance':
            assert self._spatial_prior_base is not None, \
                "spatial_prior_config required for method='spatial_importance'"
            spatial_prior = self._spatial_prior_base.unsqueeze(0).expand(B, -1).clone()  # [B, C]
        else:
            spatial_prior = None

        # ── layer-by-layer forward ────────────────────────────────────────────
        layers = self.backbone.encoder.layers
        for i, layer in enumerate(layers):
            r = self.merge_schedule[i]
            feats, size_ch, spatial_prior = _forward_layer_with_merge(
                layer, feats, size_ch, self.method, r, spatial_prior, self.alpha
            )

        # encoder norm (if any)
        if self.backbone.encoder.norm is not None:
            feats = self.backbone.encoder.norm(feats)

        # ── size-weighted pooling + head ──────────────────────────────────────
        pooled = self._size_weighted_pool(feats, size_ch)   # [B, D]
        return self.head(pooled)


# ══════════════════════════════════════════════════════════════════════════════
#  §6  Validation helpers
# ══════════════════════════════════════════════════════════════════════════════

def validate_merge_config(C_initial, merge_schedule, method):
    """
    Pre-run validation (§11 of brief).
    Raises ValueError on constraint violation.
    """
    C = C_initial
    for i, r in enumerate(merge_schedule):
        if r < 0:
            raise ValueError(f"Layer {i}: r={r} < 0 (negative merge count is invalid)")
        if r == 0:
            continue
        if method == 'bipartite':
            max_r = C // 2
            if r > max_r:
                raise ValueError(
                    f"Layer {i}: r={r} > |A|={max_r} (bipartite: r ≤ floor(C/2))")
        else:
            if r > C - 1:
                raise ValueError(
                    f"Layer {i}: r={r} > C-1={C-1} (importance: r ≤ C_current-1)")
        C -= r
        if C < 4:
            raise ValueError(
                f"Layer {i}: C_current after merge = {C} < 4 (safety minimum)")

    R_total = C_initial - C
    return R_total, C


def compute_merge_params(C_initial, target_reduction_ratio):
    """
    Compute C_target and R_total from target reduction ratio.

    Args:
        C_initial            : int   (16 for CBraMod)
        target_reduction_ratio: float (e.g. 0.2 or 0.3)

    Returns:
        C_target  : int
        R_total   : int
        actual_ratio: float
    """
    C_target = round(C_initial * (1.0 - target_reduction_ratio))
    R_total = C_initial - C_target
    actual_ratio = 1.0 - C_target / C_initial
    return C_target, R_total, actual_ratio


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
    parser = argparse.ArgumentParser(description='CBraMod4 Spatial Token Merging')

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

    # ── CBraMod2 trainer compatibility ────────────────────────────────────────
    # (finetune_trainer.py checks param.classifier for ISRUC special case;
    #  other datasets don't use it, but we set a dummy value to avoid AttributeError)
    parser.add_argument('--classifier',         type=str,   default='avgpooling_patch_reps')

    # ── dataset ───────────────────────────────────────────────────────────────
    parser.add_argument('--downstream_dataset', type=str,   required=True,
                        choices=['TUEV', 'TUAB'])
    parser.add_argument('--datasets_dir',       type=str,   required=True)
    parser.add_argument('--num_of_classes',     type=int,   required=True)
    parser.add_argument('--model_dir',          type=str,   required=True)

    # ── ToMe ──────────────────────────────────────────────────────────────────
    parser.add_argument('--merge_method',       type=str,   default='none',
                        choices=['none', 'bipartite', 'importance', 'spatial_importance'])
    parser.add_argument('--merge_schedule',     type=str,   default=None,
                        help='Per-layer merge counts, comma-separated 12 values. '
                             'Example: "0,0,0,0,0,0,0,0,0,1,1,1"')
    parser.add_argument('--final_channel_reduction_ratio', type=float, default=None,
                        help='Target final channel reduction (0.2 or 0.3). '
                             'Used only for logging if merge_schedule is provided directly.')
    parser.add_argument('--spatial_alpha',      type=float, default=0.3,
                        help='Alpha for spatial_importance: '
                             'score = alpha*attn + (1-alpha)*spatial_prior. '
                             'Must be in [0.0, 1.0].')
    parser.add_argument('--spatial_prior_config', type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             'configs', 'tcp_spatial_prior.json'))

    params = parser.parse_args()

    # ── basic arg validation ───────────────────────────────────────────────────
    if not (0.0 <= params.spatial_alpha <= 1.0):
        parser.error(f'--spatial_alpha must be in [0, 1], got {params.spatial_alpha}')

    # ── parse schedule ─────────────────────────────────────────────────────────
    if params.merge_method == 'none':
        merge_schedule = [0] * 12
    else:
        if params.merge_schedule is None:
            parser.error('--merge_schedule required when merge_method != none')
        merge_schedule = [int(x) for x in params.merge_schedule.split(',')]
        if len(merge_schedule) != 12:
            raise ValueError(f'merge_schedule must have 12 values, got {len(merge_schedule)}')

    # ── validate ───────────────────────────────────────────────────────────────
    C_initial = 16
    R_total, C_final = validate_merge_config(C_initial, merge_schedule, params.merge_method)
    actual_ratio = 1.0 - C_final / C_initial

    # cross-check with target ratio if provided
    if params.final_channel_reduction_ratio is not None:
        C_target, R_target, target_actual = compute_merge_params(
            C_initial, params.final_channel_reduction_ratio)
        if R_total != R_target:
            raise ValueError(
                f'sum(merge_schedule)={R_total} ≠ R_total from ratio={R_target}')

    # ── environment info ──────────────────────────────────────────────────────
    import platform
    print(f'[Env] Python  : {platform.python_version()}')
    print(f'[Env] PyTorch : {torch.__version__}')
    print(f'[Env] CUDA    : {torch.version.cuda}')
    print(f'[Env] GPU     : {torch.cuda.get_device_name(params.cuda)}')

    print(params)
    print(f'[ToMe] method          : {params.merge_method}')
    print(f'[ToMe] merge_schedule  : {merge_schedule}')
    print(f'[ToMe] R_total         : {R_total}')
    print(f'[ToMe] C_initial       : {C_initial}')
    print(f'[ToMe] C_final         : {C_final}')
    print(f'[ToMe] actual_reduction: {actual_ratio:.4f}')
    if params.merge_method == 'spatial_importance':
        print(f'[ToMe] spatial_alpha   : {params.spatial_alpha}')
        print(f'[ToMe] spatial_prior   : {params.spatial_prior_config}')
    print(f'[ToMe] layer C trace   : {list(range(12))} -> applied r')
    trace_str = ' '.join(f'L{i}:{r}' for i, r in enumerate(merge_schedule) if r > 0)
    print(f'[ToMe] merges          : {trace_str if trace_str else "(none)"}')

    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    os.makedirs(params.model_dir, exist_ok=True)

    # ── save experiment config ────────────────────────────────────────────────
    exp_config = {
        'merge_method': params.merge_method,
        'merge_schedule': merge_schedule,
        'R_total': R_total,
        'C_initial': C_initial,
        'C_final': C_final,
        'target_reduction_ratio': params.final_channel_reduction_ratio,
        'actual_reduction_ratio': round(actual_ratio, 4),
        'spatial_alpha': params.spatial_alpha if params.merge_method == 'spatial_importance' else None,
        'spatial_prior_config': params.spatial_prior_config if params.merge_method == 'spatial_importance' else None,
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

    # ── model ─────────────────────────────────────────────────────────────────
    model = CBraModSpatialToMe(
        param=params,
        merge_schedule=merge_schedule,
        method=params.merge_method,
        alpha=params.spatial_alpha,
        spatial_prior_config=params.spatial_prior_config,
    )

    counts = model.channel_count_trace()
    print(f'[ToMe] channel trace   : {counts}  (before_layer0 → after_layer11)')

    # ── data + train ──────────────────────────────────────────────────────────
    import time
    torch.cuda.reset_peak_memory_stats(params.cuda)
    t_start = time.time()

    if params.downstream_dataset == 'TUEV':
        loader = TuevLoader(params)
        data_loader = loader.get_data_loader()
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    else:  # TUAB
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
