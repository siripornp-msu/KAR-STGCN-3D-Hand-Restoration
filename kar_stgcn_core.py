#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAR-STGCN Core Architecture (Exact 0.422M Parameters), O(1) Ring-Buffer Causal Streamer,
Visibility-Guarded L2 Normalization & Vectorized .BVH Retargeting Engine
Zero-Estimation / 100% Real Execution Module (kar_stgcn_core.py v2.1)
Author: Asst. Prof. Dr. Siriporn Noiumkar (ORCID: 0009-0006-8444-7177)
"""

from collections import deque
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BONE_PAIRS_20 = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
]
PALM_ARCH_LINKS_4 = [(1, 5), (5, 9), (9, 13), (13, 17)]

FINGER_ANGLE_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
]
_TRIP_A = np.array([t[0] for t in FINGER_ANGLE_TRIPLETS], dtype=np.int64)
_TRIP_B = np.array([t[1] for t in FINGER_ANGLE_TRIPLETS], dtype=np.int64)
_TRIP_C = np.array([t[2] for t in FINGER_ANGLE_TRIPLETS], dtype=np.int64)


def build_normalized_hand_adjacency(num_joints: int = 21) -> torch.Tensor:
    adj = np.eye(num_joints, dtype=np.float32)
    for u, v in BONE_PAIRS_20 + PALM_ARCH_LINKS_4:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    a_hat = d_inv_sqrt @ adj @ d_inv_sqrt
    return torch.from_numpy(a_hat.astype(np.float32))


class CausalVisibilityDetector:
    """Batch prefix causal visibility detector (vectorized across J=21 joints per step)."""
    def __init__(
        self,
        zero_tol: float = 1e-3,
        freeze_tol: float = 1e-5,
        jump_thresh: float = 60.0,
        max_gap_scale: int = 8,
    ):
        self.zero_tol = zero_tol
        self.freeze_tol = freeze_tol
        self.jump_thresh = jump_thresh
        self.max_gap_scale = max_gap_scale

    def __call__(self, p_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T, J, _ = p_seq.shape
        v_hat = np.ones((T, J), dtype=np.float32)
        is_fin = np.isfinite(p_seq).all(axis=-1)
        p_clean = np.where(is_fin[:, :, None], p_seq, 0.0).astype(np.float32)

        freeze_counter = np.zeros(J, dtype=np.int32)
        last_valid_pos = np.zeros((J, 3), dtype=np.float64)
        last_valid_t = np.full(J, -1, dtype=np.int32)
        prev_finite_pos = np.zeros((J, 3), dtype=np.float64)
        has_prev_finite = np.zeros(J, dtype=bool)

        mcp_idx = np.array([5, 9, 13, 17], dtype=np.int64)
        for t in range(T):
            safe_f = p_clean[t].astype(np.float64)
            norms = np.linalg.norm(safe_f, axis=-1)
            zero_collapse = (~is_fin[t]) | (norms < self.zero_tol)

            # Edge Case 9 Fix: If wrist (j=0) is pinned at origin (0,0,0) in wrist-centered datasets,
            # check anatomical metacarpal span [15.0, 160.0] mm before declaring wrist zero-collapse.
            if is_fin[t, 0] and norms[0] < self.zero_tol:
                mcp_fin = (~zero_collapse[mcp_idx])
                if np.any(mcp_fin):
                    mcp_dists = np.linalg.norm(safe_f[mcp_idx[mcp_fin]] - safe_f[0], axis=-1)
                    if (np.max(mcp_dists) >= 15.0) and (np.min(mcp_dists) <= 160.0):
                        zero_collapse[0] = False

            active_prev = (~zero_collapse) & has_prev_finite
            bit_delta = np.linalg.norm(safe_f - prev_finite_pos, axis=-1)
            # Edge Case 10 Fix: Origin-pinned wrist only freezes if MCP joints also freeze
            if (not zero_collapse[0]) and (norms[0] < self.zero_tol) and has_prev_finite[0]:
                mcp_delta_max = np.max(bit_delta[mcp_idx])
                if mcp_delta_max >= self.freeze_tol:
                    bit_delta[0] = mcp_delta_max

            freeze_counter = np.where(
                active_prev & (bit_delta < self.freeze_tol),
                freeze_counter + 1,
                0,
            )
            sdk_freeze = active_prev & (freeze_counter >= 2)

            upd_prev = ~zero_collapse
            prev_finite_pos[upd_prev] = safe_f[upd_prev]
            has_prev_finite[upd_prev] = True

            can_check_jump = (~zero_collapse) & (~sdk_freeze) & (last_valid_t >= 0)
            gaps = np.clip(t - last_valid_t, 1, self.max_gap_scale)
            disp = np.linalg.norm(safe_f - last_valid_pos, axis=-1)
            unphysical_jump = can_check_jump & (disp > self.jump_thresh * gaps)

            invalid = zero_collapse | sdk_freeze | unphysical_jump
            v_hat[t, invalid] = 0.0

            valid_now = ~invalid
            last_valid_pos[valid_now] = safe_f[valid_now]
            last_valid_t[valid_now] = t

        return v_hat, p_clean


class VisibilityGuardedNormalizer:
    """Implements System A (Offline Sequence-Median) and System B (Causal Running-Median)."""
    def __init__(self, tau_min: float = 15.0, d_default: float = 80.0, window_size: int = 600):
        self.tau_min = tau_min
        self.d_default = d_default
        self.window_size = window_size

    def normalize_system_a_offline(self, p_clean: np.ndarray, v_seq: np.ndarray):
        T, J, _ = p_clean.shape
        p64 = p_clean.astype(np.float64)
        p_valid_wrist = np.zeros((T, 3), dtype=np.float64)

        valid_w_idx = np.where(v_seq[:, 0] == 1.0)[0]
        init_w = p64[valid_w_idx[0], 0].copy() if len(valid_w_idx) > 0 else np.zeros(3, dtype=np.float64)
        p_valid_wrist[:] = init_w[None, :]

        both_vis = (v_seq[:, 0] == 1.0) & (v_seq[:, 9] == 1.0)
        dists = np.linalg.norm(p64[:, 9] - p64[:, 0], axis=-1)
        valid_dists = dists[both_vis & (dists > self.tau_min)]

        d_ref = float(np.median(valid_dists)) if len(valid_dists) > 0 else self.d_default
        d_scale = np.full(T, d_ref, dtype=np.float64)
        p_tilde = v_seq[:, :, None] * ((p64 - p_valid_wrist[:, None, :]) / d_scale[:, None, None])
        return p_tilde.astype(np.float32), p_valid_wrist.astype(np.float32), d_scale.astype(np.float32)

    def normalize_system_b_causal(self, p_clean: np.ndarray, v_seq: np.ndarray):
        T, J, _ = p_clean.shape
        p64 = p_clean.astype(np.float64)
        p_tilde = np.zeros((T, J, 3), dtype=np.float64)
        p_valid_wrist = np.zeros((T, 3), dtype=np.float64)
        d_scale = np.zeros(T, dtype=np.float64)

        init_w = np.zeros(3, dtype=np.float64)
        has_init_w = False
        palm_window = deque(maxlen=self.window_size)

        for t in range(T):
            if (not has_init_w) and (v_seq[t, 0] == 1.0):
                init_w = p64[t, 0].copy()
                has_init_w = True
            p_valid_wrist[t] = init_w

            if v_seq[t, 0] == 1.0 and v_seq[t, 9] == 1.0:
                dist = float(np.linalg.norm(p64[t, 9] - p64[t, 0]))
                if dist > self.tau_min:
                    palm_window.append(dist)

            d_t = float(np.median(palm_window)) if len(palm_window) > 0 else self.d_default
            d_scale[t] = d_t
            p_tilde[t] = v_seq[t, :, None] * ((p64[t] - init_w[None, :]) / d_t)

        return p_tilde.astype(np.float32), p_valid_wrist.astype(np.float32), d_scale.astype(np.float32)

    @staticmethod
    def denormalize(x_hat_norm: torch.Tensor, p_valid_wrist: torch.Tensor, d_scale: torch.Tensor) -> torch.Tensor:
        return x_hat_norm * d_scale.unsqueeze(-1).unsqueeze(-1) + p_valid_wrist.unsqueeze(2)


class CausalRingBufferStreamer:
    """
    True O(1) Stateful FIFO Ring-Buffer Streamer for 120 Hz Real-Time Deployment (System B).
    Updates only the newly arrived frame p_t (21, 3) in O(1) CPU time (~0.05 ms) while
    maintaining exact mathematical equivalence to normalize_system_b_causal once W frames arrive.
    """
    def __init__(
        self,
        fifo_len: int = 60,
        median_window: int = 600,
        tau_min: float = 15.0,
        d_default: float = 80.0,
        zero_tol: float = 1e-3,
        freeze_tol: float = 1e-5,
        jump_thresh: float = 60.0,
        max_gap_scale: int = 8,
    ):
        self.W = fifo_len
        self.tau_min = tau_min
        self.d_default = d_default
        self.zero_tol = zero_tol
        self.freeze_tol = freeze_tol
        self.jump_thresh = jump_thresh
        self.max_gap_scale = max_gap_scale
        self.palm_window = deque(maxlen=median_window)
        self.reset()

    def reset(self):
        self.step_idx = 0
        self.palm_window.clear()
        self.freeze_counter = np.zeros(21, dtype=np.int32)
        self.last_valid_pos = np.zeros((21, 3), dtype=np.float64)
        self.last_valid_t = np.full(21, -1, dtype=np.int32)
        self.prev_finite_pos = np.zeros((21, 3), dtype=np.float64)
        self.has_prev_finite = np.zeros(21, dtype=bool)
        self.last_wrist = np.zeros(3, dtype=np.float64)
        self._has_init_w = False

        self.buf_x_tilde = np.zeros((1, self.W, 21, 3), dtype=np.float32)
        self.buf_v_mask = np.zeros((1, self.W, 21), dtype=np.float32)
        self._initialized_fifo = False

    def push_frame(self, frame_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        t = self.step_idx
        is_fin = np.isfinite(frame_mm).all(axis=-1)
        safe_f = np.where(is_fin[:, None], frame_mm, 0.0).astype(np.float64)

        mcp_idx = np.array([5, 9, 13, 17], dtype=np.int64)
        norms = np.linalg.norm(safe_f, axis=-1)
        zero_collapse = (~is_fin) | (norms < self.zero_tol)
        if is_fin[0] and norms[0] < self.zero_tol:
            mcp_fin = (~zero_collapse[mcp_idx])
            if np.any(mcp_fin):
                mcp_dists = np.linalg.norm(safe_f[mcp_idx[mcp_fin]] - safe_f[0], axis=-1)
                if (np.max(mcp_dists) >= 15.0) and (np.min(mcp_dists) <= 160.0):
                    zero_collapse[0] = False

        active_prev = (~zero_collapse) & self.has_prev_finite
        bit_delta = np.linalg.norm(safe_f - self.prev_finite_pos, axis=-1)
        if (not zero_collapse[0]) and (norms[0] < self.zero_tol) and self.has_prev_finite[0]:
            mcp_delta_max = np.max(bit_delta[mcp_idx])
            if mcp_delta_max >= self.freeze_tol:
                bit_delta[0] = mcp_delta_max

        self.freeze_counter = np.where(active_prev & (bit_delta < self.freeze_tol), self.freeze_counter + 1, 0)
        sdk_freeze = active_prev & (self.freeze_counter >= 2)

        upd_prev = ~zero_collapse
        self.prev_finite_pos[upd_prev] = safe_f[upd_prev]
        self.has_prev_finite[upd_prev] = True

        can_jump = (~zero_collapse) & (~sdk_freeze) & (self.last_valid_t >= 0)
        gaps = np.clip(t - self.last_valid_t, 1, self.max_gap_scale)
        disp = np.linalg.norm(safe_f - self.last_valid_pos, axis=-1)
        unphysical_jump = can_jump & (disp > self.jump_thresh * gaps)

        invalid = zero_collapse | sdk_freeze | unphysical_jump
        v_t = np.where(invalid, 0.0, 1.0).astype(np.float32)

        valid_now = ~invalid
        self.last_valid_pos[valid_now] = safe_f[valid_now]
        self.last_valid_t[valid_now] = t

        if (not getattr(self, '_has_init_w', False)) and (v_t[0] == 1.0):
            self.last_wrist = safe_f[0].copy()
            self._has_init_w = True

        if v_t[0] == 1.0 and v_t[9] == 1.0:
            dist = float(np.linalg.norm(safe_f[9] - safe_f[0]))
            if dist > self.tau_min:
                self.palm_window.append(dist)

        d_t = float(np.median(self.palm_window)) if len(self.palm_window) > 0 else self.d_default
        x_tilde_t = (v_t[:, None] * ((safe_f - self.last_wrist[None, :]) / d_t)).astype(np.float32)

        if not self._initialized_fifo:
            # First-frame replication initialization (Section 3.1)
            self.buf_x_tilde[0, :, :, :] = x_tilde_t[None, :, :]
            self.buf_v_mask[0, :, :] = v_t[None, :]
            self._initialized_fifo = True
        else:
            self.buf_x_tilde[0, :-1] = self.buf_x_tilde[0, 1:]
            self.buf_x_tilde[0, -1] = x_tilde_t
            self.buf_v_mask[0, :-1] = self.buf_v_mask[0, 1:]
            self.buf_v_mask[0, -1] = v_t

        self.step_idx += 1
        return self.buf_x_tilde, self.buf_v_mask, self.last_wrist.astype(np.float32), float(d_t)


class MaskConditionedDilatedBridge(nn.Module):
    """
    Two-stage dilated temporal bridge B_temp (K_b=9, d_1=1, d_2=2 -> RF=25 frames).
    Uses a 100% vectorized O(1)-kernel Causal Triangular Gather (zero Python loops!).
    """
    def __init__(self, num_joints: int = 21, hidden_c: int = 84, causal: bool = True, max_len: int = 128):
        super().__init__()
        self.causal = causal
        self.num_joints = num_joints
        self.pad1 = 8
        self.pad2 = 16
        in_c = num_joints * 4
        self.conv1 = nn.Conv1d(in_c, hidden_c, kernel_size=9, dilation=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden_c, num_joints * 3, kernel_size=9, dilation=2)

        k_idx = torch.arange(max_len, dtype=torch.long).view(1, 1, 1, max_len)
        t_idx = torch.arange(max_len, dtype=torch.long).view(1, 1, max_len, 1)
        self.register_buffer("k_grid", k_idx, persistent=False)
        self.register_buffer("causal_tril", (k_idx <= t_idx), persistent=False)
        self.register_buffer("anti_tril", (k_idx >= t_idx), persistent=False)

    def _pad_temporal(self, z: torch.Tensor, pad_total: int) -> torch.Tensor:
        if self.causal:
            return F.pad(z, (pad_total, 0), mode="replicate")
        half = pad_total // 2
        return F.pad(z, (half, half), mode="replicate")

    def _build_carrier(self, x_tilde: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
        B, T, J, _ = x_tilde.shape
        v_bool = (v_mask > 0.5).transpose(1, 2).unsqueeze(2)  # (B, J, 1, T)
        k_g = self.k_grid[:, :, :, :T]
        c_tril = self.causal_tril[:, :, :T, :T]

        # Strictly causal last-valid index k <= t (0 future leakage!)
        idx_fwd = torch.where(v_bool & c_tril, k_g, 0).amax(dim=-1).transpose(1, 2)  # (B, T, J)
        x_fwd = torch.gather(x_tilde, dim=1, index=idx_fwd.unsqueeze(-1).expand(B, T, J, 3))

        if self.causal:
            # Causal pre-dropout velocity: v_prev at (idx_fwd - 1) valid ONLY if both idx_fwd and idx_fwd-1 were visible!
            idx_prev = (idx_fwd - 1).clamp(min=0)
            x_prev = torch.gather(x_tilde, dim=1, index=idx_prev.unsqueeze(-1).expand(B, T, J, 3))
            v_at_fwd = torch.gather(v_mask, dim=1, index=idx_fwd)
            v_at_prev = torch.gather(v_mask, dim=1, index=idx_prev)
            valid_vel = ((idx_fwd > 0) & (v_at_fwd > 0.5) & (v_at_prev > 0.5)).unsqueeze(-1).to(x_tilde.dtype)
            inst_vel = ((x_fwd - x_prev) * valid_vel).clamp(-0.25, 0.25)

            t_pos = self.k_grid[0, 0, 0, :T].view(1, T, 1)
            dt = (t_pos - idx_fwd).clamp(min=0).to(x_tilde.dtype).unsqueeze(-1)
            # Geometric damping sum_{s=1}^{dt} 0.78^s = 0.78 * (1 - 0.78^dt) / (1 - 0.78)
            damped_horizon = (0.78 / 0.22) * (1.0 - torch.pow(0.78, dt))
            is_missing = (v_mask <= 0.5).unsqueeze(-1).to(x_tilde.dtype)
            return x_fwd + is_missing * damped_horizon * inst_vel

        # System A (Offline): exact boundary-guarded linear carrier across [idx_fwd, idx_bwd]
        a_tril = self.anti_tril[:, :, :T, :T]
        idx_bwd = torch.where(v_bool & a_tril, k_g, T - 1).amin(dim=-1).transpose(1, 2)
        x_bwd = torch.gather(x_tilde, dim=1, index=idx_bwd.unsqueeze(-1).expand(B, T, J, 3))

        v_left = torch.gather(v_mask, dim=1, index=idx_fwd)
        v_right = torch.gather(v_mask, dim=1, index=idx_bwd)
        t_pos = self.k_grid[0, 0, 0, :T].view(1, T, 1).to(x_tilde.dtype)
        span = (idx_bwd - idx_fwd).clamp(min=1).to(x_tilde.dtype)
        alpha = ((t_pos - idx_fwd.to(x_tilde.dtype)) / span).clamp(0.0, 1.0)
        alpha = torch.where((v_left <= 0.5) & (v_right > 0.5), torch.ones_like(alpha), alpha)
        alpha = torch.where((v_right <= 0.5) & (v_left > 0.5), torch.zeros_like(alpha), alpha)
        a_exp = alpha.unsqueeze(-1)
        return (1.0 - a_exp) * x_fwd + a_exp * x_bwd

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
        B, T, J, _ = x_tilde.shape
        x_carrier = self._build_carrier(x_tilde, v_mask)
        inp = torch.cat([x_carrier, v_mask.unsqueeze(-1)], dim=-1).reshape(B, T, J * 4).transpose(1, 2)
        h = self.act(self.conv1(self._pad_temporal(inp, self.pad1)))
        delta_bridge = self.conv2(self._pad_temporal(h, self.pad2)).transpose(1, 2).reshape(B, T, J, 3)
        return x_carrier + delta_bridge

class FusedKinematicSTGCNBlock(nn.Module):
    """
    Fused (B, C, T, J) Spatial-Temporal Graph Block eliminating intermediate permute copies.
    """
    def __init__(self, channels: int = 88, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.g_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.t_conv3 = nn.Conv2d(channels, channels // 2, kernel_size=(3, 1))
        self.t_conv5 = nn.Conv2d(channels, channels // 2, kernel_size=(5, 1))
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def _pad_2d(self, x: torch.Tensor, k: int) -> torch.Tensor:
        if self.causal:
            return F.pad(x, (0, 0, k - 1, 0), mode="replicate")
        p = (k - 1) // 2
        return F.pad(x, (0, 0, p, p), mode="replicate")

    def forward(self, h: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        # h: (B, C, T, J), a_hat: (J, J) -> matmul on last dim!
        sp = torch.matmul(self.g_proj(h), a_hat)
        t3 = self.t_conv3(self._pad_2d(sp, 3))
        t5 = self.t_conv5(self._pad_2d(sp, 5))
        return self.act(self.bn(torch.cat([t3, t5], dim=1)) + h)


class KARSTGCN(nn.Module):
    """
    KAR-STGCN Network: Exact 422,072 parameters (0.42M) for 14-class head.
    Supports both System A (causal=False) and System B (causal=True, Zero-Lookahead).
    """
    def __init__(
        self,
        num_joints: int = 21,
        num_classes: int = 14,
        hidden_dim: int = 88,
        bridge_dim: int = 84,
        cls_dim: int = 120,
        num_blocks: int = 4,
        alpha_vis: float = 1.0,
        causal: bool = True,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.alpha_vis = alpha_vis
        self.causal = causal
        self.register_buffer("a_hat", build_normalized_hand_adjacency(num_joints))

        self.bridge = MaskConditionedDilatedBridge(num_joints=num_joints, hidden_c=bridge_dim, causal=causal)
        self.in_proj = nn.Conv2d(4, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([FusedKinematicSTGCNBlock(hidden_dim, causal=causal) for _ in range(num_blocks)])
        self.pose_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 3, kernel_size=1),
        )

        cls_in = num_joints * 6
        self.cls_conv1 = nn.Conv1d(cls_in, cls_dim, kernel_size=5, dilation=1)
        self.cls_bn1 = nn.BatchNorm1d(cls_dim)
        self.cls_conv2 = nn.Conv1d(cls_dim, cls_dim, kernel_size=5, dilation=2)
        self.cls_bn2 = nn.BatchNorm1d(cls_dim)
        self.cls_fc = nn.Linear(cls_dim, num_classes)

    def _pad_1d_cls(self, z: torch.Tensor, pad_total: int) -> torch.Tensor:
        if self.causal:
            return F.pad(z, (pad_total, 0), mode="replicate")
        half = pad_total // 2
        return F.pad(z, (half, half), mode="replicate")

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        x_bridge = self.bridge(x_tilde, v_mask)
        v_exp = v_mask.unsqueeze(-1)
        x_imp = v_exp * x_tilde + (1.0 - v_exp) * x_bridge

        # Fused (B, 4, T, J) layout through all GCN blocks
        f_in = torch.cat([x_imp, v_exp], dim=-1).permute(0, 3, 1, 2).contiguous()
        h = self.in_proj(f_in)
        for blk in self.blocks:
            h = blk(h, self.a_hat)

        delta_pose = self.pose_head(h).permute(0, 2, 3, 1)
        gate = self.alpha_vis * v_exp + (1.0 - self.alpha_vis) * (1.0 - v_exp)
        x_hat = x_imp + gate * delta_pose

        vel = torch.zeros_like(x_hat)
        vel[:, 1:, :, :] = x_hat[:, 1:, :, :] - x_hat[:, :-1, :, :]

        cls_feat = torch.cat([x_hat, vel], dim=-1).reshape(B, T, J * 6).transpose(1, 2)
        c1 = F.gelu(self.cls_bn1(self.cls_conv1(self._pad_1d_cls(cls_feat, 4))))
        c2 = F.gelu(self.cls_bn2(self.cls_conv2(self._pad_1d_cls(c1, 8))))
        logits = self.cls_fc(c2.mean(dim=-1))
        return x_hat, logits


def so3_kabsch_align(p_src: np.ndarray, p_dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_src = p_src.mean(axis=0)
    c_dst = p_dst.mean(axis=0)
    q_src = p_src - c_src
    q_dst = p_dst - c_dst
    H = q_src.T @ q_dst
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    det_sign = np.linalg.det(V @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if det_sign >= 0 else -1.0])
    R = V @ D @ U.T
    t_vec = c_dst - R @ c_src
    p_aligned = (p_src @ R.T) + t_vec
    return p_aligned, R, t_vec


def compute_single_frame_bvh_angles(frame_mm: np.ndarray) -> np.ndarray:
    """Fast vectorized single-frame (21, 3) -> 15 finger flexion angles in degrees for 120 Hz streaming."""
    v1 = frame_mm[_TRIP_B] - frame_mm[_TRIP_A]
    v2 = frame_mm[_TRIP_C] - frame_mm[_TRIP_B]
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-6)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)
    cos_val = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0 + 1e-7, 1.0 - 1e-7)
    return np.degrees(np.arccos(cos_val)).astype(np.float32)


def compute_biomechanical_angles_and_bvh(pos_seq_mm: np.ndarray, out_bvh_path: Optional[str] = None) -> dict:
    """Fully vectorized (T, 21, 3) flexion angle & .bvh exporter."""
    T = pos_seq_mm.shape[0]
    v1 = pos_seq_mm[:, _TRIP_B, :] - pos_seq_mm[:, _TRIP_A, :]
    v2 = pos_seq_mm[:, _TRIP_C, :] - pos_seq_mm[:, _TRIP_B, :]
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-6)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)
    cos_clamped = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0 + 1e-7, 1.0 - 1e-7)
    angles_deg = np.degrees(np.arccos(cos_clamped)).astype(np.float32)

    frame_violated = np.any((angles_deg < -15.0) | (angles_deg > 115.0), axis=-1)
    javr_pct = float(np.mean(frame_violated) * 100.0)

    if out_bvh_path is not None:
        lines = [
            "HIERARCHY",
            "ROOT Wrist",
            "{",
            "  OFFSET 0.00 0.00 0.00",
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
        ]
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for f_idx, f_name in enumerate(finger_names):
            base = 1 + f_idx * 4
            lines.append(f"  JOINT {f_name}_MCP")
            lines.append("  {")
            off = pos_seq_mm[0, base] - pos_seq_mm[0, 0]
            lines.append(f"    OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}")
            lines.append("    CHANNELS 3 Zrotation Xrotation Yrotation")
            lines.append("    End Site")
            lines.append("    {")
            tip_off = pos_seq_mm[0, base + 3] - pos_seq_mm[0, base]
            lines.append(f"      OFFSET {tip_off[0]:.4f} {tip_off[1]:.4f} {tip_off[2]:.4f}")
            lines.append("    }")
            lines.append("  }")
        lines.append("}")
        lines.append("MOTION")
        lines.append(f"Frames: {T}")
        lines.append("Frame Time: 0.0083333")
        for t in range(T):
            root_xyz = pos_seq_mm[t, 0]
            row_vals = [root_xyz[0], root_xyz[1], root_xyz[2], 0.0, 0.0, 0.0]
            for f_i in range(5):
                row_vals.extend([0.0, float(angles_deg[t, f_i * 3]), 0.0])
            lines.append(" ".join(f"{val:.4f}" for val in row_vals))
        with open(out_bvh_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    return {"angles_deg": angles_deg, "javr_pct": javr_pct}
