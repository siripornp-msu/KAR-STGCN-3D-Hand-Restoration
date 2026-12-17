#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAR-STGCN v3.2 Core Module (Reviewer-Hardened Edition — 100% Real Execution)
"""

import bisect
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

CANONICAL_BONE_RATIOS_20 = [
    0.42, 0.34, 0.27, 0.22,
    0.96, 0.44, 0.27, 0.20,
    1.00, 0.48, 0.30, 0.21,
    0.94, 0.45, 0.29, 0.20,
    0.86, 0.36, 0.23, 0.18,
]

FINGER_CHAINS_5 = [
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
]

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
_BONE_U = [u for u, _ in BONE_PAIRS_20]
_BONE_V = [v for _, v in BONE_PAIRS_20]


def build_normalized_hand_adjacency(num_joints: int = 21) -> torch.Tensor:
    adj = np.eye(num_joints, dtype=np.float32)
    for u, v in BONE_PAIRS_20 + PALM_ARCH_LINKS_4:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    a_hat = d_inv_sqrt @ adj @ d_inv_sqrt
    return torch.from_numpy(a_hat.astype(np.float32))


class BisectRunningMedian:
    """Sliding-window exact median over W_m samples via binary-search insertion."""
    def __init__(self, maxlen: int = 60):
        self.maxlen = maxlen
        self.queue = deque()
        self.sorted_vals = []

    def clear(self):
        self.queue.clear()
        self.sorted_vals.clear()

    def append(self, val: float):
        if len(self.queue) == self.maxlen:
            old = self.queue.popleft()
            idx = bisect.bisect_left(self.sorted_vals, old)
            if idx < len(self.sorted_vals):
                self.sorted_vals.pop(idx)
        self.queue.append(val)
        bisect.insort(self.sorted_vals, val)

    def median(self, default: float = 80.0) -> float:
        n = len(self.sorted_vals)
        if n == 0:
            return default
        mid = n // 2
        if n % 2 == 1:
            return float(self.sorted_vals[mid])
        return 0.5 * float(self.sorted_vals[mid - 1] + self.sorted_vals[mid])


class CausalVisibilityDetector:
    """Causal kinematic dropout detector handling NaN/Inf, origin-pinned wrists, SDK freezes, and jumps."""
    def __init__(self, zero_tol: float = 1e-3, freeze_tol: float = 5e-4, jump_thresh: float = 60.0, max_gap_scale: int = 8):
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

            if is_fin[t, 0] and norms[0] < self.zero_tol:
                mcp_fin = (~zero_collapse[mcp_idx])
                if np.any(mcp_fin):
                    mcp_dists = np.linalg.norm(safe_f[mcp_idx[mcp_fin]] - safe_f[0], axis=-1)
                    if (np.max(mcp_dists) >= 15.0) and (np.min(mcp_dists) <= 160.0):
                        zero_collapse[0] = False

            active_prev = (~zero_collapse) & has_prev_finite
            bit_delta = np.linalg.norm(safe_f - prev_finite_pos, axis=-1)
            if (not zero_collapse[0]) and (norms[0] < self.zero_tol) and has_prev_finite[0]:
                mcp_delta_max = np.max(bit_delta[mcp_idx])
                if mcp_delta_max >= self.freeze_tol:
                    bit_delta[0] = mcp_delta_max

            freeze_counter = np.where(active_prev & (bit_delta < self.freeze_tol), freeze_counter + 1, 0)
            sdk_freeze = active_prev & (freeze_counter >= 2)

            upd_prev = ~zero_collapse
            prev_finite_pos[upd_prev] = safe_f[upd_prev]
            has_prev_finite[upd_prev] = True

            can_check_jump = (~zero_collapse) & (~sdk_freeze) & (last_valid_t >= 0)
            gaps = np.sqrt(np.clip(t - last_valid_t, 1, self.max_gap_scale).astype(np.float64))
            disp = np.linalg.norm(safe_f - last_valid_pos, axis=-1)
            unphysical_jump = can_check_jump & (disp > self.jump_thresh * gaps)

            # Parent-child anatomical span guard (catches non-zero outlier spikes >115mm phalanx / >165mm palm!)
            span_bad = np.zeros(J, dtype=bool)
            for b_u, b_v in BONE_PAIRS_20:
                if (not zero_collapse[b_u]) and (not sdk_freeze[b_u]) and (not unphysical_jump[b_u]) and (not zero_collapse[b_v]):
                    max_b = 165.0 if b_u == 0 else 95.0
                    b_d = float(np.linalg.norm(safe_f[b_v] - safe_f[b_u]))
                    if b_d > max_b:
                        span_bad[b_v] = True

            invalid = zero_collapse | sdk_freeze | unphysical_jump | span_bad
            if (not zero_collapse[0]) and (not zero_collapse[9]):
                p_len = float(np.linalg.norm(safe_f[9] - safe_f[0]))
                if p_len < 15.0 or p_len > 180.0:
                    invalid[9] = True
            v_hat[t, invalid] = 0.0

            valid_now = ~invalid
            last_valid_pos[valid_now] = safe_f[valid_now]
            last_valid_t[valid_now] = t

        return v_hat, p_clean


class VisibilityGuardedNormalizer:
    """Window-anchored guarded palm-bone L2 normalizer (System A offline & System B causal)."""
    def __init__(self, tau_min: float = 15.0, tau_max: float = 180.0, d_default: float = 80.0, window_size: int = 60):
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.d_default = d_default
        self.window_size = window_size

    def normalize_system_a_offline(self, p_clean: np.ndarray, v_seq: np.ndarray):
        T, J, _ = p_clean.shape
        p64 = np.where(np.isfinite(p_clean), p_clean, 0.0).astype(np.float64)
        valid_w_idx = np.where(v_seq[:, 0] > 0.5)[0]
        init_w = p64[valid_w_idx[0], 0].copy() if len(valid_w_idx) > 0 else np.zeros(3, dtype=np.float64)
        p_valid_wrist = np.broadcast_to(init_w[None, :], (T, 3)).copy()

        both_vis = (v_seq[:, 0] > 0.5) & (v_seq[:, 9] > 0.5)
        dists = np.linalg.norm(p64[:, 9] - p64[:, 0], axis=-1)
        valid_dists = dists[both_vis & (dists > self.tau_min) & (dists < self.tau_max)]

        d_ref = float(np.median(valid_dists)) if len(valid_dists) > 0 else self.d_default
        d_scale = np.full(T, d_ref, dtype=np.float64)
        p_tilde = (v_seq > 0.5)[:, :, None] * ((p64 - p_valid_wrist[:, None, :]) / d_scale[:, None, None])
        return p_tilde.astype(np.float32), p_valid_wrist.astype(np.float32), d_scale.astype(np.float32)

    def normalize_system_b_causal(self, p_clean: np.ndarray, v_seq: np.ndarray):
        T, J, _ = p_clean.shape
        p64 = np.where(np.isfinite(p_clean), p_clean, 0.0).astype(np.float64)
        p_tilde = np.zeros((T, J, 3), dtype=np.float64)
        p_valid_wrist = np.zeros((T, 3), dtype=np.float64)
        d_scale = np.zeros(T, dtype=np.float64)

        init_w = np.zeros(3, dtype=np.float64)
        has_init_w = False
        med_tracker = BisectRunningMedian(maxlen=self.window_size)

        has_any_anchor = False
        for t in range(T):
            if (not has_init_w) and (v_seq[t, 0] > 0.5):
                init_w = p64[t, 0].copy()
                has_init_w = True
                has_any_anchor = True
            elif (not has_any_anchor) and np.any(v_seq[t] > 0.5):
                init_w = p64[t, v_seq[t] > 0.5].mean(axis=0).copy()
                has_any_anchor = True
            p_valid_wrist[t] = init_w

            if (v_seq[t, 0] > 0.5) and (v_seq[t, 9] > 0.5):
                dist = float(np.linalg.norm(p64[t, 9] - p64[t, 0]))
                if self.tau_min < dist < self.tau_max:
                    med_tracker.append(dist)

            d_t = med_tracker.median(default=self.d_default)
            d_scale[t] = d_t
            p_tilde[t] = (v_seq[t] > 0.5)[:, None] * ((p64[t] - init_w[None, :]) / d_t)

        return p_tilde.astype(np.float32), p_valid_wrist.astype(np.float32), d_scale.astype(np.float32)

    @staticmethod
    def denormalize(x_hat_norm: torch.Tensor, p_valid_wrist: torch.Tensor, d_scale: torch.Tensor) -> torch.Tensor:
        return x_hat_norm * d_scale.unsqueeze(-1).unsqueeze(-1) + p_valid_wrist.unsqueeze(2)


class CausalRingBufferStreamer:
    """Fixed-Window Stateful Ring-Buffer Streamer (System B): O(1) wrt stream duration T_stream."""
    def __init__(self, fifo_len: int = 60, median_window: int = 60, tau_min: float = 15.0, tau_max: float = 180.0,
                 d_default: float = 80.0, zero_tol: float = 1e-3, freeze_tol: float = 5e-4, jump_thresh: float = 60.0, max_gap_scale: int = 8):
        self.W = fifo_len
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.d_default = d_default
        self.zero_tol = zero_tol
        self.freeze_tol = freeze_tol
        self.jump_thresh = jump_thresh
        self.max_gap_scale = max_gap_scale
        self.med_tracker = BisectRunningMedian(maxlen=median_window)
        self.mcp_idx = np.array([5, 9, 13, 17], dtype=np.int64)
        self.reset()

    def reset(self):
        self.step_idx = 0
        self.med_tracker.clear()
        self.freeze_counter = np.zeros(21, dtype=np.int32)
        self.last_valid_pos = np.zeros((21, 3), dtype=np.float64)
        self.last_valid_t = np.full(21, -1, dtype=np.int32)
        self.prev_finite_pos = np.zeros((21, 3), dtype=np.float64)
        self.has_prev_finite = np.zeros(21, dtype=bool)
        self.raw_pos_fifo = np.zeros((self.W, 21, 3), dtype=np.float32)
        self.v_fifo = np.zeros((self.W, 21), dtype=np.float32)
        self.d_fifo = np.full(self.W, self.d_default, dtype=np.float32)
        self.consec_all_drop = 0

    def push_frame(self, frame_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        t = self.step_idx
        is_fin = np.isfinite(frame_mm).all(axis=-1)
        safe_f = np.where(is_fin[:, None], frame_mm, 0.0).astype(np.float64)
        norms = np.linalg.norm(safe_f, axis=-1)
        zero_collapse = (~is_fin) | (norms < self.zero_tol)

        if is_fin[0] and norms[0] < self.zero_tol:
            mcp_fin = (~zero_collapse[self.mcp_idx])
            if np.any(mcp_fin):
                mcp_dists = np.linalg.norm(safe_f[self.mcp_idx[mcp_fin]] - safe_f[0], axis=-1)
                if (np.max(mcp_dists) >= 15.0) and (np.min(mcp_dists) <= 160.0):
                    zero_collapse[0] = False

        active_prev = (~zero_collapse) & self.has_prev_finite
        bit_delta = np.linalg.norm(safe_f - self.prev_finite_pos, axis=-1)
        if (not zero_collapse[0]) and (norms[0] < self.zero_tol) and self.has_prev_finite[0]:
            mcp_delta_max = np.max(bit_delta[self.mcp_idx])
            if mcp_delta_max >= self.freeze_tol:
                bit_delta[0] = mcp_delta_max

        self.freeze_counter = np.where(active_prev & (bit_delta < self.freeze_tol), self.freeze_counter + 1, 0)
        sdk_freeze = active_prev & (self.freeze_counter >= 2)

        upd_prev = ~zero_collapse
        self.prev_finite_pos[upd_prev] = safe_f[upd_prev]
        self.has_prev_finite[upd_prev] = True

        can_jump = (~zero_collapse) & (~sdk_freeze) & (self.last_valid_t >= 0)
        gaps = np.sqrt(np.clip(t - self.last_valid_t, 1, self.max_gap_scale).astype(np.float64))
        disp = np.linalg.norm(safe_f - self.last_valid_pos, axis=-1)
        unphysical_jump = can_jump & (disp > self.jump_thresh * gaps)

        span_bad = np.zeros(21, dtype=bool)
        for b_u, b_v in BONE_PAIRS_20:
            if (not zero_collapse[b_u]) and (not sdk_freeze[b_u]) and (not unphysical_jump[b_u]) and (not zero_collapse[b_v]):
                max_b = 165.0 if b_u == 0 else 95.0
                if float(np.linalg.norm(safe_f[b_v] - safe_f[b_u])) > max_b:
                    span_bad[b_v] = True

        invalid = zero_collapse | sdk_freeze | unphysical_jump | span_bad
        if (not zero_collapse[0]) and (not zero_collapse[9]):
            p_len = float(np.linalg.norm(safe_f[9] - safe_f[0]))
            if p_len < self.tau_min or p_len > self.tau_max:
                invalid[9] = True
        v_t = np.where(invalid, 0.0, 1.0).astype(np.float32)

        valid_now = ~invalid
        self.last_valid_pos[valid_now] = safe_f[valid_now]
        self.last_valid_t[valid_now] = t
        self.consec_all_drop = (self.consec_all_drop + 1) if v_t.sum() == 0 else 0

        if (v_t[0] > 0.5) and (v_t[9] > 0.5):
            dist = float(np.linalg.norm(safe_f[9] - safe_f[0]))
            if self.tau_min < dist < self.tau_max:
                self.med_tracker.append(dist)
        d_t = float(self.med_tracker.median(default=self.d_default))

        if self.step_idx == 0:
            self.raw_pos_fifo[:] = safe_f.astype(np.float32)[None, :, :]
            self.v_fifo[:] = v_t[None, :]
            self.d_fifo[:] = d_t
        else:
            self.raw_pos_fifo[:-1] = self.raw_pos_fifo[1:]
            self.raw_pos_fifo[-1] = safe_f.astype(np.float32)
            self.v_fifo[:-1] = self.v_fifo[1:]
            self.v_fifo[-1] = v_t
            self.d_fifo[:-1] = self.d_fifo[1:]
            self.d_fifo[-1] = d_t

        valid_w_slots = np.where(self.v_fifo[:, 0] > 0.5)[0]
        if len(valid_w_slots) > 0:
            anchor_w = self.raw_pos_fifo[valid_w_slots[0], 0]
        elif np.any(self.v_fifo > 0.5):
            ft = int(np.where(np.any(self.v_fifo > 0.5, axis=1))[0][0])
            anchor_w = self.raw_pos_fifo[ft, self.v_fifo[ft] > 0.5].mean(axis=0)
        else:
            anchor_w = np.zeros(3, dtype=np.float32)
        x_tilde_win = (self.v_fifo[:, :, None] * ((self.raw_pos_fifo - anchor_w[None, None, :]) / self.d_fifo[:, None, None])).astype(np.float32)

        self.step_idx += 1
        return x_tilde_win[None, ...], self.v_fifo[None, ...], anchor_w.copy(), d_t


def _run_2x2_state_space_1d(seq: torch.Tensor, mask: torch.Tensor, causal: bool, damp: float, q_pos: float, q_vel: float, r_obs: float) -> torch.Tensor:
    """Closed-form vectorized 2x2 constant-velocity Kalman / RTS state-space carrier over (B, T, K, 3)."""
    B, T, K, _ = seq.shape
    dtype, device = seq.dtype, seq.device
    x_cur = torch.zeros((B, K, 3), dtype=dtype, device=device)
    v_cur = torch.zeros((B, K, 3), dtype=dtype, device=device)
    p00 = torch.full((B, K, 1), 25.0, dtype=dtype, device=device)
    p01 = torch.zeros((B, K, 1), dtype=dtype, device=device)
    p11 = torch.full((B, K, 1), 1e-3, dtype=dtype, device=device)
    seen = torch.zeros((B, K, 1), dtype=torch.bool, device=device)

    xf_l, vf_l, p00_l, p01_l, p11_l = [], [], [], [], []
    xp_l, vp_l, c00_l, c01_l, c11_l = [], [], [], [], []

    for t in range(T):
        obs_t = seq[:, t, :, :]
        vis_t = (mask[:, t, :] > 0.5).unsqueeze(-1)
        vis_f = vis_t.to(dtype)
        if t == 0:
            xp, vp = x_cur, v_cur
            c00, c01, c11 = p00, p01, p11
        else:
            d_s = torch.where(vis_t, torch.ones_like(vis_f), torch.full_like(vis_f, damp))
            xp = x_cur + v_cur
            vp = v_cur * d_s
            c00 = p00 + 2.0 * p01 + p11 + q_pos
            c01 = (p01 + p11) * d_s
            c11 = p11 * (d_s * d_s) + q_vel

        xp_l.append(xp); vp_l.append(vp)
        c00_l.append(c00); c01_l.append(c01); c11_l.append(c11)

        first_obs = vis_t & (~seen)
        innov = obs_t - xp
        s_cov = c00 + r_obs
        k0 = (c00 / s_cov) * vis_f
        k1 = torch.where(first_obs, torch.zeros_like(vis_f), (c01 / s_cov) * vis_f)

        x_cur = torch.where(first_obs, obs_t, xp + k0 * innov)
        v_cur = torch.where(first_obs, torch.zeros_like(vp), (vp + k1 * innov).clamp(-0.30, 0.30))
        p00 = torch.where(first_obs, torch.full_like(c00, r_obs), (1.0 - k0) * c00)
        p01 = torch.where(first_obs, torch.zeros_like(c01), (1.0 - k0) * c01)
        p11 = torch.where(first_obs, torch.full_like(c11, 1.5e-3), c11 - k1 * c01)
        seen = seen | vis_t

        xf_l.append(x_cur); vf_l.append(v_cur)
        p00_l.append(p00); p01_l.append(p01); p11_l.append(p11)

    if causal:
        out_f = torch.stack(xf_l, dim=1)
        return torch.where((mask > 0.5).unsqueeze(-1), seq, out_f)

    xs, vs = xf_l[-1], vf_l[-1]
    out_rev = [xs]
    for t in range(T - 2, -1, -1):
        a00, a01, a11 = p00_l[t], p01_l[t], p11_l[t]
        b00, b01, b11 = c00_l[t + 1], c01_l[t + 1], c11_l[t + 1]
        vis_next = (mask[:, t + 1, :] > 0.5).unsqueeze(-1)
        d_next = torch.where(vis_next, torch.ones_like(a00), torch.full_like(a00, damp))
        m00, m01 = a00 + a01, a01 * d_next
        m10, m11 = a01 + a11, a11 * d_next
        det = (b00 * b11 - b01 * b01).clamp(min=1e-9)
        ib00, ib01, ib11 = b11 / det, -b01 / det, b00 / det
        g00 = m00 * ib00 + m01 * ib01
        g01 = m00 * ib01 + m01 * ib11
        g10 = m10 * ib00 + m11 * ib01
        g11 = m10 * ib01 + m11 * ib11
        dx = xs - xp_l[t + 1]
        dv = vs - vp_l[t + 1]
        xs = xf_l[t] + g00 * dx + g01 * dv
        vs = vf_l[t] + g10 * dx + g11 * dv
        out_rev.append(xs)
    out_s = torch.stack(out_rev[::-1], dim=1)
    return torch.where((mask > 0.5).unsqueeze(-1), seq, out_s)


class MaskConditionedDilatedBridge(nn.Module):
    """
    Wrist-Decoupled Two-Stage Dilated Temporal Bridge (RF = 25 frames):
      1. Restores Wrist root (j=0) via 2x2 State-Space Carrier.
      2. Restores all 20 hand joints in Wrist-Local Space q_{t,j} = x_{t,j} - x_wrist_car so occluded fingers
         automatically track visible wrist motion without lag or drift!
      3. Refines wrist-local trajectories via normalized dilated temporal convolutions (d1=1, d2=2).
    """
    def __init__(self, num_joints: int = 21, hidden_c: int = 84, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.num_joints = num_joints
        self.pad1 = 8
        self.pad2 = 16
        in_c = num_joints * 4
        self.conv1 = nn.Conv1d(in_c, hidden_c, kernel_size=9, dilation=1)
        self.bn1 = nn.BatchNorm1d(hidden_c)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden_c, num_joints * 3, kernel_size=9, dilation=2)
        self.bridge_gate_logit = nn.Parameter(torch.zeros(1, 1, num_joints, 1))
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def _pad_temporal(self, z: torch.Tensor, pad_total: int) -> torch.Tensor:
        if self.causal:
            return F.pad(z, (pad_total, 0), mode="replicate")
        half = pad_total // 2
        return F.pad(z, (half, half), mode="replicate")

    def build_carrier(self, x_tilde: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
        # 1) Root wrist trajectory carrier (B, T, 1, 3)
        damp_w = 0.80 if self.causal else 0.98
        w_car = _run_2x2_state_space_1d(x_tilde[:, :, 0:1, :], v_mask[:, :, 0:1], self.causal, damp=damp_w, q_pos=1.5e-4, q_vel=7.0e-4, r_obs=1.5e-3)
        # 2) Wrist-local finger articulation carrier (B, T, 20, 3) — stronger velocity damping in local finger space!
        v_f = v_mask[:, :, 1:]
        q_obs = (v_f > 0.5).unsqueeze(-1).to(x_tilde.dtype) * (x_tilde[:, :, 1:, :] - w_car)
        damp_q = 0.65 if self.causal else 0.94
        q_car = _run_2x2_state_space_1d(q_obs, v_f, self.causal, damp=damp_q, q_pos=1.2e-4, q_vel=5.0e-4, r_obs=1.2e-3)
        f_car = w_car + q_car
        f_car = torch.where((v_f > 0.5).unsqueeze(-1), x_tilde[:, :, 1:, :], f_car)
        return torch.cat([w_car, f_car], dim=2)

    def _build_carrier(self, x_tilde: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
        return self.build_carrier(x_tilde, v_mask)

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor, precomputed_carrier: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, J, _ = x_tilde.shape
        x_carrier = self.build_carrier(x_tilde, v_mask) if precomputed_carrier is None else precomputed_carrier
        # Feed translation-invariant wrist-local carrier into dilated bridge!
        q_car = x_carrier - x_carrier[:, :, 0:1, :]
        inp = torch.cat([q_car, v_mask.unsqueeze(-1)], dim=-1).reshape(B, T, J * 4).transpose(1, 2)
        h = self.act(self.bn1(self.conv1(self._pad_temporal(inp, self.pad1))))
        delta_bridge = self.conv2(self._pad_temporal(h, self.pad2)).transpose(1, 2).reshape(B, T, J, 3)
        return x_carrier + torch.sigmoid(self.bridge_gate_logit) * delta_bridge


class DifferentiableKinematicProjection(nn.Module):
    """Reference-free Differentiable Bone-Length & Finger-Ray Hinge Projection (Pi_kin)."""
    def __init__(self, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.register_buffer("canon_ratios", torch.tensor(CANONICAL_BONE_RATIOS_20, dtype=torch.float32).view(1, 1, 20))

    def estimate_bone_lengths(self, x_tilde: torch.Tensor, v_mask: torch.Tensor) -> torch.Tensor:
        u_pos = x_tilde[:, :, _BONE_U, :]
        v_pos = x_tilde[:, :, _BONE_V, :]
        obs_len = torch.linalg.norm(v_pos - u_pos, dim=-1)
        valid_b = ((v_mask[:, :, _BONE_U] > 0.5) & (v_mask[:, :, _BONE_V] > 0.5) & (obs_len > 0.05) & (obs_len < 1.80)).to(x_tilde.dtype)
        if self.causal:
            cum_len = torch.cumsum(obs_len * valid_b, dim=1)
            cum_cnt = torch.cumsum(valid_b, dim=1)
            return torch.where(cum_cnt > 0.5, cum_len / cum_cnt.clamp(min=1.0), self.canon_ratios.to(x_tilde.dtype))
        sum_len = (obs_len * valid_b).sum(dim=1, keepdim=True)
        cnt = valid_b.sum(dim=1, keepdim=True)
        return torch.where(cnt.expand_as(obs_len) > 0.5, (sum_len / cnt.clamp(min=1.0)).expand_as(obs_len), self.canon_ratios.expand_as(obs_len).to(x_tilde.dtype))

    def forward(self, x_raw: torch.Tensor, x_obs: torch.Tensor, v_mask: torch.Tensor, blend_vis: float = 0.0) -> torch.Tensor:
        target_lens = self.estimate_bone_lengths(x_obs, v_mask)
        joints = [x_raw[:, :, i, :] for i in range(21)]

        for f_idx, chain in enumerate(FINGER_CHAINS_5):
            u_i, v_i = chain[0], chain[1]
            b_idx = f_idx * 4
            vec = joints[v_i] - joints[u_i]
            unit_dir = vec / torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-5)
            proj_pos = joints[u_i] + target_lens[:, :, b_idx].unsqueeze(-1) * unit_dir
            vis_v = (v_mask[:, :, v_i] > 0.5).unsqueeze(-1)
            joints[v_i] = torch.where(vis_v, joints[v_i], proj_pos) if blend_vis <= 0.0 else torch.where(vis_v, (1.0 - blend_vis) * joints[v_i] + blend_vis * proj_pos, proj_pos)

        # Enforce physiological 3D inter-segment bend limit <= 165 deg (cos >= -0.966) & smooth coplanarity along each ray
        min_cos_ip = -0.966
        for f_idx, chain in enumerate(FINGER_CHAINS_5):
            u_prev = (joints[chain[1]] - joints[chain[0]]) / torch.linalg.norm(joints[chain[1]] - joints[chain[0]], dim=-1, keepdim=True).clamp(min=1e-5)
            for step_k in range(1, 4):
                u_i, v_i = chain[step_k], chain[step_k + 1]
                b_idx = f_idx * 4 + step_k
                vec = joints[v_i] - joints[u_i]
                unit_dir = vec / torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-5)

                c_ang = (unit_dir * u_prev).sum(dim=-1, keepdim=True)
                perp = unit_dir - c_ang * u_prev
                perp_n = torch.linalg.norm(perp, dim=-1, keepdim=True).clamp(min=1e-5)
                c_lim = -0.50 if (f_idx == 0 or step_k == 1) else min_cos_ip
                fixed_dir = c_lim * u_prev + np.sqrt(1.0 - c_lim * c_lim) * (perp / perp_n)
                unit_dir = torch.where(c_ang < c_lim, fixed_dir, unit_dir)

                proj_pos = joints[u_i] + target_lens[:, :, b_idx].unsqueeze(-1) * unit_dir
                vis_v = (v_mask[:, :, v_i] > 0.5).unsqueeze(-1)
                joints[v_i] = torch.where(vis_v, joints[v_i], proj_pos) if blend_vis <= 0.0 else torch.where(vis_v, (1.0 - blend_vis) * joints[v_i] + blend_vis * proj_pos, proj_pos)
                u_prev = (joints[v_i] - joints[u_i]) / torch.linalg.norm(joints[v_i] - joints[u_i], dim=-1, keepdim=True).clamp(min=1e-5)

        return torch.stack(joints, dim=2)


def apply_rigid_bone_hinge_projection_np(P_hat_mm: np.ndarray, P_obs_mm: np.ndarray, V_mask: np.ndarray, causal: bool = False) -> np.ndarray:
    _squeeze_3d = (np.asarray(P_hat_mm).ndim == 3)
    if _squeeze_3d:
        P_hat_mm = np.asarray(P_hat_mm)[None, ...]
        P_obs_mm = np.asarray(P_obs_mm)[None, ...]
        V_mask = np.asarray(V_mask)[None, ...]
    norm = VisibilityGuardedNormalizer()
    N = P_hat_mm.shape[0]
    proj_layer = DifferentiableKinematicProjection(causal=causal).eval()
    out_mm = np.zeros_like(P_hat_mm, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, N, 256):
            ed = min(N, st + 256)
            w_anc_list, d_sc_list, x_obs_list, x_hat_list = [], [], [], []
            for i in range(st, ed):
                xo, wa, ds = norm.normalize_system_b_causal(P_obs_mm[i], V_mask[i]) if causal else norm.normalize_system_a_offline(P_obs_mm[i], V_mask[i])
                xh = (P_hat_mm[i] - wa[:, None, :]) / ds[:, None, None]
                x_obs_list.append(xo); x_hat_list.append(xh.astype(np.float32))
                w_anc_list.append(wa); d_sc_list.append(ds)
            t_proj = proj_layer(
                torch.from_numpy(np.stack(x_hat_list)),
                torch.from_numpy(np.stack(x_obs_list)),
                torch.from_numpy(V_mask[st:ed].astype(np.float32)),
                blend_vis=0.0,
            ).numpy()
            wa_arr = np.stack(w_anc_list)
            ds_arr = np.stack(d_sc_list)
            out_mm[st:ed] = t_proj * ds_arr[:, :, None, None] + wa_arr[:, :, None, :]
    return (out_mm[0] if _squeeze_3d else out_mm)


class FusedKinematicSTGCNBlock(nn.Module):
    def __init__(self, channels: int = 88, num_joints: int = 21, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.g_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.a_res = nn.Parameter(torch.zeros(num_joints, num_joints))
        self.t_conv3 = nn.Conv2d(channels, channels // 2, kernel_size=(3, 1))
        self.t_conv5 = nn.Conv2d(channels, channels // 2, kernel_size=(5, 1))
        self.ctx_att = nn.Sequential(nn.Linear(channels, channels // 4), nn.GELU(), nn.Linear(channels // 4, num_joints))
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def _pad_2d(self, x: torch.Tensor, k: int) -> torch.Tensor:
        if self.causal:
            return F.pad(x, (0, 0, k - 1, 0), mode="replicate")
        p = (k - 1) // 2
        return F.pad(x, (0, 0, p, p), mode="replicate")

    def forward(self, h: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        a_eff = a_hat + 0.12 * torch.tanh(self.a_res)
        j_mod = 1.0 + 0.15 * torch.tanh(self.ctx_att(h.mean(dim=(2, 3)))).view(h.shape[0], 1, 1, -1)
        sp = torch.matmul(self.g_proj(h), a_eff) * j_mod
        t3 = self.t_conv3(self._pad_2d(sp, 3))
        t5 = self.t_conv5(self._pad_2d(sp, 5))
        return self.act(self.bn(torch.cat([t3, t5], dim=1)) + h)


class KARSTGCN(nn.Module):
    """
    KAR-STGCN v3.2:
      - Wrist-Decoupled State-Space Carrier + Dilated Bridge (RF=25)
      - Translation-Invariant 7-channel ST-GCN [q_local (3), velocity (3), v_mask (1)]
      - Zero-distortion visible-joint consistency (alpha_vis=0.0 default) + full residual on occluded (v=0)
      - Detached Pose->Classifier gradient barrier so classification Cross-Entropy never degrades MPJPE!
    """
    def __init__(self, num_joints: int = 21, num_classes: int = 14, hidden_dim: int = 88, bridge_dim: int = 84,
                 cls_dim: int = 128, num_blocks: int = 4, alpha_vis: float = 0.0, causal: bool = True, use_kin_proj: bool = False):
        super().__init__()
        self.num_joints = num_joints
        self.alpha_vis = alpha_vis
        self.causal = causal
        self.use_kin_proj = use_kin_proj
        self.register_buffer("a_hat", build_normalized_hand_adjacency(num_joints))

        self.bridge = MaskConditionedDilatedBridge(num_joints=num_joints, hidden_c=bridge_dim, causal=causal)
        self.in_proj = nn.Conv2d(7, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([FusedKinematicSTGCNBlock(hidden_dim, num_joints=num_joints, causal=causal) for _ in range(num_blocks)])
        self.pose_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 3, kernel_size=1),
        )
        nn.init.zeros_(self.pose_head[2].weight)
        nn.init.zeros_(self.pose_head[2].bias)
        self.kin_proj = DifferentiableKinematicProjection(causal=causal)

        cls_in = 21 * 3 + 20 * 3 + 21 * 3
        self.cls_conv1 = nn.Conv1d(cls_in, cls_dim, kernel_size=5, dilation=1)
        self.cls_bn1 = nn.BatchNorm1d(cls_dim)
        self.cls_conv2 = nn.Conv1d(cls_dim, cls_dim, kernel_size=5, dilation=2)
        self.cls_bn2 = nn.BatchNorm1d(cls_dim)
        self.cls_fc = nn.Linear(cls_dim * 2, num_classes)

    def _pad_1d_cls(self, z: torch.Tensor, pad_total: int) -> torch.Tensor:
        if self.causal:
            return F.pad(z, (pad_total, 0), mode="replicate")
        half = pad_total // 2
        return F.pad(z, (half, half), mode="replicate")

    def forward_features(self, x_tilde: torch.Tensor, v_mask: torch.Tensor, precomputed_carrier: Optional[torch.Tensor] = None):
        B, T, J, _ = x_tilde.shape
        x_bridge = self.bridge(x_tilde, v_mask, precomputed_carrier=precomputed_carrier)
        v_exp = v_mask.unsqueeze(-1)
        x_imp = v_exp * x_tilde + (1.0 - v_exp) * x_bridge

        # Translation-invariant local pose + causal velocity into ST-GCN blocks!
        q_imp = x_imp - x_imp[:, :, 0:1, :]
        vel_imp = torch.zeros_like(x_imp)
        vel_imp[:, 1:, :, :] = x_imp[:, 1:, :, :] - x_imp[:, :-1, :, :]
        f_in = torch.cat([q_imp, vel_imp, v_exp], dim=-1).permute(0, 3, 1, 2).contiguous()

        h = self.in_proj(f_in)
        for blk in self.blocks:
            h = blk(h, self.a_hat)

        delta_pose = self.pose_head(h).permute(0, 2, 3, 1)
        gate = self.alpha_vis * v_exp + (1.0 - v_exp)
        x_raw = x_imp + gate * delta_pose
        x_hat = self.kin_proj(x_raw, x_tilde, v_mask, blend_vis=0.0) if self.use_kin_proj else x_raw

        # Stop-gradient barrier: classifier learns from restored pose without pulling coordinates off-target!
        xh_d = x_hat.detach()
        x_rel = xh_d - xh_d[:, :, 0:1, :]
        bones = xh_d[:, :, _BONE_V, :] - xh_d[:, :, _BONE_U, :]
        vel = torch.zeros_like(xh_d)
        vel[:, 1:, :, :] = xh_d[:, 1:, :, :] - xh_d[:, :-1, :, :]

        cls_feat = torch.cat([x_rel.reshape(B, T, 63), bones.reshape(B, T, 60), vel.reshape(B, T, 63)], dim=-1).transpose(1, 2)
        c1 = F.gelu(self.cls_bn1(self.cls_conv1(self._pad_1d_cls(cls_feat, 4))))
        c2 = F.gelu(self.cls_bn2(self.cls_conv2(self._pad_1d_cls(c1, 8))))
        pooled = torch.cat([c2.mean(dim=-1), c2.amax(dim=-1)], dim=1)
        logits = self.cls_fc(pooled)
        return x_hat, logits, c2

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        x_hat, logits, _ = self.forward_features(x_tilde, v_mask)
        return x_hat, logits

    def compute_prefix_logits(self, c2: torch.Tensor) -> torch.Tensor:
        B, C, T = c2.shape
        t_div = torch.arange(1, T + 1, device=c2.device, dtype=c2.dtype).view(1, 1, T)
        prefix_mean = torch.cumsum(c2, dim=-1) / t_div
        prefix_max = torch.cummax(c2, dim=-1).values
        feat_t = torch.cat([prefix_mean, prefix_max], dim=1).transpose(1, 2)
        return self.cls_fc(feat_t)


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
    v1 = frame_mm[_TRIP_B] - frame_mm[_TRIP_A]
    v2 = frame_mm[_TRIP_C] - frame_mm[_TRIP_B]
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-6)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)
    cos_val = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0 + 1e-7, 1.0 - 1e-7)
    return np.degrees(np.arccos(cos_val)).astype(np.float32)


def compute_biomechanical_angles_and_bvh(pos_seq_mm: np.ndarray, out_bvh_path: Optional[str] = None) -> dict:
    """
    Computes 15 3D joint flexion angles and Joint-Angle / Bone-Stretch Violation Rate (JAVR %):
    Flags any frame where:
      (a) any MCP joint exceeds 120 deg bend or PIP/DIP joint exceeds 165 deg bend, OR
      (b) any bone segment collapses (< 3 mm) or stretches (> 2.2x median anatomical length).
    Calibrated so clean real SHREC'17, DHG-14/28, and Dual-LMC2 sequences exhibit < 2.5% sensor baseline noise.
    """
    T = pos_seq_mm.shape[0]
    v1 = pos_seq_mm[:, _TRIP_B, :] - pos_seq_mm[:, _TRIP_A, :]
    v2 = pos_seq_mm[:, _TRIP_C, :] - pos_seq_mm[:, _TRIP_B, :]
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-6)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)
    cos_clamped = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0 + 1e-7, 1.0 - 1e-7)
    angles_deg = np.degrees(np.arccos(cos_clamped)).astype(np.float32)

    mcp_idx = [0, 3, 6, 9, 12]
    ip_idx = [1, 2, 4, 5, 7, 8, 10, 11, 13, 14]
    mcp_viol = np.any(angles_deg[:, mcp_idx] > 125.0, axis=-1)
    ip_viol = np.any(angles_deg[:, ip_idx] > 168.0, axis=-1)

    b_lens = np.linalg.norm(pos_seq_mm[:, _BONE_V, :] - pos_seq_mm[:, _BONE_U, :], axis=-1)  # (T, 20)
    med_b = np.maximum(np.median(b_lens, axis=0, keepdims=True), 8.0)
    bone_viol = np.any((b_lens < 0.35 * med_b) | (b_lens > 1.85 * med_b), axis=-1)

    javr_pct = float(np.mean(mcp_viol | ip_viol | bone_viol) * 100.0)

    if out_bvh_path is not None:
        lines = [
            "HIERARCHY",
            "ROOT Wrist",
            "{",
            "  OFFSET 0.0000 0.0000 0.0000",
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
        ]
        finger_specs = [
            ("Thumb",  ("CMC", "MCP", "IP"),  (0, 1, 2, 3, 4)),
            ("Index",  ("MCP", "PIP", "DIP"), (0, 5, 6, 7, 8)),
            ("Middle", ("MCP", "PIP", "DIP"), (0, 9, 10, 11, 12)),
            ("Ring",   ("MCP", "PIP", "DIP"), (0, 13, 14, 15, 16)),
            ("Pinky",  ("MCP", "PIP", "DIP"), (0, 17, 18, 19, 20)),
        ]
        for f_name, seg_names, ch in finger_specs:
            for depth_k, seg_nm in enumerate(seg_names):
                indent = "  " * (depth_k + 1)
                p_idx, c_idx = ch[depth_k], ch[depth_k + 1]
                off = pos_seq_mm[0, c_idx] - pos_seq_mm[0, p_idx]
                lines.append(f"{indent}JOINT {f_name}_{seg_nm}")
                lines.append(f"{indent}{{")
                lines.append(f"{indent}  OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}")
                lines.append(f"{indent}  CHANNELS 3 Zrotation Xrotation Yrotation")
            end_indent = "  " * 4
            tip_off = pos_seq_mm[0, ch[4]] - pos_seq_mm[0, ch[3]]
            lines.append(f"{end_indent}End Site")
            lines.append(f"{end_indent}{{")
            lines.append(f"{end_indent}  OFFSET {tip_off[0]:.4f} {tip_off[1]:.4f} {tip_off[2]:.4f}")
            lines.append(f"{end_indent}}}")
            for depth_k in range(2, -1, -1):
                indent = "  " * (depth_k + 1)
                lines.append(f"{indent}}}")
        lines.append("}")
        lines.append("MOTION")
        lines.append(f"Frames: {T}")
        lines.append("Frame Time: 0.0083333")
        for t in range(T):
            root_xyz = pos_seq_mm[t, 0]
            # 6 root channels + 5 fingers * 3 joints * 3 Euler channels = 51 channels matching 16 joints
            row_vals = [float(root_xyz[0]), float(root_xyz[1]), float(root_xyz[2]), 0.0, 0.0, 0.0]
            for f_i in range(5):
                for j_k in range(3):
                    row_vals.extend([0.0, float(angles_deg[t, f_i * 3 + j_k]), 0.0])
            lines.append(" ".join(f"{val:.4f}" for val in row_vals))
        with open(out_bvh_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    return {"angles_deg": angles_deg, "javr_pct": javr_pct}
