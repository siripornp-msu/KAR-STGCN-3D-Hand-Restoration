# -*- coding: utf-8 -*-
"""
KAR-STGCN v6.0.0 — Standalone Mathematical, SO(3) Geodesic Filtering,
Deadzone-Gated Soft Kinematic Projection & Dual-Margin Statistical Core.
100% Edge-Case Guarded | Zero Legacy V3/V4/V5 File Dependencies.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn.functional as F

HAND_BONE_TREE: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
]

PARENT_BONE_IDX: List[int] = [
    -1, 0, 1, 2,
    -1, 4, 5, 6,
    -1, 8, 9, 10,
    -1, 12, 13, 14,
    -1, 16, 17, 18,
]


def kinematic_temporal_smoothness_loss(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    bone_edges: List[Tuple[int, int]] = HAND_BONE_TREE,
    lambda_bone: float = 0.50,
    lambda_vel: float = 0.35,
    lambda_acc: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """
    Eq. (9) V6 Complete Pose & Temporal Dynamics Loss:
      L_pose = SmoothL1(x_hat, x_gt) + lambda_bone * L_bone
             + lambda_vel * L_vel + lambda_acc * L_acc
    Guarded for T=1 and T=2 edge cases.
    """
    assert x_hat.shape == x_gt.shape and x_hat.ndim == 4, f"Expected (B,T,J,3), got {x_hat.shape}"
    _, T, _, C = x_hat.shape
    assert C == 3

    l_pos = F.smooth_l1_loss(x_hat, x_gt)

    u_idx = [e[0] for e in bone_edges]
    v_idx = [e[1] for e in bone_edges]
    d_hat = torch.linalg.norm(x_hat[:, :, v_idx, :] - x_hat[:, :, u_idx, :], dim=-1)
    d_gt = torch.linalg.norm(x_gt[:, :, v_idx, :] - x_gt[:, :, u_idx, :], dim=-1)
    l_bone = F.l1_loss(d_hat, d_gt)

    if T >= 2:
        vel_hat = x_hat[:, 1:, :, :] - x_hat[:, :-1, :, :]
        vel_gt = x_gt[:, 1:, :, :] - x_gt[:, :-1, :, :]
        l_vel = F.l1_loss(vel_hat, vel_gt)
    else:
        l_vel = torch.zeros((), dtype=x_hat.dtype, device=x_hat.device)

    if T >= 3:
        acc_hat = x_hat[:, 2:, :, :] - 2.0 * x_hat[:, 1:-1, :, :] + x_hat[:, :-2, :, :]
        acc_gt = x_gt[:, 2:, :, :] - 2.0 * x_gt[:, 1:-1, :, :] + x_gt[:, :-2, :, :]
        l_acc = F.l1_loss(acc_hat, acc_gt)
    else:
        l_acc = torch.zeros((), dtype=x_hat.dtype, device=x_hat.device)

    l_total = l_pos + lambda_bone * l_bone + lambda_vel * l_vel + lambda_acc * l_acc
    return {"total": l_total, "pos": l_pos, "bone": l_bone, "vel": l_vel, "acc": l_acc}


def quat_normalize_safe(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(norm > eps, q / np.maximum(norm, eps), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))


def quat_from_two_vectors_safe(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    u_n = np.linalg.norm(u, axis=-1, keepdims=True)
    v_n = np.linalg.norm(v, axis=-1, keepdims=True)
    valid = (u_n[..., 0] > eps) & (v_n[..., 0] > eps)

    u_unit = np.where(u_n > eps, u / np.maximum(u_n, eps), np.array([0.0, 1.0, 0.0]))
    v_unit = np.where(v_n > eps, v / np.maximum(v_n, eps), np.array([0.0, 1.0, 0.0]))

    dot = np.clip(np.sum(u_unit * v_unit, axis=-1), -1.0, 1.0)
    cross = np.cross(u_unit, v_unit)

    q = np.zeros(u.shape[:-1] + (4,), dtype=np.float64)
    q[..., 0] = 1.0 + dot
    q[..., 1:] = cross

    anti = dot < (-1.0 + 1e-6)
    if np.any(anti):
        u_anti = u_unit[anti]
        abs_u = np.abs(u_anti)
        basis = np.zeros_like(u_anti)
        min_axis = np.argmin(abs_u, axis=-1)
        basis[np.arange(len(u_anti)), min_axis] = 1.0
        ortho_axis = np.cross(u_anti, basis)
        ortho_axis /= np.maximum(np.linalg.norm(ortho_axis, axis=-1, keepdims=True), eps)
        q[anti, 0] = 0.0
        q[anti, 1:] = ortho_axis

    q = quat_normalize_safe(q, eps=eps)
    if np.any(~valid):
        q[~valid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q


def quat_slerp_antipodal_safe(q0: np.ndarray, q1: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    q0 = quat_normalize_safe(q0)
    q1 = quat_normalize_safe(q1)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = np.where(dot < 0.0, -q1, q1)
    dot_pos = np.clip(np.abs(dot), 0.0, 1.0)

    alpha_arr = np.asarray(alpha, dtype=np.float64)
    if alpha_arr.ndim < dot_pos.ndim:
        alpha_arr = np.expand_dims(alpha_arr, axis=-1)

    theta = np.arccos(dot_pos)
    sin_theta = np.sin(theta)
    near_linear = sin_theta < 1e-5

    w0 = np.where(near_linear, 1.0 - alpha_arr, np.sin((1.0 - alpha_arr) * theta) / np.maximum(sin_theta, 1e-8))
    w1 = np.where(near_linear, alpha_arr, np.sin(alpha_arr * theta) / np.maximum(sin_theta, 1e-8))
    return quat_normalize_safe(w0 * q0 + w1 * q1_aligned)


def causal_so3_one_euro_quat_filter(
    q_seq: np.ndarray,
    fps: float,
    min_cutoff: float = 1.6,
    beta: float = 0.25,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    T = q_seq.shape[0]
    if T <= 1:
        return quat_normalize_safe(q_seq.copy())

    dt = 1.0 / max(float(fps), 1.0)

    def smoothing_alpha(cutoff_hz: np.ndarray | float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff_hz, 1e-4))
        return 1.0 / (1.0 + tau / dt)

    q_filt = np.zeros_like(q_seq, dtype=np.float64)
    q_filt[0] = quat_normalize_safe(q_seq[0])
    omega_hat = np.zeros(q_seq.shape[1:-1], dtype=np.float64)
    a_d = smoothing_alpha(d_cutoff)

    for t in range(1, T):
        q_prev = q_filt[t - 1]
        q_curr = quat_normalize_safe(q_seq[t])
        dot = np.sum(q_prev * q_curr, axis=-1)
        q_curr = np.where(dot[..., None] < 0.0, -q_curr, q_curr)
        dot_abs = np.clip(np.abs(dot), 0.0, 1.0)

        omega = (2.0 * np.arccos(dot_abs)) / dt
        omega_hat = a_d * omega + (1.0 - a_d) * omega_hat

        cutoff = min_cutoff + beta * omega_hat
        alpha_t = smoothing_alpha(cutoff)
        q_filt[t] = quat_slerp_antipodal_safe(q_prev, q_curr, alpha_t)

    return q_filt


def offline_so3_bidirectional_quat_smoother(q_seq: np.ndarray, passes: int = 2, alpha: float = 0.48) -> np.ndarray:
    if q_seq.shape[0] <= 2:
        return quat_normalize_safe(q_seq.copy())
    q_cur = quat_normalize_safe(q_seq.copy())
    for _ in range(passes):
        q_fwd = q_cur.copy()
        for t in range(1, len(q_cur)):
            q_fwd[t] = quat_slerp_antipodal_safe(q_fwd[t - 1], q_cur[t], alpha)
        q_bwd = q_cur.copy()
        for t in range(len(q_cur) - 2, -1, -1):
            q_bwd[t] = quat_slerp_antipodal_safe(q_bwd[t + 1], q_cur[t], alpha)
        q_cur = quat_slerp_antipodal_safe(q_fwd, q_bwd, 0.5)
    return q_cur


def deadzone_soft_kinematic_projection(
    p_hat: np.ndarray,
    l_ref: np.ndarray,
    bone_tree: List[Tuple[int, int]] = HAND_BONE_TREE,
    tau_dead: float = 0.08,
    gamma: float = 0.65,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Continuous Deadzone-Gated Soft Kinematic Projection (Pi_kin^{tau, gamma}).
    Preserves exact model positions within +/- tau_dead tolerance and smoothly relaxes extreme bone stretch/collapse.
    """
    p_out = np.array(p_hat, dtype=np.float64, copy=True)
    for e_idx, (u, v) in enumerate(bone_tree):
        vec = p_out[..., v, :] - p_out[..., u, :]
        cur_len = np.linalg.norm(vec, axis=-1)
        ref_len = np.maximum(l_ref[..., e_idx], eps)

        lo = (1.0 - tau_dead) * ref_len
        hi = (1.0 + tau_dead) * ref_len
        clamped_len = np.clip(cur_len, lo, hi)
        target_len = (1.0 - gamma) * cur_len + gamma * clamped_len

        unit_dir = np.where(
            cur_len[..., None] > eps,
            vec / np.maximum(cur_len[..., None], eps),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
        p_out[..., v, :] = p_out[..., u, :] + unit_dir * target_len[..., None]
    return p_out


def so3_filter_cartesian_preserving_lengths(
    P_seq: np.ndarray,
    fps: float,
    causal: bool,
    min_cutoff: float = 1.6,
    beta: float = 0.18,
) -> np.ndarray:
    """
    Filters 20 local bone orientations on SO(3) (strictly causal 1-Euro SLERP or zero-phase offline SLERP)
    with matched root & bone-length continuity, eliminating post-IK Euler spikes/jitter across ALL methods fairly.
    """
    N, T, _, _ = P_seq.shape
    P_out = np.empty_like(P_seq, dtype=np.float64)
    u_idx = [u for u, _ in HAND_BONE_TREE]
    v_idx = [v for _, v in HAND_BONE_TREE]

    for i in range(N):
        seq = P_seq[i].astype(np.float64)
        vecs = seq[:, v_idx, :] - seq[:, u_idx, :]
        lens = np.linalg.norm(vecs, axis=-1, keepdims=True)
        dirs = np.where(lens > 1e-8, vecs / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))

        ref_y = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float64), dirs.shape)
        q_bone = quat_from_two_vectors_safe(ref_y, dirs)
        for t in range(1, T):
            dot = np.sum(q_bone[t - 1] * q_bone[t], axis=-1, keepdims=True)
            q_bone[t] = np.where(dot < 0.0, -q_bone[t], q_bone[t])

        if causal:
            q_smooth = causal_so3_one_euro_quat_filter(q_bone, fps=fps, min_cutoff=min_cutoff, beta=beta)
            w_smooth = seq[:, 0, :].copy()
            l_smooth = lens[..., 0].copy()
            dt = 1.0 / max(fps, 1.0)
            for t in range(1, T):
                w_spd = np.linalg.norm(seq[t, 0] - w_smooth[t - 1]) / dt
                fc_w = min_cutoff + 0.015 * w_spd
                aw = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * fc_w)) / dt)
                w_smooth[t] = aw * seq[t, 0] + (1.0 - aw) * w_smooth[t - 1]
                l_smooth[t] = 0.35 * lens[t, :, 0] + 0.65 * l_smooth[t - 1]
        else:
            q_smooth = offline_so3_bidirectional_quat_smoother(q_bone, passes=2, alpha=0.45)
            w_smooth = seq[:, 0, :].copy()
            l_smooth = lens[..., 0].copy()
            if T >= 3:
                w_smooth[1:-1] = 0.25 * seq[:-2, 0] + 0.50 * seq[1:-1, 0] + 0.25 * seq[2:, 0]
                l_smooth[1:-1] = 0.25 * lens[:-2, :, 0] + 0.50 * lens[1:-1, :, 0] + 0.25 * lens[2:, :, 0]

        w_q = q_smooth[..., 0:1]
        xyz_q = q_smooth[..., 1:4]
        t_v = 2.0 * np.cross(xyz_q, ref_y)
        d_smooth = ref_y + w_q * t_v + np.cross(xyz_q, t_v)
        d_smooth /= np.maximum(np.linalg.norm(d_smooth, axis=-1, keepdims=True), 1e-8)

        p_rec = np.zeros_like(seq)
        p_rec[:, 0, :] = w_smooth
        for b_i, (u, v) in enumerate(HAND_BONE_TREE):
            p_rec[:, v, :] = p_rec[:, u, :] + d_smooth[:, b_i, :] * l_smooth[:, b_i : b_i + 1]
        P_out[i] = p_rec

    return P_out.astype(np.float32)


def dual_margin_subject_tost(
    kar_subj_seed: np.ndarray,
    base_subj_seed: np.ndarray,
    margins_mm: Tuple[float, float] = (0.50, 1.50),
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Aggregates across K seeds per independent subject FIRST (eliminating seed pseudoreplication),
    then computes paired t-test, Wilcoxon signed-rank, 95% CI, and Dual-Margin TOST verdicts.
    """
    k_arr = np.asarray(kar_subj_seed, dtype=np.float64)
    b_arr = np.asarray(base_subj_seed, dtype=np.float64)
    k_subj = k_arr.mean(axis=1) if k_arr.ndim == 2 else k_arr
    b_subj = b_arr.mean(axis=1) if b_arr.ndim == 2 else b_arr

    N = len(k_subj)
    df = N - 1
    diff = k_subj - b_subj
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(N)

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d

    if se_d < 1e-12:
        p_t = 1.0 if abs(mean_d) < 1e-12 else 0.0
        p_wilc = p_t
    else:
        _, p_t = stats.ttest_1samp(diff, 0.0)
        try:
            _, p_wilc = stats.wilcoxon(diff, zero_method="wilcox")
        except ValueError:
            p_wilc = 1.0

    out: Dict[str, object] = {
        "N_subjects": N,
        "kar_mean": float(np.mean(k_subj)),
        "kar_sd": float(np.std(k_subj, ddof=1)),
        "base_mean": float(np.mean(b_subj)),
        "base_sd": float(np.std(b_subj, ddof=1)),
        "delta_mean": mean_d,
        "delta_sd": sd_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_paired_t": float(p_t),
        "p_wilcoxon": float(p_wilc),
    }

    for m in margins_mm:
        if se_d < 1e-12:
            p_tost = 0.0 if abs(mean_d) < m else 1.0
        else:
            t_lower = (mean_d - (-m)) / se_d
            t_upper = (mean_d - (+m)) / se_d
            p_tost = max(1.0 - float(stats.t.cdf(t_lower, df)), float(stats.t.cdf(t_upper, df)))

        if ci_hi < -m and float(p_t) < alpha:
            verdict = f"KAR Superior (95% CI < -{m:.2f} mm)"
        elif ci_lo > +m and float(p_t) < alpha:
            verdict = f"Baseline Superior (95% CI > +{m:.2f} mm)"
        elif p_tost < alpha:
            verdict = f"Equivalent (+/-{m:.2f} mm)"
        elif float(p_t) < alpha and mean_d < 0:
            verdict = f"KAR Stat. Better (within {m:.2f} mm)"
        elif float(p_t) < alpha and mean_d > 0:
            verdict = f"Baseline Stat. Better (within {m:.2f} mm)"
        else:
            verdict = "No Stat. Diff."

        key = f"m_{str(m).replace('.', 'p')}"
        out[f"p_tost_{key}"] = float(p_tost)
        out[f"verdict_{key}"] = verdict

    return out
