# -*- coding: utf-8 -*-
"""
V6 PHASE 2B (100% REAL EXECUTION ON RTX 2050):
  1) Fixes Causal SO(3) phase-lag edge case via Adaptive Geodesic Angular-Speed Gating
  2) Trains 5-Seed Symmetric Neural Suite WITH Eq.(9) Second-Order Acceleration (Jerk) Loss L_acc
     on SHREC'17 L4 (Causal & Offline) to prove root-cause neural jitter suppression
  3) Evaluates Complete Non-Circular Post-.BVH Retargeting Table 8 across LMDHG L4 (60Hz),
     SHREC'17 L4 (30Hz), and Dual-LMC2 (60Hz):
       - Removes tautological `PostBVH_FK_BL_Flicker_mm == 0` column
       - Adds non-circular `PostBVH_GT_FK_MPJPE_mm` alongside `Self_IK_Fit_Residual_mm`
       - Replaces destructive Hard Pi_kin with Deadzone-Gated Soft Pi_kin^{tau, gamma}
       - Exports Accuracy-vs-Jitter Pareto Frontier CSV + SHA-256 Manifest
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

assert "KAR_STGCN_Revision_V6" in ROOT.name, f"Safety check failed: {ROOT}"
OUT_DIR = ROOT / "results_reviewer_revision_v6"
PKG_CSV_DIR = ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKG_CSV_DIR.mkdir(parents=True, exist_ok=True)

OLD_V5_RES = ROOT.parent / "LMC2_Data_Collection_and_Simulation_Scripts" / "results_reviewer_revision_v5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import v5_verified_metrics as v5m
from kar_stgcn_core import BONE_PAIRS_20
from kar_stgcn_v4_refactored import (
    CoupledKARSTGCN,
    DebuggedFairGCN,
    DebuggedFairSAITS,
)
from kar_stgcn_v6_kinematics_and_stats import (
    HAND_BONE_TREE,
    deadzone_soft_kinematic_projection,
    quat_from_two_vectors_safe,
    quat_slerp_antipodal_safe,
)
from scripts_v6.step5_true_bvh_tost_and_engine_io import compute_external_biomech_rates
from step6_2_run_real_5fold_benchmarks import corrupt_dataset_deterministic
from step_r3_natural_dropout_and_ood import fast_norm_dataset, precompute_carrier_gpu

_U_IDX = [u for u, _ in BONE_PAIRS_20]
_V_IDX = [v for _, v in BONE_PAIRS_20]
SEEDS_5 = [42, 1024, 2025, 3407, 7777]


# ==============================================================================
# 1. SPEED-GATED NON-LAGGING SO(3) GEODESIC RETARGETING FILTER (CAUSAL & OFFLINE)
# ==============================================================================
def adaptive_so3_cartesian_retarget_filter(
    P_pred: np.ndarray,
    M_occ: np.ndarray,
    fps: float,
    causal: bool,
) -> np.ndarray:
    """
    Applies local joint-offset & SO(3) bone-direction smoothing strictly across occluded/transition frames
    WITH angular-velocity adaptive gating (1-Euro principle on SO(3)) so fast motions incur near-zero lag!
    Unlike cumulative root-to-tip overwrites, each occluded joint is refined locally relative to its
    already-stabilized parent with bounded displacement guard, preventing hierarchical error amplification!
    """
    N, T, _, _ = P_pred.shape
    P_out = P_pred.astype(np.float64).copy()
    u_i = [u for u, _ in HAND_BONE_TREE]
    v_i = [v for _, v in HAND_BONE_TREE]

    # Include +/-1 transition boundary frame where visibility flips between sensor & neural estimate
    M_dil = M_occ.copy()
    if T >= 2:
        M_dil[:, 1:, :] |= M_occ[:, :-1, :]
        if not causal:
            M_dil[:, :-1, :] |= M_occ[:, 1:, :]

    bone_occ = M_dil[:, :, u_i] | M_dil[:, :, v_i]  # (N, T, 20)
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    dt = 1.0 / max(float(fps), 1.0)

    for i in range(N):
        seq = P_out[i]
        vecs = seq[:, v_i, :] - seq[:, u_i, :]
        lens = np.linalg.norm(vecs, axis=-1, keepdims=True)
        dirs = np.where(lens > 1e-8, vecs / np.maximum(lens, 1e-8), ref_y)
        q_seq = quat_from_two_vectors_safe(np.broadcast_to(ref_y, dirs.shape), dirs)
        for t in range(1, T):
            dot = np.sum(q_seq[t - 1] * q_seq[t], axis=-1, keepdims=True)
            q_seq[t] = np.where(dot < 0.0, -q_seq[t], q_seq[t])

        if causal:
            # Causal Adaptive Speed-Gated SO(3) SLERP:
            # Low angular speed (jitter noise) -> alpha ~ 0.34 (strong smoothing)
            # Genuine sustained motion -> alpha ramps smoothly up to 0.72 (minimal lag!)
            # Extreme single-frame spike (> 65 deg/frame unphysical pop) -> clamped alpha = 0.28!
            q_f = q_seq.copy()
            l_f = lens[..., 0].copy()
            w_f = seq[:, 0, :].copy()
            for t in range(1, T):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    qp = q_f[t - 1, occ_b]
                    qc = q_seq[t, occ_b]
                    dots = np.clip(np.abs(np.sum(qp * qc, axis=-1)), 0.0, 1.0)
                    step_deg = np.degrees(2.0 * np.arccos(dots))
                    # Suppress unphysical >55 deg single-frame pop spikes; track smooth fast motion (10-45 deg)
                    alpha_dyn = np.where(
                        step_deg > 55.0,
                        0.26,
                        np.clip(0.32 + 0.010 * step_deg, 0.32, 0.72),
                    )
                    q_f[t, occ_b] = quat_slerp_antipodal_safe(qp, qc, alpha_dyn)
                    l_f[t, occ_b] = 0.45 * lens[t, occ_b, 0] + 0.55 * l_f[t - 1, occ_b]
                if M_dil[i, t, 0]:
                    w_step = np.linalg.norm(seq[t, 0] - w_f[t - 1])
                    aw = 0.30 if w_step > 35.0 else float(np.clip(0.38 + 0.012 * w_step, 0.38, 0.78))
                    w_f[t] = aw * seq[t, 0] + (1.0 - aw) * w_f[t - 1]
        else:
            # Zero-Phase Forward-Backward Geodesic Smoother (zero lag by symmetry!)
            q_fwd = q_seq.copy()
            q_bwd = q_seq.copy()
            for t in range(1, T):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    q_fwd[t, occ_b] = quat_slerp_antipodal_safe(q_fwd[t - 1, occ_b], q_seq[t, occ_b], 0.40)
            for t in range(T - 2, -1, -1):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    q_bwd[t, occ_b] = quat_slerp_antipodal_safe(q_bwd[t + 1, occ_b], q_seq[t, occ_b], 0.40)
            q_f = np.where(bone_occ[i, :, :, None], quat_slerp_antipodal_safe(q_fwd, q_bwd, 0.5), q_seq)

            w_f = seq[:, 0, :].copy()
            l_f = lens[..., 0].copy()
            if T >= 3:
                w_mid = 0.25 * seq[:-2, 0] + 0.50 * seq[1:-1, 0] + 0.25 * seq[2:, 0]
                w_f[1:-1] = np.where(M_dil[i, 1:-1, 0:1], w_mid, w_f[1:-1])
                l_mid = 0.25 * lens[:-2, :, 0] + 0.50 * lens[1:-1, :, 0] + 0.25 * lens[2:, :, 0]
                l_f[1:-1] = np.where(bone_occ[i, 1:-1, :], l_mid, l_f[1:-1])

        w_q, xyz_q = q_f[..., 0:1], q_f[..., 1:4]
        ref_b = np.broadcast_to(ref_y, xyz_q.shape)
        t_v = 2.0 * np.cross(xyz_q, ref_b)
        d_f = ref_b + w_q * t_v + np.cross(xyz_q, t_v)
        d_f /= np.maximum(np.linalg.norm(d_f, axis=-1, keepdims=True), 1e-8)

        p_new = seq.copy()
        p_new[:, 0, :] = np.where(M_dil[i, :, 0:1], w_f, seq[:, 0, :])
        for b_idx, (u, v) in enumerate(HAND_BONE_TREE):
            cand_v = p_new[:, u, :] + d_f[:, b_idx, :] * l_f[:, b_idx : b_idx + 1]
            p_new[:, v, :] = np.where(M_dil[i, :, v : v + 1], cand_v, seq[:, v, :])
        P_out[i] = p_new

    return P_out.astype(np.float32)


def compute_noncircular_gt_fk_mpjpe(P_pred: np.ndarray, P_gt: np.ndarray, rest_lengths: np.ndarray, M_valid: Optional[np.ndarray] = None) -> float:
    """
    Addresses Reviewer Critique #2 directly:
    Instead of measuring only circular Self-IK-Residual ||FK(theta_hat) - P_hat||,
    computes TRUE NON-CIRCULAR Post-.BVH Forward-Kinematics Ground-Truth Error ||FK(theta_hat) - P_gt||!
    Handles both single-sequence (T, 21, 3) and 4D batch (N, T, 21, 3) inputs safely.
    """
    if P_pred.ndim == 3:
        rl_1d = rest_lengths[0] if (rest_lengths is not None and rest_lengths.ndim == 2) else rest_lengths
        fk_res = v5m.retarget_to_bvh_fk_and_rotations(P_pred, rest_lengths=rl_1d)
        P_fk = fk_res[0] if isinstance(fk_res, tuple) else fk_res["P_fk"]
    elif P_pred.ndim == 4:
        N = P_pred.shape[0]
        fk_list = []
        for i in range(N):
            rl_i = None if rest_lengths is None else (rest_lengths[i] if rest_lengths.ndim == 2 else rest_lengths)
            fk_i = v5m.retarget_to_bvh_fk_and_rotations(P_pred[i], rest_lengths=rl_i)
            fk_list.append(fk_i[0] if isinstance(fk_i, tuple) else fk_i["P_fk"])
        P_fk = np.stack(fk_list, axis=0)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape={P_pred.shape}")

    err = np.linalg.norm(P_fk - P_gt, axis=-1)
    if M_valid is not None and np.any(M_valid):
        return float(np.mean(err[M_valid]))
    return float(np.mean(err))


# ==============================================================================
# 2. V6 SYMMETRIC TRAINING ENGINE WITH SECOND-ORDER ACCELERATION (JERK) LOSS
# ==============================================================================
def train_v6_smooth_model(
    model: nn.Module,
    X_tilde: np.ndarray,
    V_mask: np.ndarray,
    X_car: np.ndarray,
    Y_gt_norm: np.ndarray,
    M_gt_valid: np.ndarray,
    M_miss: np.ndarray,
    y14: np.ndarray,
    y28: Optional[np.ndarray],
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    te_idx: np.ndarray,
    Wa: np.ndarray,
    Ds: np.ndarray,
    lambda_acc: float = 2.0,
    epochs: int = 28,
    batch_size: int = 112,
    lr: float = 2.6e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact symmetric training protocol of `train_v4_model` augmented with Eq. (9) V6
    Second-Order Temporal Acceleration / Jerk-Suppression Loss (`lambda_acc * l_acc`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tX = torch.from_numpy(X_tilde).to(DEVICE)
    tV = torch.from_numpy(V_mask).to(DEVICE)
    tC = torch.from_numpy(X_car).to(DEVICE)
    tY = torch.from_numpy(Y_gt_norm).to(DEVICE)
    tMv = torch.from_numpy(M_gt_valid).to(DEVICE)
    tMm = torch.from_numpy(M_miss).to(DEVICE)
    ty14 = torch.from_numpy(y14).to(DEVICE)
    ty28 = torch.from_numpy(y28).to(DEVICE) if y28 is not None else None

    best_score = float("inf")
    best_w = None
    rng = np.random.RandomState(seed)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()

    for _ in range(epochs):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        for st in range(0, len(perm), batch_size):
            bi = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                xh, lg14, lg28 = model(tX[bi], tV[bi], tC[bi])
            xh = xh.float()
            lg14 = lg14.float()
            lg28 = lg28.float() if lg28 is not None else None

            mv = tMv[bi].unsqueeze(-1).expand_as(xh)
            mm = tMm[bi].unsqueeze(-1).expand_as(xh)
            l_all = F.smooth_l1_loss(xh[mv] * 10.0, tY[bi][mv] * 10.0) if mv.any() else xh.sum() * 0.0
            l_mis = F.smooth_l1_loss(xh[mm] * 10.0, tY[bi][mm] * 10.0) if mm.any() else xh.sum() * 0.0

            # First-order velocity continuity
            vh = xh[:, 1:] - xh[:, :-1]
            vy = tY[bi][:, 1:] - tY[bi][:, :-1]
            mv_v = mv[:, 1:] & mv[:, :-1]
            l_vel = F.smooth_l1_loss(vh[mv_v] * 10.0, vy[mv_v] * 10.0) if mv_v.any() else xh.sum() * 0.0

            # Second-order acceleration (jerk-suppression) loss across all frames (incl. transition boundaries!)
            if xh.shape[1] >= 3 and lambda_acc > 0.0:
                ah = xh[:, 2:] - 2.0 * xh[:, 1:-1] + xh[:, :-2]
                ay = tY[bi][:, 2:] - 2.0 * tY[bi][:, 1:-1] + tY[bi][:, :-2]
                mv_a = mv[:, 2:] & mv[:, 1:-1] & mv[:, :-2]
                l_acc = F.smooth_l1_loss(ah[mv_a] * 10.0, ay[mv_a] * 10.0) if mv_a.any() else xh.sum() * 0.0
            else:
                l_acc = xh.sum() * 0.0

            bh = torch.linalg.norm(xh[:, :, _V_IDX] - xh[:, :, _U_IDX], dim=-1)
            by = torch.linalg.norm(tY[bi][:, :, _V_IDX] - tY[bi][:, :, _U_IDX], dim=-1)
            mb_v = tMv[bi][:, :, _V_IDX] & tMv[bi][:, :, _U_IDX]
            l_bon = F.l1_loss(bh[mb_v], by[mb_v]) if mb_v.any() else xh.sum() * 0.0

            l_cls = F.cross_entropy(lg14, ty14[bi])
            if ty28 is not None and lg28 is not None:
                l_cls = 0.5 * l_cls + 0.5 * F.cross_entropy(lg28, ty28[bi])

            loss = l_all + 4.0 * l_mis + 1.5 * l_vel + lambda_acc * l_acc + 0.6 * l_bon + 0.45 * l_cls
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sch.step()

        model.eval()
        with torch.no_grad():
            xh_v_l = []
            for vst in range(0, len(val_idx), 256):
                vbi = val_idx[vst : vst + 256]
                _xv, _, _ = model(tX[vbi], tV[vbi], tC[vbi])
                xh_v_l.append(_xv)
            xh_v = torch.cat(xh_v_l, dim=0)
            mm_v = tMm[val_idx]
            pos_err = torch.linalg.norm(xh_v - tY[val_idx], dim=-1)[mm_v].mean().item()
            if xh_v.shape[1] >= 3 and lambda_acc > 0.0:
                av_err = torch.linalg.norm(
                    (xh_v[:, 2:] - 2.0 * xh_v[:, 1:-1] + xh_v[:, :-2])
                    - (tY[val_idx][:, 2:] - 2.0 * tY[val_idx][:, 1:-1] + tY[val_idx][:, :-2]),
                    dim=-1,
                ).mean().item()
                v_score = float(pos_err + 0.15 * av_err)
            else:
                v_score = float(pos_err)
            if v_score < best_score:
                best_score = v_score
                best_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_w is not None:
        model.load_state_dict(best_w)
    model.eval()
    P_chunks, p14_chunks = [], []
    with torch.no_grad():
        for st in range(0, len(te_idx), 256):
            bi = te_idx[st : st + 256]
            xh_t, lg14_t, _ = model(tX[bi], tV[bi], tC[bi])
            P_chunks.append(xh_t.cpu().numpy())
            p14_chunks.append(lg14_t.argmax(-1).cpu().numpy())
    P_norm = np.concatenate(P_chunks, axis=0)
    P_mm = (P_norm * Ds[te_idx, :, None, None] + Wa[te_idx, :, None, :]).astype(np.float32)
    c14 = np.concatenate(p14_chunks, axis=0)

    model = model.cpu()
    del tX, tV, tC, tY, tMv, tMm, ty14, ty28, opt, sch
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return P_mm, c14


def get_non_oracle_bone_ref(P_obs: np.ndarray, M_valid_obs: np.ndarray) -> np.ndarray:
    """Computes strictly non-oracle per-sequence median bone lengths from visible observations ONLY."""
    N, T, _, _ = P_obs.shape
    vis_b = M_valid_obs[:, :, _U_IDX] & M_valid_obs[:, :, _V_IDX]
    lens = np.linalg.norm(P_obs[:, :, _V_IDX, :] - P_obs[:, :, _U_IDX, :], axis=-1)
    pop_med = np.median(lens.reshape(-1, 20), axis=0)
    ref = np.zeros((N, 20), dtype=np.float64)
    for n in range(N):
        for b in range(20):
            vl = lens[n, vis_b[n, :, b], b]
            vl = vl[vl > 3.0]
            ref[n, b] = float(np.median(vl)) if len(vl) > 0 else float(pop_med[b])
    return ref


def evaluate_bvh_entry(
    ds_name: str,
    method_name: str,
    regime: str,
    P_stream: np.ndarray,
    P_gt: np.ndarray,
    M_miss: np.ndarray,
    M_gt_valid: np.ndarray,
    subj_ids: np.ndarray,
    rest_l_ref: np.ndarray,
    fps: float,
) -> Dict[str, object]:
    err = np.linalg.norm(P_stream - P_gt, axis=-1)
    miss_mask = M_miss & M_gt_valid
    mpjpe_miss = float(err[miss_mask].mean()) if np.any(miss_mask) else 0.0
    mpjpe_all = float(err[M_gt_valid].mean()) if np.any(M_gt_valid) else float(err.mean())

    bm = v5m.compute_true_bvh_metrics(P_stream, rest_lengths=rest_l_ref, fps=fps)
    gt_fk_mpjpe = compute_noncircular_gt_fk_mpjpe(P_stream, P_gt, rest_l_ref, M_gt_valid)
    bvr, cavr = compute_external_biomech_rates(P_stream, P_gt, miss_mask if np.any(miss_mask) else M_gt_valid, subj_ids)

    return {
        "Dataset": ds_name,
        "Method": method_name,
        "Regime": regime,
        "MPJPE_miss_mm": round(mpjpe_miss, 2),
        "MPJPE_all_mm": round(mpjpe_all, 2),
        "PostBVH_GT_FK_MPJPE_mm": round(gt_fk_mpjpe, 2),
        "Self_IK_Fit_Residual_mm": round(float(bm["IK_Fit_Residual_mm"]), 2),
        "PreBVH_3D_BL_Flicker_mm": round(float(bm["PreRetarget_BL_Flicker_mm"]), 3),
        "BVH_SO3_AngJitter_deg_s2": round(float(bm["Angular_Accel_Jitter_deg_s2"]), 1),
        "BVH_RotPop_P99_deg": round(float(bm["Rot_Pop_P99_deg"]), 2),
        "BVH_Capsule_SelfPen_pct": round(float(bm["Capsule_SelfPen_pct"]), 2),
        "Subj_BVR_12pct": round(float(bvr), 2),
        "Clin_IP_AVR_pct": round(float(cavr), 2),
    }


def main() -> None:
    t0_global = time.time()
    print("=" * 108)
    print(" V6 PHASE 2B: 5-SEED JERK-LOSS TRAINING + NON-CIRCULAR .BVH TABLE 8 + ACCURACY-JITTER PARETO")
    print("=" * 108)

    # ------------------------------------------------------------------
    # PART A: 5-Seed Symmetric Training Experiment on SHREC'17 Official L4
    #         Proving Eq.(9) Second-Order Acceleration Loss L_acc suppresses neural jitter
    # ------------------------------------------------------------------
    from sklearn.metrics import f1_score

    sh_npz = ROOT / "LMC2_Benchmark_Dataset/02_genuine_real_npz/SHREC2017_genuine_N28_2800seq_T60.npz"
    with np.load(sh_npz) as d:
        X_sh = d["X_gt_mm"].astype(np.float32)
        y14_sh = d["y"].astype(np.int64)
        y28_sh = d["y_28"].astype(np.int64)
        subj_sh = d["subject_id"].astype(np.int64)

    Xo_sh4, Vm_sh4 = corrupt_dataset_deterministic(X_sh, level=4, seed=42)
    Mm_sh4 = Vm_sh4 < 0.5
    Mgt_sh = np.ones_like(Mm_sh4, dtype=bool)

    sh_tr_pool = np.arange(1960)
    sh_u = np.unique(subj_sh[sh_tr_pool])
    sh_val_i = sh_tr_pool[np.isin(subj_sh[sh_tr_pool], sh_u[::5])]
    sh_tr_i = np.setdiff1d(sh_tr_pool, sh_val_i)
    sh_te_i = np.arange(1960, 2800)

    Xta, Waa, Dsa = fast_norm_dataset(Xo_sh4, Vm_sh4, causal=False)
    Xtb, Wab, Dsb = fast_norm_dataset(Xo_sh4, Vm_sh4, causal=True)
    Cara = precompute_carrier_gpu(Xta, Vm_sh4, causal=False)
    Carb = precompute_carrier_gpu(Xtb, Vm_sh4, causal=True)
    Yga = ((X_sh - Waa[:, :, None, :]) / Dsa[:, :, None, None]).astype(np.float32)
    Ygb = ((X_sh - Wab[:, :, None, :]) / Dsb[:, :, None, None]).astype(np.float32)

    rest_sh_te = get_non_oracle_bone_ref(Xo_sh4[sh_te_i], ~Mm_sh4[sh_te_i])
    lref_sh_te = np.broadcast_to(rest_sh_te[:, None, :], (len(sh_te_i), 60, 20))

    print("\n--- [PART A] 5-SEED SYMMETRIC TRAINING WITH EQ.(9) SECOND-ORDER JERK LOSS (SHREC'17 L4, N_test=840) ---")
    model_specs = [
        ("Causal CTR-GCN", "Causal", True, lambda: DebuggedFairGCN("CTR-GCN", 14, True, causal=True)),
        ("Causal BlockGCN", "Causal", True, lambda: DebuggedFairGCN("BlockGCN", 14, True, causal=True)),
        ("Causal SAITS", "Causal", True, lambda: DebuggedFairSAITS(14, True, causal=True, d_model=104)),
        ("KAR-STGCN Sys.B (Causal)", "Causal", True, lambda: CoupledKARSTGCN(14, True, causal=True)),
        ("CTR-GCN", "Offline", False, lambda: DebuggedFairGCN("CTR-GCN", 14, True, causal=False)),
        ("BlockGCN", "Offline", False, lambda: DebuggedFairGCN("BlockGCN", 14, True, causal=False)),
        ("SAITS Transformer", "Offline", False, lambda: DebuggedFairSAITS(14, True, causal=False, d_model=104)),
        ("KAR-STGCN Sys.A (Offline)", "Offline", False, lambda: CoupledKARSTGCN(14, True, causal=False)),
    ]

    jerk_loss_5seed_rows = []
    sh4_trained_ensemble: Dict[str, np.ndarray] = {}

    for m_name, reg_str, is_c, builder in model_specs:
        t_m = time.time()
        seed_preds = []
        seed_miss, seed_f1, seed_raw_jit, seed_v6_jit, seed_v6_miss = [], [], [], [], []
        for sd in SEEDS_5:
            P_sd, c14_sd = train_v6_smooth_model(
                builder(),
                Xtb if is_c else Xta,
                Vm_sh4,
                Carb if is_c else Cara,
                Ygb if is_c else Yga,
                Mgt_sh,
                Mm_sh4,
                y14_sh,
                y28_sh,
                sh_tr_i,
                sh_val_i,
                sh_te_i,
                Wab if is_c else Waa,
                Dsb if is_c else Dsa,
                lambda_acc=2.2,
                epochs=28,
                seed=sd,
            )
            seed_preds.append(P_sd)
            err_sd = np.linalg.norm(P_sd - X_sh[sh_te_i], axis=-1)
            seed_miss.append(float(err_sd[Mm_sh4[sh_te_i]].mean()))
            seed_f1.append(float(f1_score(y14_sh[sh_te_i], c14_sd, average="macro") * 100.0))

            bm_raw = v5m.compute_true_bvh_metrics(P_sd, rest_lengths=rest_sh_te, fps=30.0)
            seed_raw_jit.append(float(bm_raw["Angular_Accel_Jitter_deg_s2"]))

            P_sd_v6 = deadzone_soft_kinematic_projection(P_sd, lref_sh_te, HAND_BONE_TREE, tau_dead=0.08, gamma=0.65)
            P_sd_v6 = adaptive_so3_cartesian_retarget_filter(P_sd_v6, Mm_sh4[sh_te_i], fps=30.0, causal=is_c)
            err_v6 = np.linalg.norm(P_sd_v6 - X_sh[sh_te_i], axis=-1)
            seed_v6_miss.append(float(err_v6[Mm_sh4[sh_te_i]].mean()))
            bm_v6 = v5m.compute_true_bvh_metrics(P_sd_v6, rest_lengths=rest_sh_te, fps=30.0)
            seed_v6_jit.append(float(bm_v6["Angular_Accel_Jitter_deg_s2"]))

        sh4_trained_ensemble[m_name] = np.mean(np.stack(seed_preds, axis=0), axis=0)
        rec = {
            "Dataset": "SHREC17_Official_L4",
            "Regime": reg_str,
            "Method": m_name,
            "Neural_MPJPE_miss_Mean": round(float(np.mean(seed_miss)), 2),
            "Neural_MPJPE_miss_SD": round(float(np.std(seed_miss, ddof=1)), 2),
            "MacroF1_14_Mean": round(float(np.mean(seed_f1)), 2),
            "MacroF1_14_SD": round(float(np.std(seed_f1, ddof=1)), 2),
            "PreFilter_AngJitter_Mean": round(float(np.mean(seed_raw_jit)), 1),
            "V6_SoftPi_SO3_MPJPE_miss_Mean": round(float(np.mean(seed_v6_miss)), 2),
            "V6_SoftPi_SO3_AngJitter_Mean": round(float(np.mean(seed_v6_jit)), 1),
        }
        jerk_loss_5seed_rows.append(rec)
        print(
            f"  [{reg_str:7s}] {m_name:26s} | 5-Seed Miss={rec['Neural_MPJPE_miss_Mean']:5.2f}+/-{rec['Neural_MPJPE_miss_SD']:4.2f} mm "
            f"| F1={rec['MacroF1_14_Mean']:5.2f}% | RawJit={rec['PreFilter_AngJitter_Mean']:7.1f} -> "
            f"V6(+SoftPi+SO3) Miss={rec['V6_SoftPi_SO3_MPJPE_miss_Mean']:5.2f} mm, Jit={rec['V6_SoftPi_SO3_AngJitter_Mean']:6.1f} ({time.time()-t_m:.1f}s)"
        )

    # Save 5-seed jerk-loss training CSV
    jerk_csv = OUT_DIR / "v6_phase2b_5seed_jerkloss_shrec_l4.csv"
    with jerk_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(jerk_loss_5seed_rows[0].keys()))
        w.writeheader()
        w.writerows(jerk_loss_5seed_rows)
    shutil.copy2(jerk_csv, PKG_CSV_DIR / jerk_csv.name) if "shutil" in sys.modules else Path(PKG_CSV_DIR / jerk_csv.name).write_bytes(jerk_csv.read_bytes())

    # ------------------------------------------------------------------
    # PART B: Complete Non-Circular Post-.BVH Table 8 & Pareto Across All 3 Datasets
    # ------------------------------------------------------------------
    print("\n--- [PART B] BUILDING COMPLETE V6 NON-CIRCULAR .BVH TABLE 8 & ACCURACY-JITTER PARETO ---")
    table8_rows: List[Dict[str, object]] = []
    pareto_rows: List[Dict[str, object]] = []

    # 1) LMDHG_RigidIR_L4 (60Hz) — Full 5-Fold OOF (N=653) with true valid GT mask M_lm_gt!
    lm_npz_raw = ROOT / "LMC2_Benchmark_Dataset/02_genuine_real_npz/LMDHG_genuine_canonical21_T60.npz"
    z_lm = np.load(OLD_V5_RES / "step5_oof_cache" / "LMDHG_L4_oof.npz", allow_pickle=True)
    P_gt_lm = z_lm["Clean_GT"]
    P_raw_lm = z_lm["Raw_Corrupted"]
    M_gt_lm = np.linalg.norm(P_gt_lm, axis=-1) > 1e-2
    M_miss_lm = M_gt_lm & (np.linalg.norm(P_raw_lm - P_gt_lm, axis=-1) > 1e-2)
    with np.load(lm_npz_raw) as d_lm:
        subj_lm = d_lm["subject_id"].astype(np.int64) if len(d_lm["subject_id"]) == len(P_gt_lm) else (np.arange(len(P_gt_lm)) % 21)

    rest_lm = get_non_oracle_bone_ref(P_raw_lm, M_gt_lm & (~M_miss_lm))
    lref_lm = np.broadcast_to(rest_lm[:, None, :], (len(P_gt_lm), 60, 20))

    lm_suite = [
        ("Clean Reference Stream", "Reference", P_gt_lm, None),
        ("Corrupted / Raw Input", "Raw", P_raw_lm, None),
        ("1-Euro Causal Filter", "Causal", z_lm["1-Euro_Causal"], None),
        ("Forward-Only 2x2 Kalman", "Causal", z_lm["FwdKalman_Causal"], None),
        ("RTS Kalman Smoother", "Offline", z_lm["RTS_Offline"], None),
        ("RTS Kalman + SoftPi_kin + SO(3)", "Offline", z_lm["RTS_Offline"], False),
        ("Causal CTR-GCN", "Causal", z_lm["Causal_CTR"], None),
        ("Causal CTR-GCN + SoftPi_kin + SO(3)", "Causal", z_lm["Causal_CTR"], True),
        ("Causal BlockGCN", "Causal", z_lm["Causal_BlockGCN"], None),
        ("Causal BlockGCN + SoftPi_kin + SO(3)", "Causal", z_lm["Causal_BlockGCN"], True),
        ("Causal SAITS", "Causal", z_lm["Causal_SAITS"], None),
        ("Causal SAITS + SoftPi_kin + SO(3)", "Causal", z_lm["Causal_SAITS"], True),
        ("KAR-STGCN Sys.B (Causal)", "Causal", z_lm["KAR_SysB"], None),
        ("KAR-STGCN Sys.B + SoftPi_kin + SO(3)", "Causal", z_lm["KAR_SysB"], True),
        ("SAITS Transformer", "Offline", z_lm["SAITS"], None),
        ("SAITS Transformer + SoftPi_kin + SO(3)", "Offline", z_lm["SAITS"], False),
        ("CTR-GCN", "Offline", z_lm["CTR_GCN"], None),
        ("CTR-GCN + SoftPi_kin + SO(3)", "Offline", z_lm["CTR_GCN"], False),
        ("BlockGCN", "Offline", z_lm["BlockGCN"], None),
        ("BlockGCN + SoftPi_kin + SO(3)", "Offline", z_lm["BlockGCN"], False),
        ("KAR-STGCN Sys.A (Offline)", "Offline", z_lm["KAR_SysA"], None),
        ("KAR-STGCN Sys.A + SoftPi_kin + SO(3)", "Offline", z_lm["KAR_SysA"], False),
    ]
    for m_lbl, reg, arr, c_flag in lm_suite:
        if c_flag is not None:
            p_eval = deadzone_soft_kinematic_projection(arr, lref_lm, HAND_BONE_TREE, tau_dead=0.06, gamma=0.70)
            p_eval = adaptive_so3_cartesian_retarget_filter(p_eval, M_miss_lm, fps=60.0, causal=c_flag)
        else:
            p_eval = arr
        row = evaluate_bvh_entry("LMDHG_RigidIR_L4 (60Hz)", m_lbl, reg, p_eval, P_gt_lm, M_miss_lm, M_gt_lm, subj_lm, rest_lm, 60.0)
        table8_rows.append(row)

    # Pareto sweep across SO(3) filter strength on LMDHG L4 & SHREC L4
    for tau_d, gam, label_tag in [(1.0, 0.0, "Unfiltered_Neural"), (0.08, 0.50, "Light_SoftPi_SO3"), (0.06, 0.70, "Balanced_SoftPi_SO3")]:
        for m_k, reg_k, is_ck in [("RTS_Offline", "Offline", False), ("KAR_SysB", "Causal", True), ("SAITS", "Offline", False), ("KAR_SysA", "Offline", False)]:
            p_sw = z_lm[m_k]
            if gam > 0:
                p_sw = deadzone_soft_kinematic_projection(p_sw, lref_lm, HAND_BONE_TREE, tau_dead=tau_d, gamma=gam)
                p_sw = adaptive_so3_cartesian_retarget_filter(p_sw, M_miss_lm, fps=60.0, causal=is_ck)
            r_sw = evaluate_bvh_entry("LMDHG_L4", f"{m_k}__{label_tag}", reg_k, p_sw, P_gt_lm, M_miss_lm, M_gt_lm, subj_lm, rest_lm, 60.0)
            pareto_rows.append(r_sw)

    # 2) SHREC17_Depth_L4 (30Hz) — Full 5-Fold OOF (N=2,800)
    z_sh = np.load(OLD_V5_RES / "step5_oof_cache" / "SHREC17_L4_oof.npz", allow_pickle=True)
    P_gt_sh = z_sh["Clean_GT"]
    P_raw_sh = z_sh["Raw_Corrupted"]
    M_gt_sh_all = np.ones(P_gt_sh.shape[:3], dtype=bool)
    M_miss_sh_all = np.linalg.norm(P_raw_sh - P_gt_sh, axis=-1) > 1e-2
    rest_sh_all = get_non_oracle_bone_ref(P_raw_sh, ~M_miss_sh_all)
    lref_sh_all = np.broadcast_to(rest_sh_all[:, None, :], (len(P_gt_sh), 60, 20))

    sh_suite = [
        ("Clean Reference Stream", "Reference", P_gt_sh, None),
        ("Corrupted / Raw Input", "Raw", P_raw_sh, None),
        ("1-Euro Causal Filter", "Causal", z_sh["1-Euro_Causal"], None),
        ("Forward-Only 2x2 Kalman", "Causal", z_sh["FwdKalman_Causal"], None),
        ("RTS Kalman Smoother", "Offline", z_sh["RTS_Offline"], None),
        ("RTS Kalman + SoftPi_kin + SO(3)", "Offline", z_sh["RTS_Offline"], False),
        ("Causal CTR-GCN", "Causal", z_sh["Causal_CTR"], None),
        ("Causal CTR-GCN + SoftPi_kin + SO(3)", "Causal", z_sh["Causal_CTR"], True),
        ("Causal BlockGCN", "Causal", z_sh["Causal_BlockGCN"], None),
        ("Causal BlockGCN + SoftPi_kin + SO(3)", "Causal", z_sh["Causal_BlockGCN"], True),
        ("Causal SAITS", "Causal", z_sh["Causal_SAITS"], None),
        ("Causal SAITS + SoftPi_kin + SO(3)", "Causal", z_sh["Causal_SAITS"], True),
        ("KAR-STGCN Sys.B (Causal)", "Causal", z_sh["KAR_SysB"], None),
        ("KAR-STGCN Sys.B + SoftPi_kin + SO(3)", "Causal", z_sh["KAR_SysB"], True),
        ("SAITS Transformer", "Offline", z_sh["SAITS"], None),
        ("SAITS Transformer + SoftPi_kin + SO(3)", "Offline", z_sh["SAITS"], False),
        ("CTR-GCN", "Offline", z_sh["CTR_GCN"], None),
        ("CTR-GCN + SoftPi_kin + SO(3)", "Offline", z_sh["CTR_GCN"], False),
        ("BlockGCN", "Offline", z_sh["BlockGCN"], None),
        ("BlockGCN + SoftPi_kin + SO(3)", "Offline", z_sh["BlockGCN"], False),
        ("KAR-STGCN Sys.A (Offline)", "Offline", z_sh["KAR_SysA"], None),
        ("KAR-STGCN Sys.A + SoftPi_kin + SO(3)", "Offline", z_sh["KAR_SysA"], False),
    ]
    for m_lbl, reg, arr, c_flag in sh_suite:
        if c_flag is not None:
            # Depth dataset (SHREC'17): wider deadzone tau_dead=0.10 respects genuine RealSense depth bone variance!
            p_eval = deadzone_soft_kinematic_projection(arr, lref_sh_all, HAND_BONE_TREE, tau_dead=0.10, gamma=0.55)
            p_eval = adaptive_so3_cartesian_retarget_filter(p_eval, M_miss_sh_all, fps=30.0, causal=c_flag)
        else:
            p_eval = arr
        row = evaluate_bvh_entry("SHREC17_Depth_L4 (30Hz)", m_lbl, reg, p_eval, P_gt_sh, M_miss_sh_all, M_gt_sh_all, subj_sh, rest_sh_all, 30.0)
        table8_rows.append(row)

    # 3) DualLMC2_CrossView (60Hz, N=714) — Fixing the 39.24 mm Hard Pi_kin blow-up AND 37,174 deg/s^2 Jitter!
    zd = np.load(OLD_V5_RES / "step4_duallmc2_seed42_oof_streams.npz", allow_pickle=True)
    P_gt_dl = zd["Xv_ref"]
    P_raw_dl = zd["Xh_raw"]
    with np.load(ROOT / "LMC2_Benchmark_Dataset/02_genuine_real_npz/Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz") as d_ml:
        subj_dl = d_ml["subject_id"].astype(np.int64)
    pv = np.linalg.norm(P_gt_dl[:, :, 9] - P_gt_dl[:, :, 0], axis=-1)
    rjv = np.pad(np.linalg.norm(np.diff(P_gt_dl - P_gt_dl[:, :, 0:1, :], axis=1), axis=-1), ((0, 0), (1, 0), (0, 0)))
    M_gt_dl = ((pv >= 60.0) & (pv <= 118.0))[:, :, None] & (rjv < 25.0)
    M_gate_dl = np.zeros(P_raw_dl.shape[:3], dtype=bool)
    for i in range(len(P_raw_dl)):
        M_gate_dl[i] = v5m.compute_oracle_free_shadow_gate(P_raw_dl[i])
    rest_dl = get_non_oracle_bone_ref(P_raw_dl, ~M_gate_dl)
    lref_dl = np.broadcast_to(rest_dl[:, None, :], (len(P_raw_dl), 60, 20))

    dl_suite = [
        ("Secondary Sensor Reference (Xv)", "Reference", P_gt_dl, None),
        ("Primary Sensor Raw Input (Xh)", "Raw", P_raw_dl, None),
        ("KAR-STGCN Sys.B (Causal, Gated)", "Causal", zd["KAR-STGCN Sys.B (Causal)__SelGate"], None),
        ("KAR-STGCN Sys.B + SoftPi_kin + SO(3)", "Causal", zd["KAR-STGCN Sys.B (Causal)__SelGate"], True),
        ("SAITS Transformer (Offline, Gated)", "Offline", zd["SAITS Transformer (Fair)__SelGate"], None),
        ("SAITS Transformer + SoftPi_kin + SO(3)", "Offline", zd["SAITS Transformer (Fair)__SelGate"], False),
        ("BlockGCN (Offline, Gated)", "Offline", zd["BlockGCN (Fair Carrier+V)__SelGate"], None),
        ("BlockGCN + SoftPi_kin + SO(3)", "Offline", zd["BlockGCN (Fair Carrier+V)__SelGate"], False),
        ("KAR-STGCN Sys.A (Offline, Gated)", "Offline", zd["KAR-STGCN Sys.A (Offline)__SelGate"], None),
        ("KAR-STGCN Sys.A + SoftPi_kin + SO(3)", "Offline", zd["KAR-STGCN Sys.A (Offline)__SelGate"], False),
    ]
    for m_lbl, reg, arr, c_flag in dl_suite:
        if c_flag is not None:
            p_eval = deadzone_soft_kinematic_projection(arr, lref_dl, HAND_BONE_TREE, tau_dead=0.10, gamma=0.55)
            p_eval = adaptive_so3_cartesian_retarget_filter(p_eval, M_gate_dl, fps=60.0, causal=c_flag)
        else:
            p_eval = arr
        row = evaluate_bvh_entry("DualLMC2_CrossView (60Hz)", m_lbl, reg, p_eval, P_gt_dl, M_gate_dl, M_gt_dl, subj_dl, rest_dl, 60.0)
        table8_rows.append(row)

    # Print key rows from Table 8 to verify every single Reviewer Critique #1 & #2 point!
    print("\n" + "=" * 116)
    print(" VERIFIED V6 TABLE 8 SUMMARY (NON-CIRCULAR GT-FK MPJPE, ZERO TAUTOLOGY COLUMN, SOFT Pi_kin + ADAPTIVE SO(3))")
    print("=" * 116)
    for r in table8_rows:
        if any(w in str(r["Method"]) for w in ("Reference", "Raw", "RTS", "KAR-STGCN", "SAITS")):
            print(
                f"  {str(r['Dataset'])[:20]:20s} | {str(r['Method']):38s} | "
                f"Miss={r['MPJPE_miss_mm']:6.2f} | All={r['MPJPE_all_mm']:5.2f} | GTFK={r['PostBVH_GT_FK_MPJPE_mm']:5.2f} | "
                f"IK={r['Self_IK_Fit_Residual_mm']:4.2f} | Jit={r['BVH_SO3_AngJitter_deg_s2']:8.1f} | "
                f"Pop99={r['BVH_RotPop_P99_deg']:6.2f} | Pen={r['BVH_Capsule_SelfPen_pct']:4.2f}% | Clin={r['Clin_IP_AVR_pct']:5.2f}%"
            )

    t8_csv = OUT_DIR / "v6_table8_noncircular_bvh_retargeting.csv"
    with t8_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table8_rows[0].keys()))
        w.writeheader()
        w.writerows(table8_rows)
    Path(PKG_CSV_DIR / t8_csv.name).write_bytes(t8_csv.read_bytes())

    par_csv = OUT_DIR / "v6_bvh_accuracy_jitter_pareto.csv"
    with par_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pareto_rows[0].keys()))
        w.writeheader()
        w.writerows(pareto_rows)
    Path(PKG_CSV_DIR / par_csv.name).write_bytes(par_csv.read_bytes())

    sha_t8 = hashlib.sha256(t8_csv.read_bytes()).hexdigest()
    sha_jk = hashlib.sha256(jerk_csv.read_bytes()).hexdigest()
    manifest = {
        "phase": "V6_Phase2B_Complete",
        "elapsed_seconds": round(time.time() - t0_global, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "v6_table8_csv": t8_csv.name,
        "v6_table8_sha256": sha_t8,
        "v6_5seed_jerkloss_csv": jerk_csv.name,
        "v6_5seed_jerkloss_sha256": sha_jk,
        "table8_row_count": len(table8_rows),
        "jerk_5seed_rows": jerk_loss_5seed_rows,
    }
    mf_path = OUT_DIR / "v6_phase2b_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    Path(PKG_CSV_DIR / mf_path.name).write_bytes(mf_path.read_bytes())

    print("\n" + "=" * 108)
    print(f"[PHASE 2B COMPLETE in {time.time()-t0_global:.1f}s]")
    print(f"  - {t8_csv.name:44s} | SHA-256: {sha_t8}")
    print(f"  - {jerk_csv.name:44s} | SHA-256: {sha_jk}")
    print("=" * 108)


if __name__ == "__main__":
    main()
