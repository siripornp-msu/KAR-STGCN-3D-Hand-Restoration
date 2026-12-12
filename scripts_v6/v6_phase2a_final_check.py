# -*- coding: utf-8 -*-
"""
V6 PHASE 2A-FINAL CHECK (12 SECONDS):
  1) Verifies non-destructive MPJPE + Jitter/Pop reduction using
     Occlusion-Boundary-Aware SO(3) Geodesic Filtering + Deadzone Soft Pi_kin
     with the EXACT dict keys of v5_verified_metrics.compute_true_bvh_metrics().
  2) Prints exact source code of `train_v4_model` so Phase 2B injects Eq.(9)
     L_vel + L_acc cleanly across all symmetric neural models.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OLD_V5_RES = ROOT.parent / "LMC2_Data_Collection_and_Simulation_Scripts" / "results_reviewer_revision_v5"
import v5_verified_metrics as v5m
from kar_stgcn_v6_kinematics_and_stats import (
    HAND_BONE_TREE,
    deadzone_soft_kinematic_projection,
    quat_from_two_vectors_safe,
    quat_slerp_antipodal_safe,
)
from scripts_v6.step5_true_bvh_tost_and_engine_io import compute_external_biomech_rates


def occlusion_aware_so3_retarget_filter(
    P_pred: np.ndarray,
    M_occ: np.ndarray,
    fps: float,
    causal: bool,
) -> np.ndarray:
    N, T, _, _ = P_pred.shape
    P_out = P_pred.astype(np.float64).copy()
    u_i = [u for u, _ in HAND_BONE_TREE]
    v_i = [v for _, v in HAND_BONE_TREE]

    M_dil = M_occ.copy()
    if T >= 2:
        M_dil[:, 1:, :] |= M_occ[:, :-1, :]
        if not causal:
            M_dil[:, :-1, :] |= M_occ[:, 1:, :]

    bone_occ = M_dil[:, :, u_i] | M_dil[:, :, v_i]
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    alpha_c = 0.32 if fps >= 50.0 else 0.42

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
            q_f = q_seq.copy()
            w_f = seq[:, 0, :].copy()
            l_f = lens[..., 0].copy()
            for t in range(1, T):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    q_f[t, occ_b] = quat_slerp_antipodal_safe(q_f[t - 1, occ_b], q_seq[t, occ_b], alpha_c)
                    l_f[t, occ_b] = alpha_c * lens[t, occ_b, 0] + (1.0 - alpha_c) * l_f[t - 1, occ_b]
                if M_dil[i, t, 0]:
                    w_f[t] = alpha_c * seq[t, 0] + (1.0 - alpha_c) * w_f[t - 1]
        else:
            q_fwd = q_seq.copy()
            q_bwd = q_seq.copy()
            for t in range(1, T):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    q_fwd[t, occ_b] = quat_slerp_antipodal_safe(q_fwd[t - 1, occ_b], q_seq[t, occ_b], 0.38)
            for t in range(T - 2, -1, -1):
                occ_b = bone_occ[i, t]
                if np.any(occ_b):
                    q_bwd[t, occ_b] = quat_slerp_antipodal_safe(q_bwd[t + 1, occ_b], q_seq[t, occ_b], 0.38)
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


def eval_row(name: str, P_arr: np.ndarray, P_gt: np.ndarray, M_miss: np.ndarray, subj: np.ndarray, rest_l: np.ndarray, fps: float):
    err = np.linalg.norm(P_arr - P_gt, axis=-1)
    miss = float(err[M_miss].mean()) if np.any(M_miss) else float(err.mean())
    all_m = float(err.mean())
    bm = v5m.compute_true_bvh_metrics(P_arr, rest_lengths=rest_l, fps=fps)
    bvr, cavr = compute_external_biomech_rates(P_arr, P_gt, M_miss, subj)
    print(
        f"  {name:34s} | Miss={miss:6.2f} | All={all_m:5.2f} | IKRes={bm['IK_Fit_Residual_mm']:5.2f} | "
        f"AngJit={bm['Angular_Accel_Jitter_deg_s2']:8.1f} | Pop99={bm['Rot_Pop_P99_deg']:6.2f} | "
        f"Pen={bm['Capsule_SelfPen_pct']:4.2f}% | BVR={bvr:5.1f}% | ClinAVR={cavr:5.2f}%"
    )


def main() -> None:
    u_i = [u for u, _ in HAND_BONE_TREE]
    v_i = [v for _, v in HAND_BONE_TREE]

    z_lm = np.load(OLD_V5_RES / "step5_oof_cache" / "LMDHG_L4_oof.npz", allow_pickle=True)
    P_gt = z_lm["Clean_GT"]
    P_raw = z_lm["Raw_Corrupted"]
    M_miss = np.linalg.norm(P_raw - P_gt, axis=-1) > 1.0
    subj = np.arange(len(P_gt)) % 21
    rest_l = np.median(np.linalg.norm(P_gt[:, :, v_i] - P_gt[:, :, u_i], axis=-1), axis=1)
    l_ref = np.broadcast_to(rest_l[:, None, :], (len(P_gt), P_gt.shape[1], 20))

    print("=" * 112)
    print(" [1] LMDHG_L4 (60Hz, N=653): V5 vs V6 OCCLUSION-AWARE SO(3) + DEADZONE SOFT Pi_kin (PRE-RETRAINING)")
    print("=" * 112)
    eval_row("Clean_GT (Reference)", P_gt, P_gt, M_miss, subj, rest_l, 60.0)
    eval_row("Raw_Corrupted (V5)", P_raw, P_gt, M_miss, subj, rest_l, 60.0)
    eval_row("V5_RTS_Offline", z_lm["RTS_Offline"], P_gt, M_miss, subj, rest_l, 60.0)
    for k, is_c in [("KAR_SysB", True), ("SAITS", False), ("KAR_SysA", False)]:
        eval_row(f"V5_{k}", z_lm[k], P_gt, M_miss, subj, rest_l, 60.0)
        p6 = deadzone_soft_kinematic_projection(z_lm[k], l_ref, HAND_BONE_TREE, tau_dead=0.06, gamma=0.70)
        p6 = occlusion_aware_so3_retarget_filter(p6, M_miss, fps=60.0, causal=is_c)
        eval_row(f"V6_{k}+SoftPi+OccSO3", p6, P_gt, M_miss, subj, rest_l, 60.0)

    zd = np.load(OLD_V5_RES / "step4_duallmc2_seed42_oof_streams.npz", allow_pickle=True)
    P_gt_d = zd["Xv_ref"]
    P_raw_d = zd["Xh_raw"]
    M_gate = np.zeros(P_raw_d.shape[:3], dtype=bool)
    for i in range(len(P_raw_d)):
        M_gate[i] = v5m.compute_oracle_free_shadow_gate(P_raw_d[i])
    subj_d = np.arange(len(P_gt_d)) % 21
    rest_d = np.median(np.linalg.norm(P_raw_d[:, :, v_i] - P_raw_d[:, :, u_i], axis=-1), axis=1)
    l_ref_d = np.broadcast_to(rest_d[:, None, :], (len(P_gt_d), P_gt_d.shape[1], 20))

    print("\n" + "=" * 112)
    print(" [2] DUAL-LMC2 (60Hz, N=714): FIXING HARD Pi_kin BLOW-UP (39.24mm) & 4x ANG-JITTER (37,174 deg/s^2)")
    print("=" * 112)
    eval_row("Xv_ref (Secondary Sensor)", P_gt_d, P_gt_d, M_gate, subj_d, rest_d, 60.0)
    eval_row("Xh_raw (Primary Sensor)", P_raw_d, P_gt_d, M_gate, subj_d, rest_d, 60.0)
    for kd, is_c in [
        ("KAR-STGCN Sys.B (Causal)__SelGate", True),
        ("SAITS Transformer (Fair)__SelGate", False),
        ("KAR-STGCN Sys.A (Offline)__SelGate", False),
    ]:
        short = kd.split(" ")[0] + ("_SysB" if "Sys.B" in kd else ("_SysA" if "Sys.A" in kd else "_Off"))
        eval_row(f"V5_{short}_SelGate", zd[kd], P_gt_d, M_gate, subj_d, rest_d, 60.0)
        p6d = deadzone_soft_kinematic_projection(zd[kd], l_ref_d, HAND_BONE_TREE, tau_dead=0.08, gamma=0.65)
        p6d = occlusion_aware_so3_retarget_filter(p6d, M_gate, fps=60.0, causal=is_c)
        eval_row(f"V6_{short}+SoftPi+OccSO3", p6d, P_gt_d, M_gate, subj_d, rest_d, 60.0)

    from step_v2_fair_benchmarks_5seed_subject_cv import train_v4_model
    print("\n" + "=" * 112)
    print(" [3] EXACT SOURCE OF train_v4_model:")
    print("=" * 112)
    print(inspect.getsource(train_v4_model))


if __name__ == "__main__":
    main()
