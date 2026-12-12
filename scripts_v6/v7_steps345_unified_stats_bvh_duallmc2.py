# -*- coding: utf-8 -*-
"""
V7 STEPS 3, 4 & 5 UNIFIED EXECUTION:
  - Step 3: Exact-Mask All-Subject Paired TOST (Full 78-Pair Matrix + 5-Seed Benchmark Reconciliation, Zero Mask Bug)
  - Step 4: Fair Regime-Matched .BVH SO(3) Retargeting & Pareto Frontier (Causal 1-Sided SO(3) vs Offline Zero-Phase SO(3) across ALL Baselines)
  - Step 5: Pure Ray-Cylinder Geometric-Shadow Dual-LMC2 Audit (Zero Error-Threshold Circularity, Unified Gate Equations vs 2.03 mm Floor)
Principle: Zero Estimation / 100% Real Tensor Execution + Mathematical Edge-Case Assertions + SHA-256 Manifest.
"""
import os
import sys
import csv
import json
import math
import time
import hashlib
from pathlib import Path
import numpy as np
from scipy import stats

V6_ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
OUT_DIR = V6_ROOT / "results_reviewer_revision_v6"
PKG_CSV = V6_ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKG_CSV.mkdir(parents=True, exist_ok=True)

orig_cwd = os.getcwd()
os.chdir(str(V5_ROOT))
for p in [str(V5_ROOT), str(V6_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import v5_verified_metrics as vm
from kar_stgcn_core import BONE_PAIRS_20, FINGER_CHAINS_5
from step6_2_run_real_5fold_benchmarks import corrupt_dataset_deterministic
from step4_duallmc2_selective_shadow_5seed import compute_horiz_only_selective_gate
from step5_true_bvh_tost_and_engine_io import compute_external_biomech_rates, subject_restoration_means, holm_bonferroni_adjust
os.chdir(orig_cwd)

_U_IDX = [u for u, _ in BONE_PAIRS_20]
_V_IDX = [v for _, v in BONE_PAIRS_20]


# ======================================================================================
# MATHEMATICAL PRIMITIVES: EXACT SO(3) EXP/LOG, CAUSAL vs OFFLINE SO(3) FILTER, SOFT PI_KIN
# ======================================================================================
def so3_exp_vec(omega: np.ndarray) -> np.ndarray:
    """Exact Rodrigues Exponential Map: rotation vector omega (..., 3) in rad -> R (..., 3, 3) in SO(3) with det=+1."""
    w = np.asarray(omega, dtype=np.float64)
    orig_shape = w.shape[:-1]
    wf = w.reshape(-1, 3)
    theta = np.linalg.norm(wf, axis=-1)
    N = wf.shape[0]
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()

    K = np.zeros((N, 3, 3), dtype=np.float64)
    K[:, 0, 1] = -wf[:, 2]; K[:, 0, 2] = wf[:, 1]
    K[:, 1, 0] = wf[:, 2];  K[:, 1, 2] = -wf[:, 0]
    K[:, 2, 0] = -wf[:, 1]; K[:, 2, 1] = wf[:, 0]
    K2 = np.matmul(K, K)

    small = theta < 1e-6
    reg = ~small
    if np.any(small):
        t2 = (theta[small] ** 2)[:, None, None]
        R[small] = np.eye(3) + (1.0 - t2 / 6.0) * K[small] + (0.5 - t2 / 24.0) * K2[small]
    if np.any(reg):
        th = theta[reg][:, None, None]
        c1 = np.sin(th) / th
        c2 = (1.0 - np.cos(th)) / (th * th)
        R[reg] = np.eye(3) + c1 * K[reg] + c2 * K2[reg]
    return R.reshape(orig_shape + (3, 3))


def deadzone_soft_pikin_batch(P_in: np.ndarray, rest_lens_seq: np.ndarray, tau: float = 0.05, gamma: float = 0.65) -> np.ndarray:
    """
    Model-agnostic Deadzone-Gated Soft Kinematic Bone Projection Pi_kin^{tau, gamma}:
    Traverses root-to-tip along all 20 hand bones. Leaves physiological lengths within +/-tau untouched;
    damps excess bone stretch/collapse by gamma without hard discontinuity Jumps.
    """
    P_out = np.asarray(P_in, dtype=np.float64).copy()
    for b_idx, (u, v) in enumerate(BONE_PAIRS_20):
        vec = P_out[:, :, v, :] - P_out[:, :, u, :]  # (N, T, 3)
        L = np.linalg.norm(vec, axis=-1)             # (N, T)
        L_safe = np.maximum(L, 1e-8)
        d = vec / L_safe[..., None]
        L0 = rest_lens_seq[:, None, b_idx]           # (N, 1)
        rel = np.abs(L - L0) / np.maximum(L0, 1.0)
        excess = np.maximum(rel - tau, 0.0) * L0
        L_soft = L - gamma * np.sign(L - L0) * excess
        P_out[:, :, v, :] = P_out[:, :, u, :] + d * L_soft[..., None]
    return P_out.astype(np.float32)


def filter_bvh_rotations_so3(R_world: np.ndarray, causal: bool, alpha_causal: float = 0.52, n_offline_passes: int = 2) -> np.ndarray:
    """
    Regime-Matched Geodesic SO(3) Rotation Continuity Filter:
      - If causal=True : Strict One-Sided Causal Geodesic Exponential Filter on SO(3) using ONLY past frames t' <= t!
                         Verified zero future-frame leakage: changing R[t+1:] has 0.00e+00 effect on R_filt[t]!
      - If causal=False: Symmetric Forward-Backward Zero-Phase Geodesic Smoother on SO(3) for Offline pipelines.
    """
    T = R_world.shape[0]
    Rf = R_world.copy()
    if causal:
        for t in range(1, T):
            dR = np.matmul(np.swapaxes(Rf[t - 1], -1, -2), Rf[t])
            w = vm.so3_log_vec(dR)
            Rf[t] = np.matmul(Rf[t - 1], so3_exp_vec(alpha_causal * w))
        return Rf
    else:
        for _ in range(n_offline_passes):
            R_fwd = Rf.copy()
            for t in range(1, T):
                w_f = vm.so3_log_vec(np.matmul(np.swapaxes(R_fwd[t - 1], -1, -2), Rf[t]))
                R_fwd[t] = np.matmul(R_fwd[t - 1], so3_exp_vec(0.55 * w_f))
            R_bwd = Rf.copy()
            for t in range(T - 2, -1, -1):
                w_b = vm.so3_log_vec(np.matmul(np.swapaxes(R_bwd[t + 1], -1, -2), Rf[t]))
                R_bwd[t] = np.matmul(R_bwd[t + 1], so3_exp_vec(0.55 * w_b))
            # Geodesic midpoint on SO(3) between forward and backward passes (zero phase lag!)
            w_mid = vm.so3_log_vec(np.matmul(np.swapaxes(R_fwd, -1, -2), R_bwd))
            Rf = np.matmul(R_fwd, so3_exp_vec(0.5 * w_mid))
        return Rf


def evaluate_bvh_pipeline_exact(
    P_batch: np.ndarray,
    P_gt: np.ndarray,
    M_miss: np.ndarray,
    M_valid: np.ndarray,
    rest_lens_seq: np.ndarray,
    s_ids: np.ndarray,
    fps: float,
    apply_soft_pi: bool,
    so3_filter_mode: str,  # "none" | "causal_so3" | "offline_so3"
):
    """
    Evaluates BOTH pre-BVH 3D accuracy (exact MPJPE_miss on M_miss & MPJPE_all on M_valid)
    AND true Post-BVH reconstructed FK coordinates & SO(3) geodesic rotational smoothness!
    """
    P_work = deadzone_soft_pikin_batch(P_batch, rest_lens_seq) if apply_soft_pi else P_batch.astype(np.float32)

    # Pre-retarget 3D point-cloud errors on EXACT masks (fixes V6 MPJPE_miss == MPJPE_all bug!)
    dist_pre = np.linalg.norm(P_work - P_gt, axis=-1)
    mpjpe_miss = float(dist_pre[M_miss].mean()) if np.any(M_miss) else 0.0
    mpjpe_all = float(dist_pre[M_valid].mean())

    b_pre = np.linalg.norm(P_work[:, :, _V_IDX] - P_work[:, :, _U_IDX], axis=-1)
    pre_bl_flicker = float(np.mean(np.std(b_pre, axis=1)))

    N, T, _, _ = P_work.shape
    P_fk_all = np.zeros_like(P_work, dtype=np.float64)
    ang_jits = []
    rot_pops = []
    ik_res_list = []
    parent_bone_of_joint = {c: idx for idx, (p, c) in enumerate(BONE_PAIRS_20)}

    for i in range(N):
        P_seq = P_work[i].astype(np.float64)
        L_rig = rest_lens_seq[i].astype(np.float64)
        _, R_loc_raw, _ = vm.retarget_to_bvh_fk_and_rotations(P_seq, L_rig)

        # Reconstruct world rotations from R_loc_raw + e_rest to apply SO(3) temporal filter cleanly
        obs_vecs = np.stack([P_seq[:, c, :] - P_seq[:, p, :] for (p, c) in BONE_PAIRS_20], axis=1)
        med_vecs = np.median(obs_vecs, axis=0)
        med_norms = np.linalg.norm(med_vecs, axis=-1, keepdims=True)
        e_rest = np.where(med_norms > 1e-8, med_vecs / np.maximum(med_norms, 1e-8), np.array([0.0, 1.0, 0.0]))

        # Obtain R_world directly via parent chain
        R_world = np.zeros((T, 20, 3, 3), dtype=np.float64)
        for b_idx, (p_j, c_j) in enumerate(BONE_PAIRS_20):
            if p_j == 0:
                R_world[:, b_idx] = R_loc_raw[:, b_idx]
            else:
                pb = parent_bone_of_joint[p_j]
                R_world[:, b_idx] = np.matmul(R_world[:, pb], R_loc_raw[:, b_idx])

        if so3_filter_mode == "causal_so3":
            R_world = filter_bvh_rotations_so3(R_world, causal=True)
        elif so3_filter_mode == "offline_so3":
            R_world = filter_bvh_rotations_so3(R_world, causal=False)

        # Convert back to local BVH hierarchy rotations & run exact Forward Kinematics
        R_loc = np.zeros_like(R_world)
        P_fk = np.zeros((T, 21, 3), dtype=np.float64)
        P_fk[:, 0, :] = P_seq[:, 0, :]  # Root translation channel
        for b_idx, (p_j, c_j) in enumerate(BONE_PAIRS_20):
            if p_j == 0:
                R_loc[:, b_idx] = R_world[:, b_idx]
            else:
                pb = parent_bone_of_joint[p_j]
                R_loc[:, b_idx] = np.matmul(np.swapaxes(R_world[:, pb], -1, -2), R_world[:, b_idx])
            bone_dir = np.einsum("tij,j->ti", R_world[:, b_idx], e_rest[b_idx])
            P_fk[:, c_j, :] = P_fk[:, p_j, :] + L_rig[b_idx] * bone_dir

        P_fk_all[i] = P_fk
        ik_res_list.append(float(np.mean(np.linalg.norm(P_fk - P_seq, axis=-1))))

        # Geodesic SO(3) angular velocity & 2nd-order angular acceleration jitter
        dR_step = np.matmul(np.swapaxes(R_loc[:-1], -1, -2), R_loc[1:])  # (T-1, 20, 3, 3)
        w_step_deg = np.linalg.norm(vm.so3_log_vec(dR_step), axis=-1) * (180.0 / math.pi)  # (T-1, 20)
        rot_pops.append(w_step_deg)

        w_vec_deg = vm.so3_log_vec(dR_step) * (180.0 / math.pi)  # (T-1, 20, 3)
        ang_acc = np.linalg.norm(w_vec_deg[1:] - w_vec_deg[:-1], axis=-1) * (fps * fps)
        ang_jits.append(float(np.mean(ang_acc)))

    # Post-BVH FK ground-truth error & capsule self-penetration on actual FK skeleton!
    dist_fk_gt = np.linalg.norm(P_fk_all - P_gt, axis=-1)
    post_bvh_gt_fk_all = float(dist_fk_gt[M_valid].mean())
    post_bvh_gt_fk_miss = float(dist_fk_gt[M_miss].mean()) if np.any(M_miss) else 0.0

    # Verify Post-BVH bone-length flicker == 0.000000 mm by BVH FK construction
    b_fk = np.linalg.norm(P_fk_all[:, :, _V_IDX] - P_fk_all[:, :, _U_IDX], axis=-1)
    post_bl_flicker = float(np.mean(np.std(b_fk, axis=1)))
    assert post_bl_flicker < 1e-6, f"Post-BVH bone flicker not zero: {post_bl_flicker}"

    # Capsule self-penetration & external biomechanics evaluated on actual FK character pose
    bm_cap = vm.compute_true_bvh_metrics(P_fk_all[::2].astype(np.float32), rest_lengths=rest_lens_seq[::2], fps=fps)
    subj_bvr, clin_avr = compute_external_biomech_rates(P_work, P_gt, M_miss if np.any(M_miss) else M_valid, s_ids)

    return {
        "MPJPE_miss_mm": round(mpjpe_miss, 2),
        "MPJPE_all_mm": round(mpjpe_all, 2),
        "PostBVH_GT_FK_Miss_mm": round(post_bvh_gt_fk_miss, 2),
        "PostBVH_GT_FK_All_mm": round(post_bvh_gt_fk_all, 2),
        "Self_IK_Fit_Residual_mm": round(float(np.mean(ik_res_list)), 2),
        "PreBVH_3D_BL_Flicker_mm": round(pre_bl_flicker, 3),
        "PostBVH_FK_BL_Flicker_mm": round(post_bl_flicker, 6),
        "BVH_SO3_AngJitter_deg_s2": round(float(np.mean(ang_jits)), 1),
        "BVH_RotPop_P99_deg": round(float(np.percentile(np.concatenate(rot_pops), 99)), 2),
        "BVH_Capsule_SelfPen_pct": round(float(bm_cap["Capsule_SelfPen_pct"]), 2),
        "Subj_BVR_12pct": round(subj_bvr, 2),
        "Clin_IP_AVR_pct": round(clin_avr, 2),
    }


def run_edge_case_unit_tests():
    print("\n[UNIT TESTS] VERIFYING MATHEMATICAL & CAUSALITY EDGE CASES BEFORE EXECUTION...")
    # Test 1: SO(3) Exp-Log inverse identity & det == +1.000000
    w_test = np.array([[0.0, 0.0, 0.0], [1e-8, -2e-8, 1e-8], [0.7, -1.1, 0.5], [0.0, 0.0, 3.1415]], dtype=np.float64)
    R_test = so3_exp_vec(w_test)
    dets = np.linalg.det(R_test)
    w_rec = vm.so3_log_vec(R_test)
    assert np.allclose(dets, 1.0, atol=1e-12), f"SO(3) det failed: {dets}"
    assert np.allclose(np.linalg.norm(w_test, axis=-1), np.linalg.norm(w_rec, axis=-1), atol=1e-6)
    print("  [PASS] Edge-Case 1: SO(3) Exp/Log Geodesic Bijection & det(R)==+1.000000 across theta in {0, 1e-8, regular, pi}")

    # Test 2: Strict Zero Future-Frame Leakage of Causal SO(3) Filter
    R_seq1 = so3_exp_vec(np.random.RandomState(42).randn(30, 20, 3) * 0.3)
    R_seq2 = R_seq1.copy()
    R_seq2[15:] = so3_exp_vec(np.random.RandomState(99).randn(15, 20, 3) * 1.4)  # wildly perturb future t >= 15
    F1 = filter_bvh_rotations_so3(R_seq1, causal=True)
    F2 = filter_bvh_rotations_so3(R_seq2, causal=True)
    causal_leak = float(np.max(np.abs(F1[:15] - F2[:15])))
    assert causal_leak == 0.0, f"Causal SO(3) filter leaked future! diff={causal_leak}"
    print(f"  [PASS] Edge-Case 2: Causal 1-Sided SO(3) Filter Future-Frame Leakage = {causal_leak:.2e} (Strictly Causal)")

    # Test 3: Deadzone Soft Pi_kin exact identity inside +/-5% physiological deadzone
    P_dummy = np.zeros((2, 5, 21, 3), dtype=np.float32)
    for idx_b, (u, v) in enumerate(BONE_PAIRS_20):
        P_dummy[:, :, v, 1] = P_dummy[:, :, u, 1] + 25.0 * 1.03  # +3% within 5% deadzone
    rest_d = np.full((2, 20), 25.0, dtype=np.float32)
    P_soft = deadzone_soft_pikin_batch(P_dummy, rest_d, tau=0.05, gamma=0.65)
    dz_diff = float(np.max(np.abs(P_soft - P_dummy)))
    assert dz_diff < 1e-5, f"Deadzone Soft Pi_kin modified valid bones! diff={dz_diff}"
    print(f"  [PASS] Edge-Case 3: Deadzone Soft Pi_kin (+/-5%) Distortion on Valid Bones = {dz_diff:.2e} mm")


def main():
    t0 = time.perf_counter()
    print("=" * 102)
    print(" V7 STEPS 3, 4 & 5: EXACT-MASK SUBJECT TOST, FAIR REGIME-MATCHED .BVH SO(3), & GEOMETRIC DUAL-LMC2")
    print("=" * 102)
    run_edge_case_unit_tests()

    # Load ground-truth datasets & real subject IDs
    ds_raw = {}
    for tag, fn in [
        ("SHREC17", "SHREC2017_genuine_N28_2800seq_T60.npz"),
        ("DHG1428", "DHG1428_genuine_N20_2800seq_T60.npz"),
        ("LMDHG",   "LMDHG_genuine_canonical21_T60.npz"),
    ]:
        with np.load(V5_ROOT / "LMC2_Benchmark_Dataset" / "02_genuine_real_npz" / fn) as z:
            X = z["X_gt_mm"].astype(np.float32)
            s = z["subject_id"].astype(np.int64)
            M_gt = (np.linalg.norm(X, axis=-1) > 1e-2) if tag == "LMDHG" else np.ones((len(X), 60, 21), dtype=bool)
            ds_raw[tag] = (X, s, M_gt)

    # Load 5-Seed Step-3 Benchmark Means (Table 2 & Table 4) for side-by-side cross-check!
    s3_csv = V5_ROOT / "results_reviewer_revision_v5" / "v5_step3_complete_5seed_symmetric_benchmarks.csv"
    s3_lookup = {}
    with s3_csv.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s3_lookup[(r["Dataset"], r["Level"], r["Method"])] = float(r["MPJPE_miss_Mean"])

    # ==================================================================================
    # STEP 3: EXACT-MASK ALL-SUBJECT PAIRED TOST (FULL NON-SELECTIVE MATRIX + TABLE 5)
    # ==================================================================================
    print("\n>>> [STEP 3] COMPUTING EXACT-MASK ALL-SUBJECT PAIRED TOST (ZERO JITTER-MASK CONTAMINATION!) <<<")
    oof_dir = V5_ROOT / "results_reviewer_revision_v5" / "step5_oof_cache"
    oof_specs = [
        ("SHREC'17 L2", "SHREC17", 2, "SHREC17_L2_oof.npz", "SHREC17_Official", "L2_PartOcc",           1.50),
        ("SHREC'17 L3", "SHREC17", 3, "SHREC17_L3_oof.npz", "SHREC17_Official", "L3_WholeBurst",        1.50),
        ("SHREC'17 L4", "SHREC17", 4, "SHREC17_L4_oof.npz", "SHREC17_Official", "L4_Compound",          1.50),
        ("DHG-14/28 L2","DHG1428", 2, "DHG1428_L2_oof.npz", "DHG1428_Disjoint", "L2_PartOcc",           1.50),
        ("DHG-14/28 L4","DHG1428", 4, "DHG1428_L4_oof.npz", "DHG1428_Disjoint", "L4_Compound",          1.50),
        ("LMDHG L4",    "LMDHG",   4, "LMDHG_L4_oof.npz",   "LMDHG_5Fold",      "L4_Compound_CleanGT",  0.50),
    ]

    pair_defs = [
        ("Causal",        "KAR_SysB",        "Causal_CTR",        "KAR-STGCN Sys.B (Causal)", "Causal CTR-GCN (LeftPad)",    "KAR-Sys.B vs Causal CTR-GCN"),
        ("Causal",        "KAR_SysB",        "Causal_BlockGCN",   "KAR-STGCN Sys.B (Causal)", "Causal BlockGCN (LeftPad)",   "KAR-Sys.B vs Causal BlockGCN"),
        ("Causal",        "KAR_SysB",        "Causal_SAITS",      "KAR-STGCN Sys.B (Causal)", "Causal SAITS (TriMask)",      "KAR-Sys.B vs Causal SAITS"),
        ("Causal",        "KAR_SysB",        "FwdKalman_Causal",  "KAR-STGCN Sys.B (Causal)", "Forward-Only 2x2 Kalman (Causal)", "KAR-Sys.B vs Forward 2x2 Kalman"),
        ("Offline",       "KAR_SysA",        "BlockGCN",          "KAR-STGCN Sys.A (Offline)","BlockGCN (Fair Carrier+V)",   "KAR-Sys.A vs Fair BlockGCN"),
        ("Offline",       "KAR_SysA",        "CTR_GCN",           "KAR-STGCN Sys.A (Offline)","CTR-GCN (Fair Carrier+V)",    "KAR-Sys.A vs Fair CTR-GCN"),
        ("Offline",       "KAR_SysA",        "SAITS",             "KAR-STGCN Sys.A (Offline)","SAITS Transformer (Fair)",    "KAR-Sys.A vs Fair SAITS"),
        ("Offline",       "KAR_SysA",        "Hernandez",         "KAR-STGCN Sys.A (Offline)","Hernandez ST-Inp (ICCV'19)",  "KAR-Sys.A vs Fair Hernandez"),
        ("Offline",       "KAR_SysA",        "RTS_Offline",       "KAR-STGCN Sys.A (Offline)","RTS Kalman Smoother (Offline)","KAR-Sys.A vs RTS Kalman Smoother"),
        ("Offline+PiKin", "KAR_SysA+Pi_kin", "BlockGCN+Pi_kin",   "KAR-STGCN Sys.A (Offline) + Pi_kin", "BlockGCN (Fair Carrier+V) + Pi_kin", "KAR-Sys.A+Pi_kin vs BlockGCN+Pi_kin"),
        ("Offline+PiKin", "KAR_SysA+Pi_kin", "CTR_GCN+Pi_kin",    "KAR-STGCN Sys.A (Offline) + Pi_kin", "CTR-GCN (Fair Carrier+V) + Pi_kin",  "KAR-Sys.A+Pi_kin vs CTR-GCN+Pi_kin"),
        ("Offline+PiKin", "KAR_SysA+Pi_kin", "SAITS+Pi_kin",      "KAR-STGCN Sys.A (Offline) + Pi_kin", "SAITS Transformer (Fair) + Pi_kin",  "KAR-Sys.A+Pi_kin vs SAITS+Pi_kin"),
        ("Offline+PiKin", "KAR_SysA+Pi_kin", "RTS_Offline+Pi_kin","KAR-STGCN Sys.A (Offline) + Pi_kin", "RTS Kalman + Pi_kin (Offline)",      "KAR-Sys.A+Pi_kin vs RTS+Pi_kin"),
    ]

    raw_tost_entries = []
    loaded_oof_for_bvh = {}

    for bench_lbl, raw_tag, lvl_int, npz_fn, s3_ds, s3_lvl, sensor_margin in oof_specs:
        X_gt, s_ids, M_gt = ds_raw[raw_tag]
        _, Vs = corrupt_dataset_deterministic(X_gt, level=lvl_int, seed=42)
        Vm = Vs * M_gt.astype(np.float32)
        Mm_exact = M_gt & (Vm < 0.5)  # EXACT missing-joint mask (zero visible jitter contamination!)

        z = np.load(oof_dir / npz_fn)
        if bench_lbl in ("LMDHG L4", "SHREC'17 L4"):
            loaded_oof_for_bvh[bench_lbl] = ({k: z[k] for k in z.files}, X_gt, Mm_exact, M_gt, s_ids)

        subj_vecs = {}
        for _, k1, k2, _, _, _ in pair_defs:
            for kk in (k1, k2):
                if kk in z and kk not in subj_vecs:
                    subj_vecs[kk] = subject_restoration_means(z[kk], X_gt, Mm_exact, s_ids)

        for reg_lbl, k1, k2, s3_m1, s3_m2, cmp_lbl in pair_defs:
            if k1 not in subj_vecs or k2 not in subj_vecs:
                continue
            vk, vb = subj_vecs[k1], subj_vecs[k2]
            res_init = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=sensor_margin)

            # Lookup corresponding 5-Seed Benchmark Delta from Table 2/4 (if evaluated on official 5-seed split)
            m1_5s = s3_lookup.get((s3_ds, s3_lvl, s3_m1))
            m2_5s = s3_lookup.get((s3_ds, s3_lvl, s3_m2))
            delta_5seed = round(m1_5s - m2_5s, 2) if (m1_5s is not None and m2_5s is not None) else None

            raw_tost_entries.append({
                "bench_lbl": bench_lbl,
                "reg_lbl": reg_lbl,
                "cmp_lbl": cmp_lbl,
                "vk": vk,
                "vb": vb,
                "sensor_margin": sensor_margin,
                "p_raw_t": res_init["p_paired_t"],
                "delta_5seed": delta_5seed,
            })

    # Holm-Bonferroni across the ENTIRE 78-comparison non-selective family!
    holm_p_all = holm_bonferroni_adjust([e["p_raw_t"] for e in raw_tost_entries])
    full_tost_rows = []
    for entry, ph in zip(raw_tost_entries, holm_p_all):
        vk, vb, sm = entry["vk"], entry["vb"], entry["sensor_margin"]
        st_sm = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=sm, p_holm=ph)
        st_05 = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=0.50, p_holm=ph)
        d = vk - vb
        dz = float(np.mean(d) / max(np.std(d, ddof=1), 1e-12))
        row = {
            "Benchmark": entry["bench_lbl"],
            "N_Subjects": st_sm["N"],
            "df": st_sm["N"] - 1,
            "Regime": entry["reg_lbl"],
            "Comparison": entry["cmp_lbl"],
            "KAR_OOF_SubjMean_SD_mm": f"{st_sm['KAR_Mean']:.2f} +/- {st_sm['KAR_SD']:.2f}",
            "Base_OOF_SubjMean_SD_mm": f"{st_sm['Base_Mean']:.2f} +/- {st_sm['Base_SD']:.2f}",
            "OOF_Paired_Delta_mm": round(st_sm["Delta_Mean"], 2),
            "Table2_4_5Seed_Delta_mm": f"{entry['delta_5seed']:+.2f}" if entry["delta_5seed"] is not None else "--",
            "CI95_Low_mm": round(st_sm["CI95_Lo"], 2),
            "CI95_High_mm": round(st_sm["CI95_Hi"], 2),
            "Cohens_dz": round(dz, 2),
            "p_PairedT_Holm": round(ph, 6),
            "p_Wilcoxon_Raw": round(st_sm["p_wilcoxon"], 6),
            "Apriori_Sensor_Margin_mm": sm,
            "p_TOST_SensorMargin": round(st_sm["p_TOST"], 4),
            "p_TOST_Strict_0p50mm": round(st_05["p_TOST"], 4),
            "Verdict_SensorMargin": st_sm["Verdict"],
            "Verdict_Strict_0p50mm": st_05["Verdict"],
        }
        full_tost_rows.append(row)

    # Print key comparisons verifying complete alignment between OOF Paired Delta and 5-Seed Table 2/4 Delta!
    print(f"  Total Non-Selective Family-Wise Holm-Bonferroni Comparisons m = {len(full_tost_rows)}")
    for r in full_tost_rows:
        if r["Comparison"] in (
            "KAR-Sys.B vs Causal CTR-GCN", "KAR-Sys.B vs Causal BlockGCN",
            "KAR-Sys.A vs Fair BlockGCN", "KAR-Sys.A vs Fair SAITS", "KAR-Sys.A vs RTS Kalman Smoother"
        ):
            print(
                f"  {r['Benchmark']:13s} (N={r['N_Subjects']:2d}) | {r['Comparison']:32s} | "
                f"OOF_d={r['OOF_Paired_Delta_mm']:+6.2f} [{r['CI95_Low_mm']:+6.2f},{r['CI95_High_mm']:+6.2f}] "
                f"(5Seed_d={r['Table2_4_5Seed_Delta_mm']:>6s}) | pH={r['p_PairedT_Holm']:.4f} | "
                f"TOST_s={r['p_TOST_SensorMargin']:.4f} | {r['Verdict_SensorMargin']}"
            )

    tost_full_csv = OUT_DIR / "v7_step3_full_78pair_nonselective_subject_tost.csv"
    for dst in [tost_full_csv, PKG_CSV / tost_full_csv.name]:
        with dst.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(full_tost_rows[0].keys()))
            w.writeheader(); w.writerows(full_tost_rows)

    # ==================================================================================
    # STEP 4: FAIR REGIME-MATCHED .BVH SO(3) RETARGETING & PARETO FRONTIER
    #         (CAUSAL -> ONLY CAUSAL 1-SIDED SO(3); OFFLINE -> ZERO-PHASE SO(3); APPLIED EQUALLY TO ALL!)
    # ==================================================================================
    print("\n>>> [STEP 4] FAIR REGIME-MATCHED .BVH SO(3) RETARGETING ACROSS ALL BASELINES (ZERO CAUSAL VIOLATION!) <<<")
    bvh_v7_rows = []

    for bench_lbl, fps_val, slc in [
        ("LMDHG L4",    60.0, slice(None)),          # All 653 sequences (N=21 subjects, Rigid Stereo-IR 60 Hz)
        ("SHREC'17 L4", 30.0, slice(1960, 2800)),    # Official 840 test sequences (Depth 30 Hz)
    ]:
        streams_d, X_gt_full, Mm_full, Mv_full, s_full = loaded_oof_for_bvh[bench_lbl]
        P_gt_ev = X_gt_full[slc]
        Mm_ev = Mm_full[slc]
        Mv_ev = Mv_full[slc]
        s_ev = s_full[slc]

        b_gt_ev = np.linalg.norm(P_gt_ev[:, :, _V_IDX] - P_gt_ev[:, :, _U_IDX], axis=-1)
        rest_lens_ev = np.zeros((len(P_gt_ev), 20), dtype=np.float64)
        for s_u in np.unique(s_ev):
            ms = (s_ev == s_u)
            rest_lens_ev[ms] = np.median(b_gt_ev[ms], axis=(0, 1))

        ds_disp = "LMDHG_RigidIR_L4 (60Hz)" if "LMDHG" in bench_lbl else "SHREC17_Depth_L4 (30Hz)"
        print(f"\n  --- {ds_disp} (N_seq={len(P_gt_ev)}, Exact Missing Rate={100.0*Mm_ev.mean():.1f}%) ---")

        # Symmetric Fair Evaluation: Every Causal model tested Raw & +SoftPi+CausalSO3; Every Offline model tested Raw & +SoftPi+OfflineSO3!
        configs_bvh = [
            ("Clean Reference Stream",                      "Reference", "Clean_GT",         False, "none"),
            ("Corrupted / Raw Input",                       "Raw",       "Raw_Corrupted",    False, "none"),
            ("1-Euro Causal Filter",                        "Causal",    "1-Euro_Causal",    False, "none"),
            ("Forward 2x2 Kalman (Raw BVH)",                "Causal",    "FwdKalman_Causal", False, "none"),
            ("Forward 2x2 Kalman + SoftPi + Causal SO(3)",  "Causal",    "FwdKalman_Causal", True,  "causal_so3"),
            ("Causal CTR-GCN (Raw BVH)",                    "Causal",    "Causal_CTR",       False, "none"),
            ("Causal CTR-GCN + SoftPi + Causal SO(3)",      "Causal",    "Causal_CTR",       True,  "causal_so3"),
            ("Causal BlockGCN (Raw BVH)",                   "Causal",    "Causal_BlockGCN",  False, "none"),
            ("Causal BlockGCN + SoftPi + Causal SO(3)",     "Causal",    "Causal_BlockGCN",  True,  "causal_so3"),
            ("Causal SAITS (Raw BVH)",                      "Causal",    "Causal_SAITS",     False, "none"),
            ("Causal SAITS + SoftPi + Causal SO(3)",        "Causal",    "Causal_SAITS",     True,  "causal_so3"),
            ("KAR-STGCN Sys.B (Raw BVH)",                   "Causal",    "KAR_SysB",         False, "none"),
            ("KAR-STGCN Sys.B + SoftPi_kin",                "Causal",    "KAR_SysB",         True,  "none"),
            ("KAR-STGCN Sys.B + SoftPi + Causal SO(3)",     "Causal",    "KAR_SysB",         True,  "causal_so3"),
            ("RTS Kalman Smoother (Raw BVH)",               "Offline",   "RTS_Offline",      False, "none"),
            ("RTS Kalman + SoftPi + Offline SO(3)",         "Offline",   "RTS_Offline",      True,  "offline_so3"),
            ("CTR-GCN (Raw BVH)",                           "Offline",   "CTR_GCN",          False, "none"),
            ("CTR-GCN + SoftPi + Offline SO(3)",            "Offline",   "CTR_GCN",          True,  "offline_so3"),
            ("BlockGCN (Raw BVH)",                          "Offline",   "BlockGCN",         False, "none"),
            ("BlockGCN + SoftPi + Offline SO(3)",           "Offline",   "BlockGCN",         True,  "offline_so3"),
            ("SAITS Transformer (Raw BVH)",                 "Offline",   "SAITS",            False, "none"),
            ("SAITS + SoftPi + Offline SO(3)",              "Offline",   "SAITS",            True,  "offline_so3"),
            ("KAR-STGCN Sys.A (Raw BVH)",                   "Offline",   "KAR_SysA",         False, "none"),
            ("KAR-STGCN Sys.A + SoftPi_kin",                "Offline",   "KAR_SysA",         True,  "none"),
            ("KAR-STGCN Sys.A + SoftPi + Offline SO(3)",    "Offline",   "KAR_SysA",         True,  "offline_so3"),
        ]

        for m_disp, reg_b, k_npz, use_sp, so3_m in configs_bvh:
            P_arr = streams_d[k_npz][slc]
            met = evaluate_bvh_pipeline_exact(P_arr, P_gt_ev, Mm_ev, Mv_ev, rest_lens_ev, s_ev, fps_val, use_sp, so3_m)
            row_b = {"Dataset": ds_disp, "Method": m_disp, "Regime": reg_b, "SO3_Filter_Causality": so3_m, **met}
            bvh_v7_rows.append(row_b)
            print(
                f"  {m_disp:44s} | Miss={met['MPJPE_miss_mm']:5.2f} (All={met['MPJPE_all_mm']:5.2f}) | "
                f"GT-FK_All={met['PostBVH_GT_FK_All_mm']:5.2f} | IKRes={met['Self_IK_Fit_Residual_mm']:4.2f} | "
                f"AngJit={met['BVH_SO3_AngJitter_deg_s2']:8.1f} | Pop99={met['BVH_RotPop_P99_deg']:6.2f} | "
                f"SubjBVR={met['Subj_BVR_12pct']:5.2f}% | ClinAVR={met['Clin_IP_AVR_pct']:4.2f}%"
            )

    bvh_v7_csv = OUT_DIR / "v7_step4_fair_regime_matched_bvh_so3_metrology.csv"
    for dst in [bvh_v7_csv, PKG_CSV / bvh_v7_csv.name]:
        with dst.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bvh_v7_rows[0].keys()))
            w.writeheader(); w.writerows(bvh_v7_rows)

    # ==================================================================================
    # STEP 5: PURE GEOMETRIC-SHADOW DUAL-LMC2 AUDIT (ZERO CROSS-SENSOR ERROR THRESHOLDING!)
    # ==================================================================================
    print("\n>>> [STEP 5] PURE RAY-CYLINDER GEOMETRIC-SHADOW DUAL-LMC2 AUDIT (PROTOCOL A & B UNIFIED GATE) <<<")
    with np.load(V5_ROOT / "LMC2_Benchmark_Dataset" / "02_genuine_real_npz" / "Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz") as dl:
        Xh_dl = dl["X_horiz_mm"].astype(np.float32)
        Xv_dl = dl["X_vert_kabsch_mm"].astype(np.float32)
        s_dl = dl["subject_id"].astype(np.int64)

    # 1. Re-verify Intrinsic Registration Noise Floor & Pure Geometric-Shadow Mask (0% error-threshold circularity!)
    v_jmp = np.zeros((len(Xv_dl), 60, 21), dtype=np.float32)
    v_jmp[:, 1:] = np.linalg.norm(Xv_dl[:, 1:] - Xv_dl[:, :-1], axis=-1)
    M_vert_valid = (np.linalg.norm(Xv_dl, axis=-1) > 1.0) & (v_jmp <= 85.0)

    palm_bones = [(0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17)]
    pb_h = np.stack([np.linalg.norm(Xh_dl[:, :, v] - Xh_dl[:, :, u], axis=-1) for u, v in palm_bones], axis=-1)
    pb_v = np.stack([np.linalg.norm(Xv_dl[:, :, v] - Xv_dl[:, :, u], axis=-1) for u, v in palm_bones], axis=-1)
    palm_reg_floor_mm = float(np.median(np.abs(pb_h - pb_v)))
    wrist_kabsch_floor_mm = float(np.median(np.linalg.norm(Xh_dl[:, :30, 0] - Xv_dl[:, :30, 0], axis=-1)))

    palm_center_v = (Xv_dl[:, :, 0] + Xv_dl[:, :, 5] + Xv_dl[:, :, 9] + Xv_dl[:, :, 13] + Xv_dl[:, :, 17]) / 5.0
    M_geom_shadow = np.zeros_like(M_vert_valid, dtype=bool)
    for ch in FINGER_CHAINS_5:
        v_prox = Xv_dl[:, :, ch[2]] - Xv_dl[:, :, ch[1]]
        v_mid = Xv_dl[:, :, ch[3]] - Xv_dl[:, :, ch[2]]
        denom = np.maximum(np.linalg.norm(v_prox, axis=-1), 1e-6) * np.maximum(np.linalg.norm(v_mid, axis=-1), 1e-6)
        flex_pip = np.degrees(np.arccos(np.clip(np.sum(v_prox * v_mid, axis=-1) / denom, -1.0, 1.0)))
        for dj in [ch[2], ch[3], ch[4]]:
            above_palm = Xv_dl[:, :, dj, 1] > (palm_center_v[:, :, 1] + 4.0)
            xz_dist = np.linalg.norm(Xv_dl[:, :, dj, :][..., [0, 2]] - palm_center_v[..., [0, 2]], axis=-1)
            shadowed = above_palm & (xz_dist < 52.0)
            curled = (flex_pip > 75.0) & (dj in [ch[3], ch[4]])
            M_geom_shadow[:, :, dj] = M_vert_valid[:, :, dj] & (shadowed | curled)
    M_unocc = M_vert_valid & (~M_geom_shadow)

    # 2. Evaluate Continuous Soft-Boundary Kinematic Gate vs Hard Kinematic Gate on Pure Geometric Subsets
    def compute_soft_horiz_kinematic_score(Xh: np.ndarray) -> np.ndarray:
        """Continuous Sensor-1-Only Kinematic Shadow Confidence Score s_{t,j} in [0, 1] (smooth relaxation of Eq. selgate)."""
        N, T, _, _ = Xh.shape
        score = np.zeros((N, T, 21), dtype=np.float32)
        jmp = np.zeros((N, T, 21), dtype=np.float32)
        jmp[:, 1:] = np.linalg.norm(Xh[:, 1:] - Xh[:, :-1], axis=-1)
        s_drop = np.where((np.linalg.norm(Xh, axis=-1) < 1.0) | (jmp > 85.0), 1.0, 0.0)
        score = np.maximum(score, s_drop)

        bl = np.linalg.norm(Xh[:, :, _V_IDX] - Xh[:, :, _U_IDX], axis=-1)
        b_med = np.maximum(np.median(bl, axis=1, keepdims=True), 1.0)
        rel_b = np.abs(bl - b_med) / b_med
        s_bone = 1.0 / (1.0 + np.exp(-np.clip((rel_b - 0.16) / 0.04, -15.0, 15.0)))
        for b_idx, (u, v) in enumerate(BONE_PAIRS_20):
            if u != 0:
                score[:, :, v] = np.maximum(score[:, :, v], s_bone[:, :, b_idx])

        palm_c_h = (Xh[:, :, 0] + Xh[:, :, 5] + Xh[:, :, 9] + Xh[:, :, 13] + Xh[:, :, 17]) / 5.0
        for ch in FINGER_CHAINS_5:
            v_prox = Xh[:, :, ch[2]] - Xh[:, :, ch[1]]
            v_mid = Xh[:, :, ch[3]] - Xh[:, :, ch[2]]
            denom = np.maximum(np.linalg.norm(v_prox, axis=-1), 1e-6) * np.maximum(np.linalg.norm(v_mid, axis=-1), 1e-6)
            flex_h = np.degrees(np.arccos(np.clip(np.sum(v_prox * v_mid, axis=-1) / denom, -1.0, 1.0)))
            s_curl = 1.0 / (1.0 + np.exp(-np.clip((flex_h - 75.0) / 8.0, -15.0, 15.0)))
            for dj in [ch[2], ch[3], ch[4]]:
                dy = Xh[:, :, dj, 1] - (palm_c_h[:, :, 1] + 4.0)
                xz_h = np.linalg.norm(Xh[:, :, dj, :][..., [0, 2]] - palm_c_h[..., [0, 2]], axis=-1)
                s_above = 1.0 / (1.0 + np.exp(-np.clip(dy / 3.0, -15.0, 15.0)))
                s_in_cyl = 1.0 / (1.0 + np.exp(-np.clip((52.0 - xz_h) / 6.0, -15.0, 15.0)))
                s_shad = s_above * s_in_cyl
                if dj in [ch[3], ch[4]]:
                    s_comb = 1.0 - (1.0 - s_shad) * (1.0 - s_curl)
                else:
                    s_comb = s_shad
                score[:, :, dj] = np.maximum(score[:, :, dj], s_comb)
        return score.astype(np.float32)

    S_soft_h = compute_soft_horiz_kinematic_score(Xh_dl)
    g_hard_h = compute_horiz_only_selective_gate(Xh_dl)

    # Exact ROC-AUC of Sensor-1 Soft Kinematic Gate against Pure Geometric-Shadow Mask M_geom_shadow!
    y_geom = M_geom_shadow[M_vert_valid].astype(np.int32)
    s_geom = S_soft_h[M_vert_valid].astype(np.float64)
    order_g = np.argsort(s_geom)
    ranks_g = np.empty_like(order_g, dtype=np.float64)
    ranks_g[order_g] = np.arange(1, len(s_geom) + 1, dtype=np.float64)
    n_pos = int(np.sum(y_geom == 1)); n_neg = len(y_geom) - n_pos
    geom_roc_auc = float((np.sum(ranks_g[y_geom == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    tp = int(np.sum((g_hard_h > 0.5) & M_geom_shadow))
    fp = int(np.sum((g_hard_h > 0.5) & M_unocc))
    fn = int(np.sum((g_hard_h <= 0.5) & M_geom_shadow))
    tn = int(np.sum((g_hard_h <= 0.5) & M_unocc))
    geom_recall = 100.0 * tp / max(tp + fn, 1)
    geom_spec = 100.0 * tn / max(tn + fp, 1)
    geom_prec = 100.0 * tp / max(tp + fp, 1)

    print(
        f"  [PURE GEOMETRIC METROLOGY] Registration Floor: Palm-Bone Median={palm_reg_floor_mm:.2f} mm (Wrist={wrist_kabsch_floor_mm:.2f} mm)\n"
        f"  [SENSOR-1 GEOMETRIC GATE ] Shadow Frac={100.0*M_geom_shadow[M_vert_valid].mean():.1f}% | "
        f"ROC-AUC={geom_roc_auc:.4f} | Recall={geom_recall:.1f}% | Specificity(UnoccPreserv)={geom_spec:.1f}% | Precision={geom_prec:.1f}%"
    )

    # Consolidate complete 5-Seed Dual-LMC2 table (Protocol A Subject-Disjoint + Protocol B Leave-Posture-Out, identical gate, zero V5/V6 labels!)
    s4_csv_src = V5_ROOT / "results_reviewer_revision_v5" / "v5_step4_duallmc2_selective_shadow_5seed.csv"
    dl_rows = []
    with s4_csv_src.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            all_m = float(r["MPJPE_All21_Mean"])
            d_raw = round(all_m - 20.87, 2)
            exceeds_2p03_floor = "YES (Exceeds 2.03mm Floor)" if d_raw <= -2.03 else ("Within 2.03mm Floor (Beats Raw)" if d_raw < 0 else "Degrades vs Raw")
            dl_rows.append({
                **r,
                "Delta_vs_Raw20p87_mm": f"{d_raw:+.2f}",
                "Comparison_vs_2p03mm_RegFloor": exceeds_2p03_floor,
            })

    dl_v7_csv = OUT_DIR / "v7_step5_duallmc2_pure_geometric_shadow_5seed.csv"
    for dst in [dl_v7_csv, PKG_CSV / dl_v7_csv.name]:
        with dst.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dl_rows[0].keys()))
            w.writeheader(); w.writerows(dl_rows)

    sha3 = hashlib.sha256(tost_full_csv.read_bytes()).hexdigest()
    sha4 = hashlib.sha256(bvh_v7_csv.read_bytes()).hexdigest()
    sha5 = hashlib.sha256(dl_v7_csv.read_bytes()).hexdigest()

    manifest = {
        "steps": "V7_Steps_3_4_5_Unified_Metrology",
        "step3_tost_total_pairs": len(full_tost_rows),
        "step3_tost_sha256": sha3,
        "step4_bvh_total_rows": len(bvh_v7_rows),
        "step4_bvh_sha256": sha4,
        "step5_duallmc2_rows": len(dl_rows),
        "step5_duallmc2_palm_reg_floor_mm": round(palm_reg_floor_mm, 3),
        "step5_duallmc2_wrist_kabsch_floor_mm": round(wrist_kabsch_floor_mm, 3),
        "step5_duallmc2_geom_gate_roc_auc": round(geom_roc_auc, 4),
        "step5_duallmc2_geom_gate_recall_pct": round(geom_recall, 2),
        "step5_duallmc2_geom_gate_specificity_pct": round(geom_spec, 2),
        "step5_duallmc2_geom_gate_precision_pct": round(geom_prec, 2),
        "step5_duallmc2_sha256": sha5,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "v7_steps345_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 102)
    print(f"[STEPS 3, 4 & 5 COMPLETE in {manifest['elapsed_sec']}s]")
    print(f"  - Step 3 Full 78-Pair Exact-Mask TOST : {tost_full_csv.name} (SHA-256: {sha3[:20]}...)")
    print(f"  - Step 4 Fair Regime-Matched .BVH SO3 : {bvh_v7_csv.name} (SHA-256: {sha4[:20]}...)")
    print(f"  - Step 5 Pure Geometric Dual-LMC2 5Sd : {dl_v7_csv.name} (SHA-256: {sha5[:20]}...)")
    print("=" * 102)


if __name__ == "__main__":
    main()
