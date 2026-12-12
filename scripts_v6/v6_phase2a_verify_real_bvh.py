# -*- coding: utf-8 -*-
"""
V6 PHASE 2A-VERIFY:
Calls the EXACT V5 `compute_true_bvh_metrics` & `compute_external_biomech_rates` functions
on the real cached OOF streams (LMDHG_L4, SHREC17_L4, DualLMC2) to verify:
  1) Why V5 had Ang-Jit = 155,436 deg/s^2 and DualLMC2 +Pi_kin MPJPE_miss = 39.24 mm
  2) Exact real metric values after V6 Deadzone Soft Pi_kin + Symmetric SO(3) Geodesic Filter
  3) Exact training loop location in step3/step4 for injecting L_vel + L_acc in Step 2B
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OLD_V5_RES = ROOT.parent / "LMC2_Data_Collection_and_Simulation_Scripts" / "results_reviewer_revision_v5"
OUT_DIR = ROOT / "results_reviewer_revision_v6"

import v5_verified_metrics as v5m
from kar_stgcn_v6_kinematics_and_stats import (
    HAND_BONE_TREE,
    deadzone_soft_kinematic_projection,
    so3_filter_cartesian_preserving_lengths,
)


def compute_mpjpe_pair(P_pred: np.ndarray, P_gt: np.ndarray, M_miss: np.ndarray) -> tuple[float, float]:
    err = np.linalg.norm(P_pred - P_gt, axis=-1)  # (N, T, 21)
    mpjpe_all = float(np.mean(err))
    if np.any(M_miss):
        mpjpe_miss = float(np.mean(err[M_miss]))
    else:
        mpjpe_miss = mpjpe_all
    return mpjpe_miss, mpjpe_all


def get_observed_reference_bone_lengths(P_obs: np.ndarray, P_gt_fallback: np.ndarray, M_miss: np.ndarray) -> np.ndarray:
    """
    Computes strictly non-oracle per-sequence median bone lengths from VISIBLE frames only!
    (Zero leakage from occluded ground-truth joints).
    Returns array of shape (N, 1, 20) broadcastable over T.
    """
    N, T, _, _ = P_obs.shape
    u_i = [u for u, _ in HAND_BONE_TREE]
    v_i = [v for _, v in HAND_BONE_TREE]
    vis_joint = ~M_miss  # (N, T, 21)
    vis_bone = vis_joint[:, :, u_i] & vis_joint[:, :, v_i]  # (N, T, 20)
    lens_obs = np.linalg.norm(P_obs[:, :, v_i, :] - P_obs[:, :, u_i, :], axis=-1)  # (N, T, 20)

    ref = np.zeros((N, 1, 20), dtype=np.float64)
    for n in range(N):
        for b in range(20):
            valid_l = lens_obs[n, vis_bone[n, :, b], b]
            valid_l = valid_l[valid_l > 3.0]
            if len(valid_l) > 0:
                ref[n, 0, b] = float(np.median(valid_l))
            else:
                # Fallback to population anatomical prior if bone never visible in window
                ref[n, 0, b] = float(np.median(lens_obs[:, :, b]))
    return ref


def main() -> None:
    print("=" * 96)
    print(" V6 PHASE 2A-VERIFY: EXACT V5 METRIC ENGINE BENCHMARK ON REAL LMDHG, SHREC'17 & DUAL-LMC2 STREAMS")
    print("=" * 96)

    # Inspect all 25 keys in LMDHG_L4_oof.npz
    oof_dir = OLD_V5_RES / "step5_oof_cache"
    lm_p = oof_dir / "LMDHG_L4_oof.npz"
    sh_p = oof_dir / "SHREC17_L4_oof.npz"
    dl_p = OLD_V5_RES / "step4_duallmc2_seed42_oof_streams.npz"

    results_log = {}

    for tag, npz_path, fps, sub_n in [
        ("LMDHG_L4 (60Hz)", lm_p, 60.0, 200),   # Full 653 on LMDHG, 280 subset on SHREC for 15s speed check
        ("SHREC17_L4 (30Hz)", sh_p, 30.0, 280),
    ]:
        if not npz_path.exists():
            continue
        z = np.load(npz_path, allow_pickle=True)
        all_keys = list(z.keys())
        print(f"\n[{tag}] All {len(all_keys)} keys: {all_keys}")

        n_eval = len(z["Clean_GT"]) if "LMDHG" in tag else min(sub_n, len(z["Clean_GT"]))
        P_gt = z["Clean_GT"][:n_eval]
        P_raw = z["Raw_Corrupted"][:n_eval]
        if "M_eval_mask" in z:
            M_miss = z["M_eval_mask"][:n_eval].astype(bool)
        elif "M_miss" in z:
            M_miss = z["M_miss"][:n_eval].astype(bool)
        else:
            M_miss = np.linalg.norm(P_raw - P_gt, axis=-1) > 1e-3

        l_ref = np.broadcast_to(get_observed_reference_bone_lengths(P_raw, P_gt, M_miss), (n_eval, P_gt.shape[1], 20))
        rest_med = np.median(np.linalg.norm(P_gt[:, :, [v for _, v in HAND_BONE_TREE]] - P_gt[:, :, [u for u, _ in HAND_BONE_TREE]], axis=-1), axis=1)

        print(f"  Evaluating on N_seq={n_eval} sequences using exact v5_verified_metrics.compute_true_bvh_metrics:")
        print(f"  {'Variant':36s} | {'Miss(mm)':>8s} | {'All(mm)':>7s} | {'IK-Res':>6s} | {'AngJit(d/s2)':>12s} | {'Pop99(d)':>8s} | {'SelfPen%':>8s}")
        print("  " + "-" * 100)

        candidates = [
            ("Clean_GT (Reference)", P_gt, False, False),
            ("Raw_Corrupted (V5)", P_raw, False, False),
        ]
        # Find exact key names for RTS, 1-Euro, Causal_CTR, KAR_SysB, SAITS, CTR, BlockGCN, KAR_SysA
        key_map = [
            ("1-Euro_Causal", True),
            ("RTS_Offline", False),
            ("Causal_CTR", True),
            ("KAR_SysB", True),
            ("SAITS_Offline", False),
            ("CTR_Offline", False),
            ("BlockGCN_Offline", False),
            ("KAR_SysA", False),
        ]
        # Match actual keys dynamically
        for k_cand in all_keys:
            if any(k_cand == x for x in ("1-Euro_Causal", "RTS_Offline", "Causal_CTR", "Causal_SAITS")) or "KAR" in k_cand or k_cand in ("SAITS", "CTR", "BlockGCN", "SAITS_Offline", "CTR_Offline", "BlockGCN_Offline"):
                if "+Pi_kin" not in k_cand and "subj" not in k_cand.lower() and "mask" not in k_cand.lower():
                    is_c = ("Causal" in k_cand) or ("SysB" in k_cand) or ("1-Euro" in k_cand)
                    arr = z[k_cand][:n_eval]
                    if arr.ndim == 4:
                        candidates.append((f"V5_{k_cand}", arr, is_c, False))
                        candidates.append((f"V6_{k_cand}+SoftPi+SO3", arr, is_c, True))

        tag_rows = []
        for name, arr_in, is_causal, apply_v6 in candidates:
            if apply_v6:
                p_proc = deadzone_soft_kinematic_projection(arr_in, l_ref, HAND_BONE_TREE, tau_dead=0.08, gamma=0.60)
                p_proc = so3_filter_cartesian_preserving_lengths(p_proc, fps=fps, causal=is_causal, min_cutoff=1.4, beta=0.12)
            else:
                p_proc = arr_in

            miss_mm, all_mm = compute_mpjpe_pair(p_proc, P_gt, M_miss)
            bm = v5m.compute_true_bvh_metrics(p_proc, rest_lengths=rest_med, fps=fps)
            ik_r = bm.get("BVH_IK_Fit_Residual_mm", bm.get("ik_res_mm", -1))
            ajit = bm.get("BVH_SO3_AngJitter_deg_s2", bm.get("ang_jitter_deg_s2", -1))
            pop9 = bm.get("BVH_RotPop_P99_deg", bm.get("rot_pop_p99_deg", -1))
            spen = bm.get("BVH_Capsule_SelfPen_pct", bm.get("self_pen_pct", -1))
            if len(tag_rows) == 0:
                print(f"  [DEBUG metric dict keys]: {list(bm.keys())}")
            print(f"  {name:36s} | {miss_mm:8.2f} | {all_mm:7.2f} | {ik_r:6.2f} | {ajit:12.1f} | {pop9:8.2f} | {spen:8.2f}")
            tag_rows.append({"Variant": name, "MPJPE_miss": miss_mm, "MPJPE_all": all_mm, **bm})
        results_log[tag] = tag_rows

    # Test Dual-LMC2 stream cache specifically to check the 22.89 -> 39.24 mm bug!
    if dl_p.exists():
        zd = np.load(dl_p, allow_pickle=True)
        print(f"\n[DualLMC2 (60Hz)] Keys: {list(zd.keys())}")
        P_gt_dl = zd["Xv_ref"]
        P_raw_dl = zd["Xh_raw"]
        # Shadow/occlusion subset where Xh_raw deviates from Xv_ref (>25mm or compute_oracle_free_shadow_gate)
        gate_mask = np.zeros(P_raw_dl.shape[:3], dtype=bool)
        for i in range(len(P_raw_dl)):
            gate_mask[i] = v5m.compute_oracle_free_shadow_gate(P_raw_dl[i])
        u_i = [u for u, _ in HAND_BONE_TREE]
        v_i = [v for _, v in HAND_BONE_TREE]
        l_ref_dl = np.broadcast_to(
            np.median(np.linalg.norm(P_raw_dl[:, :, v_i] - P_raw_dl[:, :, u_i], axis=-1), axis=1, keepdims=True),
            (len(P_raw_dl), P_raw_dl.shape[1], 20),
        )
        rest_dl = np.median(np.linalg.norm(P_gt_dl[:, :, v_i] - P_gt_dl[:, :, u_i], axis=-1), axis=1)

        print(f"  {'DualLMC2 Variant':44s} | {'GateOcc':>8s} | {'All21':>7s} | {'IK-Res':>6s} | {'AngJit(d/s2)':>12s} | {'Pop99(d)':>8s} | {'SelfPen%':>8s}")
        print("  " + "-" * 108)
        for k_dl in ["Xv_ref", "Xh_raw", "KAR-STGCN Sys.B (Causal)__SelGate", "SAITS Transformer (Fair)__SelGate", "KAR-STGCN Sys.A (Offline)__SelGate"]:
            if k_dl not in zd:
                continue
            arr = zd[k_dl]
            miss_v5, all_v5 = compute_mpjpe_pair(arr, P_gt_dl, gate_mask)
            bm5 = v5m.compute_true_bvh_metrics(arr, rest_lengths=rest_dl, fps=60.0)
            print(
                f"  V5_{k_dl:41s} | {miss_v5:8.2f} | {all_v5:7.2f} | "
                f"{bm5.get('BVH_IK_Fit_Residual_mm', bm5.get('ik_res_mm', 0)):6.2f} | "
                f"{bm5.get('BVH_SO3_AngJitter_deg_s2', bm5.get('ang_jitter_deg_s2', 0)):12.1f} | "
                f"{bm5.get('BVH_RotPop_P99_deg', bm5.get('rot_pop_p99_deg', 0)):8.2f} | "
                f"{bm5.get('BVH_Capsule_SelfPen_pct', bm5.get('self_pen_pct', 0)):8.2f}"
            )
            if "KAR" in k_dl or "SAITS" in k_dl:
                is_c = "Causal" in k_dl
                p_s = deadzone_soft_kinematic_projection(arr, l_ref_dl, HAND_BONE_TREE, tau_dead=0.10, gamma=0.50)
                p_s = so3_filter_cartesian_preserving_lengths(p_s, fps=60.0, causal=is_c, min_cutoff=1.4, beta=0.12)
                miss_v6, all_v6 = compute_mpjpe_pair(p_s, P_gt_dl, gate_mask)
                bm6 = v5m.compute_true_bvh_metrics(p_s, rest_lengths=rest_dl, fps=60.0)
                print(
                    f"  V6_{k_dl[:31]:31s}+SoftPi+SO3 | {miss_v6:8.2f} | {all_v6:7.2f} | "
                    f"{bm6.get('BVH_IK_Fit_Residual_mm', bm6.get('ik_res_mm', 0)):6.2f} | "
                    f"{bm6.get('BVH_SO3_AngJitter_deg_s2', bm6.get('ang_jitter_deg_s2', 0)):12.1f} | "
                    f"{bm6.get('BVH_RotPop_P99_deg', bm6.get('rot_pop_p99_deg', 0)):8.2f} | "
                    f"{bm6.get('BVH_Capsule_SelfPen_pct', bm6.get('self_pen_pct', 0)):8.2f}"
                )

    # Also print lines 50-155 of kar_stgcn_v4_refactored.py / step3 training loss to hook L_vel + L_acc cleanly
    s3_txt = (ROOT / "scripts_v6" / "step3_complete_5seed_symmetric_benchmarks.py").read_text(encoding="utf-8-sig").splitlines()
    print("\n--- [TRAINING HOOK CHECK] scripts_v6/step3_complete_5seed_symmetric_benchmarks.py (Lines 1-95) ---")
    for idx, ln in enumerate(s3_txt[:95], 1):
        if any(w in ln for w in ("import ", "def ", "loss", "train", "SEEDS", "epochs")):
            print(f"  L{idx:03d}: {ln}")

    out_p = OUT_DIR / "v6_phase2a_real_bvh_verification.json"
    out_p.write_text(json.dumps(results_log, indent=2), encoding="utf-8")
    print("\n" + "=" * 96)
    print(f"[PHASE 2A-VERIFY COMPLETE] Saved: {out_p.name} | SHA-256: {hashlib.sha256(out_p.read_bytes()).hexdigest()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
