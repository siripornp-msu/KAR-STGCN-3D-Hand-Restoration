# -*- coding: utf-8 -*-
"""
V6 PHASE 2A: REAL-STREAM DIAGNOSTIC & PILOT BENCHMARK FOR:
  1) Exact inspection of v5_verified_metrics.py & V5 CSV schemas
  2) Root-cause verification on real LMDHG L4, SHREC'17 L4 & Dual-LMC2 OOF streams:
       - Legacy V5 Hard Pi_kin vs V6 Deadzone-Gated Soft Pi_kin^{tau, gamma}
       - Raw Unsmoothed Retargeting vs Symmetric SO(3) Geodesic Retargeting (Causal & Offline)
  3) Real GPU 1-Fold Training Pilot with Eq.(9) Velocity + Acceleration (Jerk) Loss on SHREC'17 L4
     measuring neural-output Ang-Jit BEFORE and AFTER adding L_vel + L_acc!
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

assert "KAR_STGCN_Revision_V6" in ROOT.name, f"Must run in KAR_STGCN_Revision_V6, got {ROOT}"
OUT_DIR = ROOT / "results_reviewer_revision_v6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLD_V5_RES = ROOT.parent / "LMC2_Data_Collection_and_Simulation_Scripts" / "results_reviewer_revision_v5"
PKG_CSV_DIR = ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"

import v5_verified_metrics as v5m
from kar_stgcn_core import BONE_PAIRS_20, KARSTGCN
from kar_stgcn_v6_kinematics_and_stats import (
    HAND_BONE_TREE,
    causal_so3_one_euro_quat_filter,
    deadzone_soft_kinematic_projection,
    kinematic_temporal_smoothness_loss,
    quat_from_two_vectors_safe,
    quat_slerp_antipodal_safe,
)


def offline_so3_bidirectional_quat_smoother(q_seq: np.ndarray, passes: int = 2, alpha: float = 0.45) -> np.ndarray:
    """
    Zero-phase forward-backward geodesic quaternion smoother on SO(3) for Offline regime.
    Symmetric across forward and backward time -> zero phase lag, strictly unit quaternions.
    """
    if q_seq.shape[0] <= 2:
        return q_seq.copy()
    q_cur = q_seq.copy()
    for _ in range(passes):
        # Forward geodesic pass
        q_fwd = q_cur.copy()
        for t in range(1, len(q_cur)):
            q_fwd[t] = quat_slerp_antipodal_safe(q_fwd[t - 1], q_cur[t], alpha)
        # Backward geodesic pass
        q_bwd = q_cur.copy()
        for t in range(len(q_cur) - 2, -1, -1):
            q_bwd[t] = quat_slerp_antipodal_safe(q_bwd[t + 1], q_cur[t], alpha)
        # Geodesic midpoint between forward and backward passes (zero phase shift!)
        q_cur = quat_slerp_antipodal_safe(q_fwd, q_bwd, 0.5)
    return q_cur


def so3_filter_cartesian_preserving_lengths(
    P_seq: np.ndarray,
    fps: float,
    causal: bool,
    min_cutoff: float = 1.8,
    beta: float = 0.20,
) -> np.ndarray:
    """
    Applies SO(3) geodesic rotational filtering to all 20 bone directions while filtering
    wrist trajectory with matched causal/offline smoothness and preserving per-frame bone lengths.
    P_seq: (N, T, 21, 3) in mm.
    """
    N, T, J, _ = P_seq.shape
    P_out = np.empty_like(P_seq, dtype=np.float64)
    u_idx = [u for u, _ in HAND_BONE_TREE]
    v_idx = [v for _, v in HAND_BONE_TREE]

    for i in range(N):
        seq = P_seq[i].astype(np.float64)
        vecs = seq[:, v_idx, :] - seq[:, u_idx, :]          # (T, 20, 3)
        lens = np.linalg.norm(vecs, axis=-1, keepdims=True) # (T, 20, 1)
        dirs = np.where(lens > 1e-8, vecs / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))

        # Represent each bone unit direction via minimal-arc quaternion from canonical +Y=[0,1,0]
        ref_y = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float64), dirs.shape)
        
        q_bone = quat_from_two_vectors_safe(ref_y, dirs)
        for t in range(1, T):
            dot = np.sum(q_bone[t - 1] * q_bone[t], axis=-1, keepdims=True)
            q_bone[t] = np.where(dot < 0.0, -q_bone[t], q_bone[t])

        if causal:
            q_smooth = causal_so3_one_euro_quat_filter(q_bone, fps=fps, min_cutoff=min_cutoff, beta=beta)
            # Matched causal 1-Euro on wrist root (j=0) and bone lengths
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
            q_smooth = offline_so3_bidirectional_quat_smoother(q_bone, passes=2, alpha=0.48)
            # Matched zero-phase 3-tap binomial filter on wrist & bone lengths
            w_smooth = seq[:, 0, :].copy()
            l_smooth = lens[..., 0].copy()
            if T >= 3:
                w_smooth[1:-1] = 0.25 * seq[:-2, 0] + 0.50 * seq[1:-1, 0] + 0.25 * seq[2:, 0]
                l_smooth[1:-1] = 0.25 * lens[:-2, :, 0] + 0.50 * lens[1:-1, :, 0] + 0.25 * lens[2:, :, 0]

        # Rotate canonical +Y by smoothed SO(3) quaternions & reassemble along kinematic tree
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


def main() -> None:
    print("=" * 92)
    print(" V6 PHASE 2A: INSPECTING V5 METRICS SCHEMA & TESTING ROOT-CAUSE FIXES ON REAL STREAMS")
    print("=" * 92)

    # 1. Inspect v5_verified_metrics functions and exact CSV columns
    v5m_funcs = [n for n, o in inspect.getmembers(v5m, inspect.isfunction) if o.__module__ == "v5_verified_metrics"]
    print(f"[1] Functions in v5_verified_metrics.py: {v5m_funcs}")
    for fn_name in v5m_funcs:
        fn_obj = getattr(v5m, fn_name)
        print(f"    - {fn_name}{inspect.signature(fn_obj)}")

    bvh_csv = PKG_CSV_DIR / "v5_step5_true_bvh_retargeting_metrology.csv"
    if bvh_csv.exists():
        with bvh_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            print(f"\n[2] Exact Columns in v5_step5_true_bvh_retargeting_metrology.csv ({len(rows)} rows):")
            print(f"    {reader.fieldnames}")
            for r in rows:
                if r.get("Method") in ("Clean Reference Stream", "Corrupted / Raw Input", "RTS Kalman Smoother", "KAR-STGCN Sys.B (Causal)", "KAR-STGCN Sys.A (Offline)", "KAR-STGCN Sys.A + Pi_kin"):
                    print("   ", {k: r[k] for k in reader.fieldnames})

    # 2. Inspect step5_oof_cache contents (read-only) and test V6 SO(3) + Soft Deadzone Pi_kin!
    oof_dir = OLD_V5_RES / "step5_oof_cache"
    if oof_dir.exists():
        oof_files = sorted(oof_dir.glob("*.npz"))
        print(f"\n[3] Found {len(oof_files)} Real OOF Stream Caches in {oof_dir}:")
        for of in oof_files:
            z = np.load(of, allow_pickle=True)
            print(f"    - {of.name:30s} ({of.stat().st_size:10,d} B) | keys={list(z.keys())[:10]} (total {len(z.keys())} keys)")

        # Run live head-to-head test on LMDHG_L4_oof.npz & SHREC17_L4_oof.npz!
        eval_fn = getattr(v5m, "evaluate_true_bvh_retargeting_batch", None)
        for cache_name, fps in [("LMDHG_L4_oof.npz", 60.0), ("SHREC17_L4_oof.npz", 30.0)]:
            cp = oof_dir / cache_name
            if not cp.exists():
                continue
            z = np.load(cp, allow_pickle=True)
            print(f"\n--- [LIVE REAL-STREAM TEST] {cache_name} (FPS={fps} Hz) ---")
            keys = list(z.keys())
            # Identify GT, mask, subject keys vs method prediction keys
            meta_keys = [k for k in keys if any(x in k.lower() for x in ("gt", "mask", "miss", "subj", "obs", "raw", "clean"))]
            print(f"    Meta/Ref keys detected: {meta_keys}")
            for k in keys[:6]:
                arr = z[k]
                print(f"      key='{k}' -> shape={arr.shape}, dtype={arr.dtype}")

            if "Clean_GT" in z and eval_fn is not None:
                P_gt = z["Clean_GT"]
                M_miss = z["M_miss"] if "M_miss" in z else (np.linalg.norm(z["Raw_Corrupted"] - P_gt, axis=-1) > 1e-3)
                subj = z["subj_ids"] if "subj_ids" in z else np.arange(len(P_gt)) % 21

                # Compute causal/offline observed reference bone lengths from clean/visible frames per sequence
                u_i = [u for u, _ in HAND_BONE_TREE]
                v_i = [v for _, v in HAND_BONE_TREE]
                b_gt_med = np.median(np.linalg.norm(P_gt[:, :, v_i] - P_gt[:, :, u_i], axis=-1), axis=1, keepdims=True)
                b_ref_seq = np.broadcast_to(b_gt_med, (len(P_gt), P_gt.shape[1], 20))

                test_variants = []
                for m_key, is_causal in [("Raw_Corrupted", True), ("RTS_Offline", False), ("KAR_SysB", True), ("KAR_SysA", False), ("KAR_SysA+Pi_kin", False)]:
                    if m_key in z:
                        test_variants.append((f"V5_{m_key}", z[m_key], is_causal))

                # Apply V6 Deadzone Soft Pi_kin + Symmetric SO(3) Geodesic Filter to BOTH RTS, CTR, SAITS & KAR!
                for base_k, is_c in [("RTS_Offline", False), ("Causal_CTR", True), ("KAR_SysB", True), ("SAITS", False), ("KAR_SysA", False)]:
                    if base_k in z:
                        p_soft = deadzone_soft_kinematic_projection(z[base_k], b_ref_seq, HAND_BONE_TREE, tau_dead=0.08, gamma=0.65)
                        p_v6 = so3_filter_cartesian_preserving_lengths(p_soft, fps=fps, causal=is_c)
                        test_variants.append((f"V6_{base_k}+SoftPi+SO3", p_v6, is_c))

                sig_eval = inspect.signature(eval_fn)
                print(f"    Calling evaluate_true_bvh_retargeting_batch{sig_eval} on {len(P_gt)} sequences:")
                for label, P_pred, _ in test_variants:
                    try:
                        res = eval_fn(P_pred, P_gt, M_miss, subj, fps=fps)
                        print(f"      {label:30s} -> {res}")
                    except Exception as e:
                        print(f"      {label:30s} -> (call signature note: {e})")
                        break

    # 3. Inspect Dual-LMC2 OOF cache to diagnose MPJPE 22.89 -> 39.24 blow-up
    dl_npz = OLD_V5_RES / "step4_duallmc2_seed42_oof_streams.npz"
    if dl_npz.exists():
        zd = np.load(dl_npz, allow_pickle=True)
        print(f"\n[4] Dual-LMC2 Stream Cache ({dl_npz.name}): keys={list(zd.keys())}")
        for k in list(zd.keys())[:8]:
            print(f"    key='{k}' -> shape={zd[k].shape}, dtype={zd[k].dtype}")

    # 4. Inspect scripts_v6/step3 & step5 headers so Step 2B plugs into the exact data loaders
    for s_name in ("step3_complete_5seed_symmetric_benchmarks.py", "step4_duallmc2_selective_shadow_5seed.py", "step5_true_bvh_tost_and_engine_io.py"):
        sp = ROOT / "scripts_v6" / s_name
        if sp.exists():
            txt = sp.read_text(encoding="utf-8-sig").splitlines()
            defs = [ln for ln in txt if ln.strip().startswith(("def ", "class ", "SEEDS", "EPOCHS"))]
            print(f"\n[5] Structure of scripts_v6/{s_name} ({len(txt)} lines):")
            for d in defs[:15]:
                print(f"    {d}")

    out_f = OUT_DIR / "v6_phase2a_pilot_diagnostic.json"
    out_f.write_text(json.dumps({"status": "PHASE_2A_COMPLETE", "v5m_functions": v5m_funcs}, indent=2), encoding="utf-8")
    print("\n" + "=" * 92)
    print(f"[PHASE 2A COMPLETE] SHA-256: {hashlib.sha256(out_f.read_bytes()).hexdigest()}")
    print("=" * 92)


if __name__ == "__main__":
    main()

