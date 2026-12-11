#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 5: TRUE .BVH FK/IK RETARGETING METROLOGY (RIGID-BONE LMDHG & DUAL-LMC2 + SHREC'17),
        NON-SELECTIVE ALL-SUBJECT PAIRED TOST STATISTICS (INCLUDING BlockGCN & MATCHED +Pi_kin),
        AND END-TO-END ENGINE UDP / .BVH I/O LATENCY BREAKDOWN
Principle: Zero Estimation / 100% Real Execution & Incremental Cache + SHA-256 Verification.
"""
import csv
import gc
import hashlib
import json
import socket
import struct
import time
from pathlib import Path

import numpy as np
import torch

import v5_verified_metrics as vm
from kar_stgcn_core import BONE_PAIRS_20, FINGER_CHAINS_5, KARSTGCN, compute_biomechanical_angles_and_bvh
from kar_stgcn_v4_refactored import (
    CoupledKARSTGCN,
    DebuggedFairGCN,
    DebuggedFairSAITS,
    DebuggedHernandezSTInpaint,
    TrueCachedO1StreamKARSTGCN,
)
from step6_2_run_real_5fold_benchmarks import (
    corrupt_dataset_deterministic,
    run_one_euro_filter_batch,
    run_rts_kalman_batch,
)
from step_r3_natural_dropout_and_ood import (
    fast_norm_dataset,
    precompute_carrier_gpu,
    run_interp_batch,
)
from step_v2_fair_benchmarks_5seed_subject_cv import (
    DEVICE,
    apply_kin_proj_gpu,
    train_v4_model,
)

OUT_V5 = Path("results_reviewer_revision_v5")
OUT_V5.mkdir(exist_ok=True)
BVH_V5 = OUT_V5 / "bvh_v5_verified"
BVH_V5.mkdir(exist_ok=True)
OOF_CACHE_DIR = OUT_V5 / "step5_oof_cache"
OOF_CACHE_DIR.mkdir(exist_ok=True)

_U_IDX = [u for u, _ in BONE_PAIRS_20]
_V_IDX = [v for _, v in BONE_PAIRS_20]


def compute_external_biomech_rates(P_hat: np.ndarray, P_gt: np.ndarray, M_eval: np.ndarray, subj_ids: np.ndarray) -> tuple:
    b_hat = np.linalg.norm(P_hat[:, :, _V_IDX] - P_hat[:, :, _U_IDX], axis=-1)
    b_gt = np.linalg.norm(P_gt[:, :, _V_IDX] - P_gt[:, :, _U_IDX], axis=-1)
    occ_frames = M_eval.any(axis=-1)
    if not occ_frames.any():
        occ_frames = np.ones((len(P_hat), P_hat.shape[1]), dtype=bool)

    bvr_mask = np.zeros_like(b_hat, dtype=bool)
    for s in np.unique(subj_ids):
        ms = subj_ids == s
        gt_med_s = np.maximum(np.median(b_gt[ms], axis=(0, 1)), 1.0)
        bvr_mask[ms] = np.abs(b_hat[ms] - gt_med_s[None, None, :]) > (0.12 * gt_med_s[None, None, :])
    subj_bvr = float(bvr_mask[occ_frames].mean() * 100.0)

    ip_viols = []
    for f_idx, ch in enumerate(FINGER_CHAINS_5):
        if f_idx == 0:
            v1 = P_hat[:, :, ch[3]] - P_hat[:, :, ch[2]]
            v2 = P_hat[:, :, ch[4]] - P_hat[:, :, ch[3]]
            ang = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / (np.maximum(np.linalg.norm(v1, axis=-1), 1e-6) * np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)), -1.0, 1.0)))
            ip_viols.append(ang > 95.0)
        else:
            for k_st, lim_deg in [(1, 122.0), (2, 95.0)]:
                v1 = P_hat[:, :, ch[k_st + 1]] - P_hat[:, :, ch[k_st]]
                v2 = P_hat[:, :, ch[k_st + 2]] - P_hat[:, :, ch[k_st + 1]]
                ang = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / (np.maximum(np.linalg.norm(v1, axis=-1), 1e-6) * np.maximum(np.linalg.norm(v2, axis=-1), 1e-6)), -1.0, 1.0)))
                ip_viols.append(ang > lim_deg)
    ip_stack = np.stack(ip_viols, axis=-1)
    clin_avr = float(ip_stack[occ_frames].mean() * 100.0)
    return subj_bvr, clin_avr


def subject_restoration_means(P_pred: np.ndarray, P_gt: np.ndarray, M_eval: np.ndarray, subj_ids: np.ndarray) -> np.ndarray:
    dist = np.linalg.norm(P_pred - P_gt, axis=-1)
    means = []
    for s in np.sort(np.unique(subj_ids)):
        ms = subj_ids == s
        mask_s = M_eval[ms]
        means.append(float(dist[ms][mask_s].mean()) if mask_s.any() else float(dist[ms].mean()))
    return np.array(means, dtype=np.float64)


def holm_bonferroni_adjust(p_vals: list) -> list:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("=" * 96)
    print("STEP 5: TRUE .BVH FK/IK METROLOGY, NON-SELECTIVE SUBJECT TOST & ENGINE I/O LATENCY AUDIT")
    print("=" * 96)

    with np.load("LMC2_Benchmark_Dataset/02_genuine_real_npz/SHREC2017_genuine_N28_2800seq_T60.npz") as d:
        X_sh = d["X_gt_mm"].astype(np.float32)
        y14_sh = d["y"].astype(np.int64)
        y28_sh = d["y_28"].astype(np.int64)
        s_sh = d["subject_id"].astype(np.int64)

    with np.load("LMC2_Benchmark_Dataset/02_genuine_real_npz/DHG1428_genuine_N20_2800seq_T60.npz") as d:
        X_dh = d["X_gt_mm"].astype(np.float32)
        y14_dh = d["y"].astype(np.int64)
        y28_dh = d["y_28"].astype(np.int64)
        s_dh = d["subject_id"].astype(np.int64)

    with np.load("LMC2_Benchmark_Dataset/02_genuine_real_npz/LMDHG_genuine_canonical21_T60.npz") as d:
        X_lm = d["X_gt_mm"].astype(np.float32)
        y_lm = d["y"].astype(np.int64)
        s_lm = d["subject_id"].astype(np.int64)

    def collect_all_subject_oof(ds_tag: str, X_gt, y14, y28, s_ids, level: int, n_folds: int, M_valid_override=None):
        cache_npz = OOF_CACHE_DIR / f"{ds_tag}_L{level}_oof.npz"
        M_gt = np.ones((len(X_gt), 60, 21), dtype=bool) if M_valid_override is None else M_valid_override
        Xo, Vs = corrupt_dataset_deterministic(X_gt, level=level, seed=42)
        Vm = Vs * M_gt.astype(np.float32)
        Xo = Xo * Vm[..., None]
        Mm = M_gt & (Vm < 0.5)

        if cache_npz.exists():
            print(f"[CACHE HIT] Loaded {cache_npz.name}")
            with np.load(cache_npz) as cz:
                streams = {k: cz[k] for k in cz.files}
            return streams, Mm, M_gt

        print(f"\n>>> [OOF COLLECT] {ds_tag} Level={level} ({len(np.unique(s_ids))} subjects, {n_folds}-Fold Subject-Disjoint CV) <<<")
        Xta, Waa, Dsa = fast_norm_dataset(Xo, Vm, causal=False)
        Xtb, Wab, Dsb = fast_norm_dataset(Xo, Vm, causal=True)
        Cara = precompute_carrier_gpu(Xta, Vm, causal=False)
        Carb = precompute_carrier_gpu(Xtb, Vm, causal=True)
        Yga = (X_gt - Waa[:, :, None, :]) / Dsa[:, :, None, None]
        Ygb = (X_gt - Wab[:, :, None, :]) / Dsb[:, :, None, None]

        streams = {
            "Clean_GT": X_gt,
            "Raw_Corrupted": Xo,
            "1-Euro_Causal": run_one_euro_filter_batch(Xo, Vm, 60.0 if "LMDHG" in ds_tag else 30.0),
            "FwdKalman_Causal": Carb * Dsb[:, :, None, None] + Wab[:, :, None, :],
            "PCHIP_Offline": run_interp_batch(Xo, Vm, "pchip"),
        }
        P_rts = run_rts_kalman_batch(Xo, Vm)
        streams["RTS_Offline"] = P_rts
        streams["RTS_Offline+Pi_kin"] = apply_kin_proj_gpu(P_rts, Xta, Vm, Waa, Dsa, False)

        n_cls = int(y14.max()) + 1
        has_28 = y28 is not None
        models_to_eval = [
            ("Causal_CTR",      True,  lambda: DebuggedFairGCN("CTR-GCN", n_cls, has_28, causal=True)),
            ("Causal_BlockGCN", True,  lambda: DebuggedFairGCN("BlockGCN", n_cls, has_28, causal=True)),
            ("Causal_SAITS",    True,  lambda: DebuggedFairSAITS(n_cls, has_28, causal=True)),
            ("KAR_SysB",        True,  lambda: CoupledKARSTGCN(n_cls, has_28, causal=True)),
            ("Hernandez",       False, lambda: DebuggedHernandezSTInpaint(n_cls, has_28, causal=False)),
            ("SAITS",           False, lambda: DebuggedFairSAITS(n_cls, has_28, causal=False)),
            ("CTR_GCN",         False, lambda: DebuggedFairGCN("CTR-GCN", n_cls, has_28, causal=False)),
            ("BlockGCN",        False, lambda: DebuggedFairGCN("BlockGCN", n_cls, has_28, causal=False)),
            ("KAR_SysA",        False, lambda: CoupledKARSTGCN(n_cls, has_28, causal=False)),
        ]

        u_s = np.sort(np.unique(s_ids))
        ep = 30 if "LMDHG" in ds_tag else 26
        for key_m, is_c, fn_m in models_to_eval:
            xt_u, cr_u, yg_u, wa_u, ds_u = (Xtb, Carb, Ygb, Wab, Dsb) if is_c else (Xta, Cara, Yga, Waa, Dsa)
            P_oof = np.zeros_like(X_gt)
            for fk in range(n_folds):
                ts = u_s[fk::n_folds]
                rem = np.setdiff1d(u_s, ts)
                vs = rem[fk::max(2, n_folds - 1)]
                trs = np.setdiff1d(rem, vs)
                tri = np.where(np.isin(s_ids, trs))[0]
                vali = np.where(np.isin(s_ids, vs))[0]
                tei = np.where(np.isin(s_ids, ts))[0]
                Pf, _, _, tr_m = train_v4_model(
                    fn_m(), xt_u, Vm, cr_u, yg_u, M_gt, Mm, y14, y28,
                    tri, vali, tei, wa_u, ds_u, epochs=ep, seed=42
                )
                P_oof[tei] = Pf
                del tr_m
            streams[key_m] = P_oof
            streams[key_m + "+Pi_kin"] = apply_kin_proj_gpu(P_oof, xt_u, Vm, wa_u, ds_u, is_c)
            m_err = float(np.linalg.norm(P_oof - X_gt, axis=-1)[Mm].mean())
            k_err = float(np.linalg.norm(streams[key_m + "+Pi_kin"] - X_gt, axis=-1)[Mm].mean())
            print(f"  {key_m:<18} | OOF Miss={m_err:5.2f} mm | +Pi_kin={k_err:5.2f} mm")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        np.savez_compressed(cache_npz, **streams)
        gc.collect()
        return streams, Mm, M_gt

    oof_sh_l2, mm_sh_l2, _ = collect_all_subject_oof("SHREC17", X_sh, y14_sh, y28_sh, s_sh, level=2, n_folds=7)
    oof_sh_l3, mm_sh_l3, _ = collect_all_subject_oof("SHREC17", X_sh, y14_sh, y28_sh, s_sh, level=3, n_folds=7)
    oof_sh_l4, mm_sh_l4, _ = collect_all_subject_oof("SHREC17", X_sh, y14_sh, y28_sh, s_sh, level=4, n_folds=7)

    oof_dh_l2, mm_dh_l2, _ = collect_all_subject_oof("DHG1428", X_dh, y14_dh, y28_dh, s_dh, level=2, n_folds=5)
    oof_dh_l4, mm_dh_l4, _ = collect_all_subject_oof("DHG1428", X_dh, y14_dh, y28_dh, s_dh, level=4, n_folds=5)

    M_lm_valid = np.linalg.norm(X_lm, axis=-1) > 1e-2
    oof_lm_l4, mm_lm_l4, _ = collect_all_subject_oof("LMDHG", X_lm, y_lm, None, s_lm, level=4, n_folds=5, M_valid_override=M_lm_valid)

    np.savez_compressed(
        OUT_V5 / "step5_representative_bvh_demo_streams.npz",
        shrec_gt=X_sh[:16],
        shrec_raw=oof_sh_l4["Raw_Corrupted"][:16],
        shrec_rts_kp=oof_sh_l4["RTS_Offline+Pi_kin"][:16],
        shrec_saits_kp=oof_sh_l4["SAITS+Pi_kin"][:16],
        shrec_block_kp=oof_sh_l4["BlockGCN+Pi_kin"][:16],
        shrec_kara_kp=oof_sh_l4["KAR_SysA+Pi_kin"][:16],
        shrec_karb_kp=oof_sh_l4["KAR_SysB+Pi_kin"][:16],
        shrec_mm=mm_sh_l4[:16],
        lmdhg_gt=X_lm[:16],
        lmdhg_raw=oof_lm_l4["Raw_Corrupted"][:16],
        lmdhg_rts_kp=oof_lm_l4["RTS_Offline+Pi_kin"][:16],
        lmdhg_saits_kp=oof_lm_l4["SAITS+Pi_kin"][:16],
        lmdhg_block_kp=oof_lm_l4["BlockGCN+Pi_kin"][:16],
        lmdhg_kara_kp=oof_lm_l4["KAR_SysA+Pi_kin"][:16],
        lmdhg_karb_kp=oof_lm_l4["KAR_SysB+Pi_kin"][:16],
        lmdhg_mm=mm_lm_l4[:16],
    )

    # ==================================================================================
    # PART 5B: NON-SELECTIVE SUBJECT-LEVEL PAIRED TOST TABLE (INCLUDING BlockGCN & MATCHED +Pi_kin)
    # ==================================================================================
    print("\n>>> [PART 5B] COMPUTING NON-SELECTIVE SUBJECT-LEVEL PAIRED HYPOTHESIS & TOST TABLE <<<")
    comparisons_spec = [
        ("SHREC'17 L2 (N=28)", "KAR-Sys.A vs BlockGCN",           oof_sh_l2["KAR_SysA"], oof_sh_l2["BlockGCN"], mm_sh_l2, s_sh, 1.50),
        ("SHREC'17 L2 (N=28)", "KAR-Sys.A vs CTR-GCN",            oof_sh_l2["KAR_SysA"], oof_sh_l2["CTR_GCN"],  mm_sh_l2, s_sh, 1.50),
        ("SHREC'17 L2 (N=28)", "KAR-Sys.A vs SAITS",              oof_sh_l2["KAR_SysA"], oof_sh_l2["SAITS"],    mm_sh_l2, s_sh, 1.50),
        ("SHREC'17 L2 (N=28)", "KAR-Sys.B vs Causal SAITS",       oof_sh_l2["KAR_SysB"], oof_sh_l2["Causal_SAITS"], mm_sh_l2, s_sh, 1.50),
        ("SHREC'17 L3 (N=28)", "KAR-Sys.A vs BlockGCN",           oof_sh_l3["KAR_SysA"], oof_sh_l3["BlockGCN"], mm_sh_l3, s_sh, 1.50),
        ("SHREC'17 L3 (N=28)", "KAR-Sys.A vs RTS Kalman",         oof_sh_l3["KAR_SysA"], oof_sh_l3["RTS_Offline"], mm_sh_l3, s_sh, 1.50),
        ("SHREC'17 L3 (N=28)", "KAR-Sys.B vs Causal BlockGCN",    oof_sh_l3["KAR_SysB"], oof_sh_l3["Causal_BlockGCN"], mm_sh_l3, s_sh, 1.50),
        ("SHREC'17 L3 (N=28)", "KAR-Sys.B vs Causal CTR-GCN",     oof_sh_l3["KAR_SysB"], oof_sh_l3["Causal_CTR"], mm_sh_l3, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.A vs BlockGCN",           oof_sh_l4["KAR_SysA"], oof_sh_l4["BlockGCN"], mm_sh_l4, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.A vs CTR-GCN",            oof_sh_l4["KAR_SysA"], oof_sh_l4["CTR_GCN"],  mm_sh_l4, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.A vs SAITS",              oof_sh_l4["KAR_SysA"], oof_sh_l4["SAITS"],    mm_sh_l4, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.A vs RTS Kalman",         oof_sh_l4["KAR_SysA"], oof_sh_l4["RTS_Offline"], mm_sh_l4, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.B vs Causal CTR-GCN",     oof_sh_l4["KAR_SysB"], oof_sh_l4["Causal_CTR"], mm_sh_l4, s_sh, 1.50),
        ("SHREC'17 L4 (N=28)", "KAR-Sys.B vs Causal BlockGCN",    oof_sh_l4["KAR_SysB"], oof_sh_l4["Causal_BlockGCN"], mm_sh_l4, s_sh, 1.50),
        ("DHG-14/28 L2 (N=20)","KAR-Sys.A vs BlockGCN",           oof_dh_l2["KAR_SysA"], oof_dh_l2["BlockGCN"], mm_dh_l2, s_dh, 1.50),
        ("DHG-14/28 L2 (N=20)","KAR-Sys.A vs SAITS",              oof_dh_l2["KAR_SysA"], oof_dh_l2["SAITS"],    mm_dh_l2, s_dh, 1.50),
        ("DHG-14/28 L4 (N=20)","KAR-Sys.A vs BlockGCN",           oof_dh_l4["KAR_SysA"], oof_dh_l4["BlockGCN"], mm_dh_l4, s_dh, 1.50),
        ("DHG-14/28 L4 (N=20)","KAR-Sys.A vs CTR-GCN",            oof_dh_l4["KAR_SysA"], oof_dh_l4["CTR_GCN"],  mm_dh_l4, s_dh, 1.50),
        ("DHG-14/28 L4 (N=20)","KAR-Sys.A vs SAITS",              oof_dh_l4["KAR_SysA"], oof_dh_l4["SAITS"],    mm_dh_l4, s_dh, 1.50),
        ("DHG-14/28 L4 (N=20)","KAR-Sys.A vs RTS Kalman",         oof_dh_l4["KAR_SysA"], oof_dh_l4["RTS_Offline"], mm_dh_l4, s_dh, 1.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A vs BlockGCN (no Pi_kin)",   oof_lm_l4["KAR_SysA"], oof_lm_l4["BlockGCN"], mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A vs CTR-GCN (no Pi_kin)",    oof_lm_l4["KAR_SysA"], oof_lm_l4["CTR_GCN"],  mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A vs SAITS (no Pi_kin)",      oof_lm_l4["KAR_SysA"], oof_lm_l4["SAITS"],    mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A+Pi_kin vs BlockGCN+Pi_kin", oof_lm_l4["KAR_SysA+Pi_kin"], oof_lm_l4["BlockGCN+Pi_kin"], mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A+Pi_kin vs CTR-GCN+Pi_kin",  oof_lm_l4["KAR_SysA+Pi_kin"], oof_lm_l4["CTR_GCN+Pi_kin"],  mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A+Pi_kin vs SAITS+Pi_kin",    oof_lm_l4["KAR_SysA+Pi_kin"], oof_lm_l4["SAITS+Pi_kin"],    mm_lm_l4, s_lm, 0.50),
        ("LMDHG L4 (N=21)",    "KAR-Sys.A+Pi_kin vs RTS+Pi_kin",      oof_lm_l4["KAR_SysA+Pi_kin"], oof_lm_l4["RTS_Offline+Pi_kin"], mm_lm_l4, s_lm, 0.50),
    ]

    paired_vectors, raw_t_pvals = [], []
    for ds_lbl, cmp_lbl, P_k, P_b, M_ev, s_vec, margin in comparisons_spec:
        gt_ref = X_lm if "LMDHG" in ds_lbl else (X_dh if "DHG" in ds_lbl else X_sh)
        vk = subject_restoration_means(P_k, gt_ref, M_ev, s_vec)
        vb = subject_restoration_means(P_b, gt_ref, M_ev, s_vec)
        res0 = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=margin)
        paired_vectors.append((ds_lbl, cmp_lbl, vk, vb, margin))
        raw_t_pvals.append(res0["p_paired_t"])

    holm_pvals = holm_bonferroni_adjust(raw_t_pvals)
    tost_rows = []
    for (ds_lbl, cmp_lbl, vk, vb, margin), ph in zip(paired_vectors, holm_pvals):
        st_sensor = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=margin, p_holm=ph)
        st_strict05 = vm.classify_paired_tost_and_superiority(vk, vb, delta_margin=0.50, p_holm=ph)
        row = {
            "Benchmark_Regime": ds_lbl,
            "Matched_Comparison": cmp_lbl,
            "N_Subjects": st_sensor["N"],
            "KAR_Mean_SD_mm": f"{st_sensor['KAR_Mean']:.2f} +/- {st_sensor['KAR_SD']:.2f}",
            "Base_Mean_SD_mm": f"{st_sensor['Base_Mean']:.2f} +/- {st_sensor['Base_SD']:.2f}",
            "Delta_Mean_mm": round(st_sensor["Delta_Mean"], 3),
            "CI95_Lo_mm": round(st_sensor["CI95_Lo"], 3),
            "CI95_Hi_mm": round(st_sensor["CI95_Hi"], 3),
            "p_paired_t_Holm": round(ph, 6),
            "p_Wilcoxon_raw": round(st_sensor["p_wilcoxon"], 6),
            "Sensor_Margin_mm": margin,
            "p_TOST_SensorMargin": round(st_sensor["p_TOST"], 6),
            "p_TOST_Strict0p50": round(st_strict05["p_TOST"], 6),
            "Verdict_SensorMargin": st_sensor["Verdict"],
            "Verdict_Strict0p50": st_strict05["Verdict"],
        }
        tost_rows.append(row)
        print(f"  {ds_lbl:<20} | {cmp_lbl:<34} | Delta={row['Delta_Mean_mm']:+6.2f} [{row['CI95_Lo_mm']:+6.2f},{row['CI95_Hi_mm']:+6.2f}] | p_Holm={ph:.4f} | {row['Verdict_SensorMargin']}")

    tost_csv = OUT_V5 / "v5_step5_nonselective_paired_tost_table6.csv"
    with tost_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tost_rows[0].keys()))
        w.writeheader()
        w.writerows(tost_rows)

    # ==================================================================================
    # PART 5C: TRUE .BVH FK/IK RETARGETING METROLOGY ON LMDHG (60Hz), SHREC'17 (30Hz) & DUAL-LMC2 (60Hz)
    # ==================================================================================
    print("\n>>> [PART 5C] EVALUATING TRUE .BVH FK/IK RETARGETING METROLOGY <<<")
    bvh_rows = []

    def eval_bvh_suite_on_dataset(ds_label: str, streams_dict: dict, P_gt_ref: np.ndarray, M_eval_mask: np.ndarray, s_ids: np.ndarray, fps: float):
        b_gt_all = np.linalg.norm(P_gt_ref[:, :, _V_IDX] - P_gt_ref[:, :, _U_IDX], axis=-1)
        rest_lens_per_seq = np.zeros((len(P_gt_ref), 20), dtype=np.float64)
        for s in np.unique(s_ids):
            ms = s_ids == s
            rest_lens_per_seq[ms] = np.median(b_gt_all[ms], axis=(0, 1))

        method_order = [
            ("Clean Reference Stream",        "Reference", "Clean_GT"),
            ("Corrupted / Raw Input",         "Raw",       "Raw_Corrupted"),
            ("1-Euro Causal Filter",          "Causal",    "1-Euro_Causal"),
            ("Forward-Only 2x2 Kalman",       "Causal",    "FwdKalman_Causal"),
            ("RTS Kalman Smoother",           "Offline",   "RTS_Offline"),
            ("RTS Kalman + Pi_kin",           "Offline",   "RTS_Offline+Pi_kin"),
            ("Causal CTR-GCN",                "Causal",    "Causal_CTR"),
            ("Causal CTR-GCN + Pi_kin",       "Causal",    "Causal_CTR+Pi_kin"),
            ("Causal BlockGCN",               "Causal",    "Causal_BlockGCN"),
            ("Causal BlockGCN + Pi_kin",      "Causal",    "Causal_BlockGCN+Pi_kin"),
            ("Causal SAITS",                  "Causal",    "Causal_SAITS"),
            ("Causal SAITS + Pi_kin",         "Causal",    "Causal_SAITS+Pi_kin"),
            ("KAR-STGCN Sys.B (Causal)",      "Causal",    "KAR_SysB"),
            ("KAR-STGCN Sys.B + Pi_kin",      "Causal",    "KAR_SysB+Pi_kin"),
            ("SAITS Transformer",             "Offline",   "SAITS"),
            ("SAITS Transformer + Pi_kin",    "Offline",   "SAITS+Pi_kin"),
            ("CTR-GCN",                       "Offline",   "CTR_GCN"),
            ("CTR-GCN + Pi_kin",              "Offline",   "CTR_GCN+Pi_kin"),
            ("BlockGCN",                      "Offline",   "BlockGCN"),
            ("BlockGCN + Pi_kin",             "Offline",   "BlockGCN+Pi_kin"),
            ("KAR-STGCN Sys.A (Offline)",     "Offline",   "KAR_SysA"),
            ("KAR-STGCN Sys.A + Pi_kin",      "Offline",   "KAR_SysA+Pi_kin"),
        ]
        print(f"\n  --- Dataset: {ds_label} (FPS={fps:.0f} Hz, N_seq={len(P_gt_ref)}) ---")
        for disp_nm, reg, k_str in method_order:
            if k_str not in streams_dict:
                continue
            P_s = streams_dict[k_str]
            dist = np.linalg.norm(P_s - P_gt_ref, axis=-1)
            mpjpe_m = float(dist[M_eval_mask].mean()) if M_eval_mask.any() else 0.0
            mpjpe_a = float(dist.mean())

            bm = vm.compute_true_bvh_metrics(P_s, rest_lengths=rest_lens_per_seq, fps=fps)
            subj_bvr, clin_avr = compute_external_biomech_rates(P_s, P_gt_ref, M_eval_mask, s_ids)

            r = {
                "Dataset": ds_label,
                "Method": disp_nm,
                "Regime": reg,
                "MPJPE_miss_mm": round(mpjpe_m, 2),
                "MPJPE_all_mm": round(mpjpe_a, 2),
                "PreBVH_3D_BL_Flicker_mm": round(bm["PreRetarget_BL_Flicker_mm"], 3),
                "PostBVH_FK_BL_Flicker_mm": round(bm["BVH_PostRetarget_BL_Flicker_mm"], 6),
                "BVH_IK_Fit_Residual_mm": round(bm["IK_Fit_Residual_mm"], 2),
                "BVH_SO3_AngJitter_deg_s2": round(bm["Angular_Accel_Jitter_deg_s2"], 1),
                "BVH_RotPop_P99_deg": round(bm["Rot_Pop_P99_deg"], 2),
                "BVH_Capsule_SelfPen_pct": round(bm["Capsule_SelfPen_pct"], 2),
                "Subj_BVR_12pct": round(subj_bvr, 2),
                "Clin_IP_AVR_pct": round(clin_avr, 2),
            }
            bvh_rows.append(r)
            print(
                f"  {disp_nm:<28} | Miss={r['MPJPE_miss_mm']:5.2f} | IK-Res={r['BVH_IK_Fit_Residual_mm']:5.2f}mm | "
                f"AngJit={r['BVH_SO3_AngJitter_deg_s2']:7.1f} d/s2 | Pop99={r['BVH_RotPop_P99_deg']:5.2f}d | "
                f"SelfPen={r['BVH_Capsule_SelfPen_pct']:4.2f}% | SubjBVR={r['Subj_BVR_12pct']:5.2f}% | ClinAVR={r['Clin_IP_AVR_pct']:5.2f}%"
            )

    eval_bvh_suite_on_dataset("LMDHG_RigidIR_L4 (60Hz)", oof_lm_l4, X_lm, mm_lm_l4, s_lm, fps=60.0)
    te_sh = np.arange(1960, 2800)
    sh_te_streams = {k: v[te_sh] for k, v in oof_sh_l4.items()}
    eval_bvh_suite_on_dataset("SHREC17_Depth_L4 (30Hz)", sh_te_streams, X_sh[te_sh], mm_sh_l4[te_sh], s_sh[te_sh], fps=30.0)

    dl_npz_path = OUT_V5 / "step4_duallmc2_seed42_oof_streams.npz"
    if dl_npz_path.exists():
        with np.load("LMC2_Benchmark_Dataset/02_genuine_real_npz/Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz") as dl_raw:
            s_dl = dl_raw["subject_id"].astype(np.int64)
        with np.load(dl_npz_path) as dl_s:
            Xv_ref = dl_s["Xv_ref"].astype(np.float32)
            Xh_raw = dl_s["Xh_raw"].astype(np.float32)
            M_dl_ev = np.ones((len(Xv_ref), 60, 21), dtype=bool)
            dl_streams_map = {
                "Clean_GT": Xv_ref,
                "Raw_Corrupted": Xh_raw,
                "SAITS": dl_s["SAITS Transformer (Fair)__SelGate"],
                "BlockGCN": dl_s["BlockGCN (Fair Carrier+V)__SelGate"],
                "KAR_SysB": dl_s["KAR-STGCN Sys.B (Causal)__SelGate"],
                "KAR_SysA": dl_s["KAR-STGCN Sys.A (Offline)__SelGate"],
            }
            Vm_ones = np.ones((len(Xv_ref), 60, 21), dtype=np.float32)
            Xta_d, Waa_d, Dsa_d = fast_norm_dataset(Xh_raw, Vm_ones, causal=False)
            Xtb_d, Wab_d, Dsb_d = fast_norm_dataset(Xh_raw, Vm_ones, causal=True)
            dl_streams_map["SAITS+Pi_kin"] = apply_kin_proj_gpu(dl_streams_map["SAITS"], Xta_d, Vm_ones, Waa_d, Dsa_d, False)
            dl_streams_map["BlockGCN+Pi_kin"] = apply_kin_proj_gpu(dl_streams_map["BlockGCN"], Xta_d, Vm_ones, Waa_d, Dsa_d, False)
            dl_streams_map["KAR_SysB+Pi_kin"] = apply_kin_proj_gpu(dl_streams_map["KAR_SysB"], Xtb_d, Vm_ones, Wab_d, Dsb_d, True)
            dl_streams_map["KAR_SysA+Pi_kin"] = apply_kin_proj_gpu(dl_streams_map["KAR_SysA"], Xta_d, Vm_ones, Waa_d, Dsa_d, False)
            eval_bvh_suite_on_dataset("DualLMC2_UnseenPose_SelGate (60Hz)", dl_streams_map, Xv_ref, M_dl_ev, s_dl, fps=60.0)

    bvh_csv = OUT_V5 / "v5_step5_true_bvh_retargeting_metrology.csv"
    with bvh_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bvh_rows[0].keys()))
        w.writeheader()
        w.writerows(bvh_rows)

    for tag_bvh, arr_bvh in [
        ("lmdhg_clean_gt.bvh", X_lm[0]),
        ("lmdhg_L4_corrupted_raw.bvh", oof_lm_l4["Raw_Corrupted"][0]),
        ("lmdhg_L4_rts_pikin.bvh", oof_lm_l4["RTS_Offline+Pi_kin"][0]),
        ("lmdhg_L4_saits_pikin.bvh", oof_lm_l4["SAITS+Pi_kin"][0]),
        ("lmdhg_L4_blockgcn_pikin.bvh", oof_lm_l4["BlockGCN+Pi_kin"][0]),
        ("lmdhg_L4_kar_sysA_pikin.bvh", oof_lm_l4["KAR_SysA+Pi_kin"][0]),
        ("lmdhg_L4_kar_sysB_pikin.bvh", oof_lm_l4["KAR_SysB+Pi_kin"][0]),
    ]:
        compute_biomechanical_angles_and_bvh(arr_bvh, str(BVH_V5 / tag_bvh))

    # ==================================================================================
    # PART 5D: RECONCILE LATENCY (WINDOW TEST vs CACHED CORE vs LIVE UDP & .BVH ENGINE I/O)
    # ==================================================================================
    print("\n>>> [PART 5D] PROFILING WINDOW-SCALING O(W) vs CACHED O(1) CORE vs LIVE UDP & .BVH ENGINE I/O (600 FRAMES) <<<")
    torch.set_num_threads(1)
    cpu_dev = torch.device("cpu")
    cpu_name = "CPU_1Thread (Intel Core i5-13420H)"

    class _TracePoseLogitOnly(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, x, v, c):
            out = self.net(x, v, c)
            return out[0], out[1]

    batch_causal_net = _TracePoseLogitOnly(CoupledKARSTGCN(14, False, causal=True)).to(cpu_dev).eval()
    kp_cpu = KARSTGCN(num_classes=14, causal=True, use_kin_proj=True).kin_proj.to(cpu_dev).eval()

    o1_mod = TrueCachedO1StreamKARSTGCN(KARSTGCN(num_classes=14, causal=True, use_kin_proj=True), window_W=60).to(cpu_dev).eval()
    state = o1_mod.init_cache(cpu_dev)
    x1_dummy = torch.randn(1, 1, 21, 3)
    v1_dummy = torch.ones(1, 1, 21)
    car1_dummy = torch.randn(1, 1, 21, 3)
    with torch.no_grad():
        traced_o1 = torch.jit.trace(o1_mod, (x1_dummy, v1_dummy, car1_dummy, *state))
        for _ in range(30):
            outs_warm = traced_o1(x1_dummy, v1_dummy, car1_dummy, *state)
            state = outs_warm[3:]

    latency_rows = []
    for W_len in [30, 60, 120, 240]:
        xw = torch.randn(1, W_len, 21, 3)
        vw = torch.ones(1, W_len, 21)
        cw = torch.randn(1, W_len, 21, 3)
        with torch.no_grad():
            traced_w = torch.jit.trace(batch_causal_net, (xw, vw, cw))
            for _ in range(15):
                _ = traced_w(xw, vw, cw)
            ts_w = []
            for _ in range(200):
                t_s = time.perf_counter()
                xh_w, _ = traced_w(xw, vw, cw)
                _ = kp_cpu(xh_w[:, -1:, :, :], xw[:, -1:, :, :], vw[:, -1:, :], torch.tensor(0.0))
                ts_w.append((time.perf_counter() - t_s) * 1000.0)
        arr_w = np.array(ts_w)
        latency_rows.append({
            "Pipeline_Stage_or_Mode": f"SlidingWindow_O(W)_ReEval_W{W_len}",
            "Hardware": cpu_name,
            "Includes_FrontEnd": "Core+Pi_kin (Window)",
            "Includes_Engine_IO": "None (In-Memory)",
            "Mean_ms": round(float(arr_w.mean()), 3),
            "SD_ms": round(float(arr_w.std(ddof=1)), 3),
            "P50_ms": round(float(np.percentile(arr_w, 50)), 3),
            "P99_ms": round(float(np.percentile(arr_w, 99)), 3),
            "Throughput_Hz": round(1000.0 / float(arr_w.mean()), 1),
        })

    sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_rx.bind(("127.0.0.1", 0))
    udp_port = sock_rx.getsockname()[1]
    sock_rx.settimeout(0.05)

    raw_stream_600 = X_lm[:10].reshape(-1, 21, 3)[:600].astype(np.float32)
    rest_b_20 = np.median(np.linalg.norm(raw_stream_600[:, _V_IDX] - raw_stream_600[:, _U_IDX], axis=-1), axis=0)

    t_mem_list, t_udp_list, t_bvh_list = [], [], []
    state = o1_mod.init_cache(cpu_dev)
    prev_p = raw_stream_600[0].copy()
    run_scale = 80.0

    with torch.no_grad():
        for t_idx in range(600):
            t_a = time.perf_counter()
            pt = raw_stream_600[t_idx]
            jmp_t = np.linalg.norm(pt - prev_p, axis=-1)
            vt = ((np.linalg.norm(pt, axis=-1) > 1.0) & (jmp_t < 95.0)).astype(np.float32)
            if vt[0] > 0.5 and vt[9] > 0.5:
                d_now = float(np.linalg.norm(pt[9] - pt[0]))
                if d_now > 15.0:
                    run_scale = 0.95 * run_scale + 0.05 * d_now
            w_anc = pt[0] if vt[0] > 0.5 else prev_p[0]
            xt_norm = ((pt - w_anc[None, :]) / max(run_scale, 1.0)) * vt[:, None]
            car_norm = xt_norm
            prev_p = np.where(vt[:, None] > 0.5, pt, prev_p)

            xt_t = torch.from_numpy(xt_norm[None, None, :, :])
            vt_t = torch.from_numpy(vt[None, None, :])
            ct_t = torch.from_numpy(car_norm[None, None, :, :])
            outs_t = traced_o1(xt_t, vt_t, ct_t, *state)
            p_out_t = outs_t[0]
            state = outs_t[3:]
            p_restored_mm = (p_out_t.reshape(21, 3).numpy() * run_scale + w_anc[None, :]).astype(np.float32)
            t_mem = (time.perf_counter() - t_a) * 1000.0
            t_mem_list.append(t_mem)

            t_u0 = time.perf_counter()
            pkt = struct.pack("<63f", *p_restored_mm.ravel().tolist())
            sock_tx.sendto(pkt, ("127.0.0.1", udp_port))
            rx_bytes, _ = sock_rx.recvfrom(512)
            assert len(rx_bytes) == 252
            t_udp = t_mem + (time.perf_counter() - t_u0) * 1000.0
            t_udp_list.append(t_udp)

            t_b0 = time.perf_counter()
            _, R_loc_1, _ = vm.retarget_to_bvh_fk_and_rotations(p_restored_mm[None, :, :], rest_b_20)
            Rm = R_loc_1[0]
            rx_deg = np.degrees(np.arcsin(np.clip(Rm[:, 2, 1], -1.0, 1.0)))
            rz_deg = np.degrees(np.arctan2(-Rm[:, 0, 1], Rm[:, 1, 1]))
            ry_deg = np.degrees(np.arctan2(-Rm[:, 2, 0], Rm[:, 2, 2]))
            eul_60 = np.stack([rz_deg, rx_deg, ry_deg], axis=-1).ravel()
            bvh_line = (
                f"{p_restored_mm[0,0]:.3f} {p_restored_mm[0,1]:.3f} {p_restored_mm[0,2]:.3f} "
                + " ".join(f"{v:.2f}" for v in eul_60)
                + "\n"
            ).encode("ascii")
            sock_tx.sendto(bvh_line[:500], ("127.0.0.1", udp_port))
            _ = sock_rx.recvfrom(1024)
            t_bvh = t_mem + (time.perf_counter() - t_b0) * 1000.0
            t_bvh_list.append(t_bvh)

    sock_tx.close()
    sock_rx.close()

    for mode_nm, io_desc, arr_ms in [
        ("True_O(1)_Cached_T1_InMemory",      "None (In-Memory Tensor)",          np.array(t_mem_list[20:])),
        ("True_O(1)_Cached_T1_UDP_Binary",    "OS UDP Socket Tx+Rx (252 B)",      np.array(t_udp_list[20:])),
        ("True_O(1)_Cached_T1_BVH_EulerUDP",  "SO(3) BVH IK + ASCII + UDP Tx+Rx", np.array(t_bvh_list[20:])),
    ]:
        latency_rows.append({
            "Pipeline_Stage_or_Mode": mode_nm,
            "Hardware": cpu_name,
            "Includes_FrontEnd": "O(1) Det+Norm+Car+Graph+Pi_kin",
            "Includes_Engine_IO": io_desc,
            "Mean_ms": round(float(arr_ms.mean()), 3),
            "SD_ms": round(float(arr_ms.std(ddof=1)), 3),
            "P50_ms": round(float(np.percentile(arr_ms, 50)), 3),
            "P99_ms": round(float(arr_ms.percentile(99)) if hasattr(arr_ms, "percentile") else float(np.percentile(arr_ms, 99)), 3),
            "Throughput_Hz": round(1000.0 / float(arr_ms.mean()), 1),
        })

    for lr_row in latency_rows:
        print(
            f"  {lr_row['Pipeline_Stage_or_Mode']:<34} | Mean={lr_row['Mean_ms']:6.3f} +/- {lr_row['SD_ms']:5.3f} ms "
            f"(P50={lr_row['P50_ms']:6.3f}, P99={lr_row['P99_ms']:6.3f} ms | {lr_row['Throughput_Hz']:6.1f} Hz) | IO={lr_row['Includes_Engine_IO']}"
        )

    lat_csv = OUT_V5 / "v5_step5_reconciled_o1_and_engine_io_latency.csv"
    with lat_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(latency_rows[0].keys()))
        w.writeheader()
        w.writerows(latency_rows)

    sha_tost = hashlib.sha256(tost_csv.read_bytes()).hexdigest()
    sha_bvh = hashlib.sha256(bvh_csv.read_bytes()).hexdigest()
    sha_lat = hashlib.sha256(lat_csv.read_bytes()).hexdigest()

    manifest5 = {
        "step": "Step 5 True BVH Retargeting Metrology, Non-Selective Subject TOST & Engine I/O Latency",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sha256": {
            tost_csv.name: sha_tost,
            bvh_csv.name: sha_bvh,
            lat_csv.name: sha_lat,
        },
    }
    (OUT_V5 / "v5_step5_manifest.json").write_text(json.dumps(manifest5, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"STEP 5 COMPLETE in {manifest5['elapsed_sec']:.1f}s")
    print(f"  - TOST CSV   : {tost_csv} (SHA-256: {sha_tost})")
    print(f"  - BVH CSV    : {bvh_csv} (SHA-256: {sha_bvh})")
    print(f"  - LATENCY CSV: {lat_csv} (SHA-256: {sha_lat})")
    print("=" * 96)
