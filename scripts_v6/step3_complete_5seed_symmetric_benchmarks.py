#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 3: COMPLETE 5-SEED SYMMETRIC BENCHMARK EXECUTION (CAUSAL & OFFLINE ACROSS L1-L4 & ALL DATASETS)
Principle: Zero Estimation / 100% Real Execution with Incremental JSONL Checkpointing & SHA-256 Audit.
Addresses Reviewer Critiques #2 & #3:
  - Evaluates ALL 6 Causal Neural architectures (Causal Kaufmann, Causal Hernandez, Causal CTR-GCN,
    Causal BlockGCN, Causal SAITS, KAR-STGCN Sys.B) and ALL 6 Offline Neural architectures
    across L1_Clean, L2_PartOcc, L3_WholeBurst, and L4_Compound on SHREC'17 & DHG-14/28,
    plus 5-Fold Nested Subject-Disjoint LMDHG (N=21, 5 seeds!).
  - Reports 5-Seed Mean +/- SD for MPJPE_miss, MPJPE_all, BLCE, Macro-F1, and Acc28 across ALL regimes
    (eliminating 1-seed vs 5-seed asymmetry and single-seed F1 noise!).
"""
import csv
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from kar_stgcn_v4_refactored import (
    CoupledKARSTGCN,
    DebuggedFairGCN,
    DebuggedFairSAITS,
    DebuggedHernandezSTInpaint,
    DebuggedKaufmannConvAE,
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
    eval_v4_metrics,
    train_v4_model,
)

OUT_V5 = Path("results_reviewer_revision_v5")
OUT_V5.mkdir(exist_ok=True)
CKPT_JSONL = OUT_V5 / "step3_5seed_per_run_ckpt.jsonl"

SEEDS_5 = [42, 1024, 2025, 3407, 7777]


def build_symmetric_12_models(n_cls: int, has_28: bool):
    """Exact 6 Causal + 6 Offline neural architectures under identical Fair Carrier+V protocol."""
    return [
        ("Causal Kaufmann ConvAE",    True,  lambda: DebuggedKaufmannConvAE(n_cls, has_28, causal=True)),
        ("Causal Hernandez ST-TCN",   True,  lambda: DebuggedHernandezSTInpaint(n_cls, has_28, causal=True)),
        ("Causal CTR-GCN (LeftPad)",  True,  lambda: DebuggedFairGCN("CTR-GCN", n_cls, has_28, causal=True)),
        ("Causal BlockGCN (LeftPad)", True,  lambda: DebuggedFairGCN("BlockGCN", n_cls, has_28, causal=True)),
        ("Causal SAITS (TriMask)",    True,  lambda: DebuggedFairSAITS(n_cls, has_28, causal=True)),
        ("KAR-STGCN Sys.B (Causal)",  True,  lambda: CoupledKARSTGCN(n_cls, has_28, causal=True)),
        ("Kaufmann ConvAE (3DV'20)",  False, lambda: DebuggedKaufmannConvAE(n_cls, has_28, causal=False)),
        ("Hernandez ST-Inp (ICCV'19)",False, lambda: DebuggedHernandezSTInpaint(n_cls, has_28, causal=False)),
        ("SAITS Transformer (Fair)",  False, lambda: DebuggedFairSAITS(n_cls, has_28, causal=False)),
        ("CTR-GCN (Fair Carrier+V)",  False, lambda: DebuggedFairGCN("CTR-GCN", n_cls, has_28, causal=False)),
        ("BlockGCN (Fair Carrier+V)", False, lambda: DebuggedFairGCN("BlockGCN", n_cls, has_28, causal=False)),
        ("KAR-STGCN Sys.A (Offline)", False, lambda: CoupledKARSTGCN(n_cls, has_28, causal=False)),
    ]


def load_ckpt_cache() -> dict:
    cache = {}
    if CKPT_JSONL.exists():
        for line in CKPT_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["Dataset"], rec["Level"], rec["Method"], int(rec["Seed"]))
            cache[key] = rec
    return cache


def append_ckpt(rec: dict, cache: dict):
    key = (rec["Dataset"], rec["Level"], rec["Method"], int(rec["Seed"]))
    cache[key] = rec
    with CKPT_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize_group(records: list, dataset: str, level: str, regime: str, method: str) -> dict:
    def ms(field):
        vals = [float(r[field]) for r in records if r.get(field) is not None]
        if not vals:
            return None, None
        m = round(float(np.mean(vals)), 2)
        s = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0
        return m, s

    miss_m, miss_s = ms("MPJPE_miss")
    all_m, all_s = ms("MPJPE_all")
    blce_m, blce_s = ms("BLCE")
    jae_m, jae_s = ms("JAE_deg")
    crom_m, crom_s = ms("cROM_VR_pct")
    f1_m, f1_s = ms("Macro_F1_14")
    a14_m, a14_s = ms("Top1_Acc_14")
    a28_m, a28_s = ms("Top1_Acc_28")

    return {
        "Dataset": dataset,
        "Level": level,
        "Regime": regime,
        "Method": method,
        "N_Seeds": len(records),
        "MPJPE_miss_Mean": miss_m,
        "MPJPE_miss_SD": miss_s,
        "MPJPE_all_Mean": all_m,
        "MPJPE_all_SD": all_s,
        "BLCE_Mean": blce_m,
        "BLCE_SD": blce_s,
        "JAE_deg_Mean": jae_m,
        "cROM_VR_Mean": crom_m,
        "MacroF1_Mean": f1_m,
        "MacroF1_SD": f1_s,
        "Acc14_Mean": a14_m,
        "Acc28_Mean": a28_m,
        "Acc28_SD": a28_s,
    }


if __name__ == "__main__":
    t_start = time.perf_counter()
    print("=" * 96)
    print(f"STEP 3: RUNNING COMPLETE 5-SEED SYMMETRIC MATRIX ON {DEVICE}")
    print("=" * 96)

    cache = load_ckpt_cache()
    print(f"[CACHE] Loaded {len(cache)} previously completed per-seed runs from {CKPT_JSONL.name}")

    # Load genuine datasets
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

    summary_rows = []

    # ----------------------------------------------------------------------------------
    # HELPER FOR FIXED SUBJECT-DISJOINT SPLIT DATASETS (SHREC'17 Official & DHG-14/28)
    # ----------------------------------------------------------------------------------
    def run_split_dataset_5seed(ds_name: str, X_all, y14_all, y28_all, s_all, tr_i, val_i, te_i):
        M_gt = np.ones((len(X_all), 60, 21), dtype=bool)
        for lvl, l_code in [(1, "L1_Clean"), (2, "L2_PartOcc"), (3, "L3_WholeBurst"), (4, "L4_Compound")]:
            t_lvl = time.perf_counter()
            print(f"\n>>> [{ds_name}] {l_code} (5 Seeds x All Causal & Offline Models) <<<")
            if lvl == 1:
                Xo = X_all.copy()
                Vm = np.ones((len(X_all), 60, 21), dtype=np.float32)
            else:
                Xo, Vm = corrupt_dataset_deterministic(X_all, level=lvl, seed=42)
            Mm = Vm < 0.5

            Xta, Waa, Dsa = fast_norm_dataset(Xo, Vm, causal=False)
            Xtb, Wab, Dsb = fast_norm_dataset(Xo, Vm, causal=True)
            Cara = precompute_carrier_gpu(Xta, Vm, causal=False)
            Carb = precompute_carrier_gpu(Xtb, Vm, causal=True)
            Yga = (X_all - Waa[:, :, None, :]) / Dsa[:, :, None, None]
            Ygb = (X_all - Wab[:, :, None, :]) / Dsb[:, :, None, None]

            # Deterministic non-learning baselines (1 deterministic run, SD = 0.00)
            if lvl == 1:
                rm_gt = eval_v4_metrics(X_all[te_i], X_all[te_i], Mm[te_i], M_gt[te_i], s_all[te_i], y14_all[te_i], y14_all[te_i], y28_all[te_i], y28_all[te_i])
                summary_rows.append(summarize_group([rm_gt], ds_name, l_code, "Oracle", "Clean Ground Truth (Reference)"))
            else:
                P_1e = run_one_euro_filter_batch(Xo[te_i], Vm[te_i], 30.0)
                P_fk = Carb[te_i] * Dsb[te_i, :, None, None] + Wab[te_i, :, None, :]
                P_li = run_interp_batch(Xo[te_i], Vm[te_i], "linear")
                P_pc = run_interp_batch(Xo[te_i], Vm[te_i], "pchip")
                P_rt = run_rts_kalman_batch(Xo[te_i], Vm[te_i])
                P_rt_kp = apply_kin_proj_gpu(P_rt, Xta[te_i], Vm[te_i], Waa[te_i], Dsa[te_i], False)
                for nm_nl, reg_nl, P_nl in [
                    ("1-Euro Causal Filter", "Causal", P_1e),
                    ("Forward-Only 2x2 Kalman (Causal)", "Causal", P_fk),
                    ("Linear Interpolation (Offline)", "Offline", P_li),
                    ("PCHIP Cubic Spline (Offline)", "Offline", P_pc),
                    ("RTS Kalman Smoother (Offline)", "Offline", P_rt),
                    ("RTS Kalman + Pi_kin (Offline)", "Offline", P_rt_kp),
                ]:
                    rm_nl = eval_v4_metrics(P_nl, X_all[te_i], Mm[te_i], M_gt[te_i], s_all[te_i])
                    summary_rows.append(summarize_group([rm_nl], ds_name, l_code, reg_nl, nm_nl))

            # All 12 Neural Models x 5 Seeds (+ Pi_kin variants on L2/L3/L4)
            suite = build_symmetric_12_models(14, True)
            for m_nm, is_caus, fn_m in suite:
                reg_s = "Causal" if is_caus else "Offline"
                xt_u, cr_u, yg_u, wa_u, ds_u = (Xtb, Carb, Ygb, Wab, Dsb) if is_caus else (Xta, Cara, Yga, Waa, Dsa)

                recs_base = []
                recs_kp = []
                do_kp = (lvl > 1) and (m_nm in {
                    "Causal CTR-GCN (LeftPad)", "Causal BlockGCN (LeftPad)", "Causal SAITS (TriMask)", "KAR-STGCN Sys.B (Causal)",
                    "SAITS Transformer (Fair)", "CTR-GCN (Fair Carrier+V)", "BlockGCN (Fair Carrier+V)", "KAR-STGCN Sys.A (Offline)"
                })
                kp_name = m_nm + " + Pi_kin"

                for sd in SEEDS_5:
                    k_base = (ds_name, l_code, m_nm, sd)
                    k_kp = (ds_name, l_code, kp_name, sd)
                    if k_base in cache and ((not do_kp) or (k_kp in cache)):
                        recs_base.append(cache[k_base])
                        if do_kp:
                            recs_kp.append(cache[k_kp])
                        continue

                    P_te, c14, c28, tr_mod = train_v4_model(
                        fn_m(), xt_u, Vm, cr_u, yg_u, M_gt, Mm, y14_all, y28_all,
                        tr_i, val_i, te_i, wa_u, ds_u, epochs=28, seed=sd
                    )
                    rm_b = eval_v4_metrics(P_te, X_all[te_i], Mm[te_i], M_gt[te_i], s_all[te_i], y14_all[te_i], c14, y28_all[te_i], c28)
                    rec_b = {"Dataset": ds_name, "Level": l_code, "Regime": reg_s, "Method": m_nm, "Seed": sd, **rm_b}
                    append_ckpt(rec_b, cache)
                    recs_base.append(rec_b)

                    if do_kp:
                        P_kp = apply_kin_proj_gpu(P_te, xt_u[te_i], Vm[te_i], wa_u[te_i], ds_u[te_i], is_caus)
                        rm_k = eval_v4_metrics(P_kp, X_all[te_i], Mm[te_i], M_gt[te_i], s_all[te_i], y14_all[te_i], c14, y28_all[te_i], c28)
                        rec_k = {"Dataset": ds_name, "Level": l_code, "Regime": reg_s, "Method": kp_name, "Seed": sd, **rm_k}
                        append_ckpt(rec_k, cache)
                        recs_kp.append(rec_k)

                    del tr_mod
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                sr_b = summarize_group(recs_base, ds_name, l_code, reg_s, m_nm)
                summary_rows.append(sr_b)
                print(f"  [{reg_s:<7}] {m_nm:<28} | Miss={sr_b['MPJPE_miss_Mean']:5.2f}+/-{sr_b['MPJPE_miss_SD']:4.2f} | All={sr_b['MPJPE_all_Mean']:5.2f}+/-{sr_b['MPJPE_all_SD']:4.2f} | F1={sr_b['MacroF1_Mean']:5.2f}+/-{sr_b['MacroF1_SD']:4.2f}%")

                if do_kp:
                    sr_k = summarize_group(recs_kp, ds_name, l_code, reg_s, kp_name)
                    summary_rows.append(sr_k)
                    print(f"  [{reg_s:<7}] {kp_name:<28} | Miss={sr_k['MPJPE_miss_Mean']:5.2f}+/-{sr_k['MPJPE_miss_SD']:4.2f} | All={sr_k['MPJPE_all_Mean']:5.2f}+/-{sr_k['MPJPE_all_SD']:4.2f} | cROM={sr_k['cROM_VR_Mean']:5.2f}%")

            gc.collect()
            print(f"  --> [{ds_name} {l_code}] Completed in {time.perf_counter() - t_lvl:.1f}s")

    # 1. SHREC'17 Official Split (1,960 train pool -> subject-disjoint train/val; 840 official test)
    sh_tr_pool = np.arange(1960)
    sh_u_tr = np.unique(s_sh[sh_tr_pool])
    sh_val_i = sh_tr_pool[np.isin(s_sh[sh_tr_pool], sh_u_tr[::5])]
    sh_tr_i = np.setdiff1d(sh_tr_pool, sh_val_i)
    sh_te_i = np.arange(1960, 2800)
    run_split_dataset_5seed("SHREC17_Official", X_sh, y14_sh, y28_sh, s_sh, sh_tr_i, sh_val_i, sh_te_i)

    # 2. DHG-14/28 Subject-Disjoint Split (14 train subjects / 6 test subjects = 1,960 / 840)
    dh_u = np.unique(s_dh)
    dh_te_i = np.where(np.isin(s_dh, dh_u[14:]))[0]
    dh_val_i = np.where(np.isin(s_dh, dh_u[:14][::5]))[0]
    dh_tr_i = np.where(np.isin(s_dh, np.setdiff1d(dh_u[:14], dh_u[:14][::5])))[0]
    run_split_dataset_5seed("DHG1428_Disjoint", X_dh, y14_dh, y28_dh, s_dh, dh_tr_i, dh_val_i, dh_te_i)

    # 3. LMDHG Nested Subject-Independent 5-Fold CV (N=21 subjects, 653 windows) across 5 Seeds!
    print("\n>>> [LMDHG_5Fold] L4_Compound_CleanGT (Nested 5-Fold CV x 5 Seeds!) <<<")
    M_lm_gt = np.linalg.norm(X_lm, axis=-1) > 1e-2
    Xo_lm, Vs_lm = corrupt_dataset_deterministic(X_lm, level=4, seed=42)
    Vin_lm = Vs_lm * M_lm_gt.astype(np.float32)
    Xo_lm = Xo_lm * Vin_lm[..., None]
    Mm_lm = M_lm_gt & (Vin_lm < 0.5)

    Xta_lm, Waa_lm, Dsa_lm = fast_norm_dataset(Xo_lm, Vin_lm, causal=False)
    Xtb_lm, Wab_lm, Dsb_lm = fast_norm_dataset(Xo_lm, Vin_lm, causal=True)
    Cara_lm = precompute_carrier_gpu(Xta_lm, Vin_lm, causal=False)
    Carb_lm = precompute_carrier_gpu(Xtb_lm, Vin_lm, causal=True)
    Yga_lm = (X_lm - Waa_lm[:, :, None, :]) / Dsa_lm[:, :, None, None]
    Ygb_lm = (X_lm - Wab_lm[:, :, None, :]) / Dsb_lm[:, :, None, None]

    # Classical baselines on LMDHG
    P_lm_rts = run_rts_kalman_batch(Xo_lm, Vin_lm)
    for nm_nl, reg_nl, P_nl in [
        ("1-Euro Causal Filter", "Causal", run_one_euro_filter_batch(Xo_lm, Vin_lm, 60.0)),
        ("Forward-Only 2x2 Kalman (Causal)", "Causal", Carb_lm * Dsb_lm[:, :, None, None] + Wab_lm[:, :, None, :]),
        ("Linear Interpolation (Offline)", "Offline", run_interp_batch(Xo_lm, Vin_lm, "linear")),
        ("PCHIP Cubic Spline (Offline)", "Offline", run_interp_batch(Xo_lm, Vin_lm, "pchip")),
        ("RTS Kalman Smoother (Offline)", "Offline", P_lm_rts),
        ("RTS Kalman + Pi_kin (Offline)", "Offline", apply_kin_proj_gpu(P_lm_rts, Xta_lm, Vin_lm, Waa_lm, Dsa_lm, False)),
    ]:
        rm_nl = eval_v4_metrics(P_nl, X_lm, Mm_lm, M_lm_gt, s_lm)
        summary_rows.append(summarize_group([rm_nl], "LMDHG_5Fold", "L4_Compound_CleanGT", reg_nl, nm_nl))

    n_cls_lm = int(y_lm.max()) + 1
    u_sub_lm = np.unique(s_lm)
    for m_nm, is_caus, fn_m in build_symmetric_12_models(n_cls_lm, False):
        reg_s = "Causal" if is_caus else "Offline"
        xt_u, cr_u, yg_u, wa_u, ds_u = (Xtb_lm, Carb_lm, Ygb_lm, Wab_lm, Dsb_lm) if is_caus else (Xta_lm, Cara_lm, Yga_lm, Waa_lm, Dsa_lm)
        do_kp = m_nm in {
            "Causal CTR-GCN (LeftPad)", "Causal BlockGCN (LeftPad)", "Causal SAITS (TriMask)", "KAR-STGCN Sys.B (Causal)",
            "SAITS Transformer (Fair)", "CTR-GCN (Fair Carrier+V)", "BlockGCN (Fair Carrier+V)", "KAR-STGCN Sys.A (Offline)"
        }
        kp_name = m_nm + " + Pi_kin"
        recs_base, recs_kp = [], []

        for sd in SEEDS_5:
            k_base = ("LMDHG_5Fold", "L4_Compound_CleanGT", m_nm, sd)
            k_kp = ("LMDHG_5Fold", "L4_Compound_CleanGT", kp_name, sd)
            if k_base in cache and ((not do_kp) or (k_kp in cache)):
                recs_base.append(cache[k_base])
                if do_kp:
                    recs_kp.append(cache[k_kp])
                continue

            P_oof = np.zeros_like(X_lm)
            c_oof = np.zeros(len(X_lm), dtype=np.int64)
            for fk in range(5):
                ts = u_sub_lm[fk::5]
                rem = np.setdiff1d(u_sub_lm, ts)
                vs = rem[fk::4]
                trs = np.setdiff1d(rem, vs)
                tri = np.where(np.isin(s_lm, trs))[0]
                vali = np.where(np.isin(s_lm, vs))[0]
                tei = np.where(np.isin(s_lm, ts))[0]
                Pf, cf, _, tr_m = train_v4_model(
                    fn_m(), xt_u, Vin_lm, cr_u, yg_u, M_lm_gt, Mm_lm, y_lm, None,
                    tri, vali, tei, wa_u, ds_u, epochs=30, seed=sd
                )
                P_oof[tei] = Pf
                c_oof[tei] = cf
                del tr_m

            rm_b = eval_v4_metrics(P_oof, X_lm, Mm_lm, M_lm_gt, s_lm, y_lm, c_oof)
            rec_b = {"Dataset": "LMDHG_5Fold", "Level": "L4_Compound_CleanGT", "Regime": reg_s, "Method": m_nm, "Seed": sd, **rm_b}
            append_ckpt(rec_b, cache)
            recs_base.append(rec_b)

            if do_kp:
                P_kp = apply_kin_proj_gpu(P_oof, xt_u, Vin_lm, wa_u, ds_u, is_caus)
                rm_k = eval_v4_metrics(P_kp, X_lm, Mm_lm, M_lm_gt, s_lm, y_lm, c_oof)
                rec_k = {"Dataset": "LMDHG_5Fold", "Level": "L4_Compound_CleanGT", "Regime": reg_s, "Method": kp_name, "Seed": sd, **rm_k}
                append_ckpt(rec_k, cache)
                recs_kp.append(rec_k)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        sr_b = summarize_group(recs_base, "LMDHG_5Fold", "L4_Compound_CleanGT", reg_s, m_nm)
        summary_rows.append(sr_b)
        print(f"  [{reg_s:<7}] {m_nm:<28} | Miss={sr_b['MPJPE_miss_Mean']:5.2f}+/-{sr_b['MPJPE_miss_SD']:4.2f} | All={sr_b['MPJPE_all_Mean']:5.2f}+/-{sr_b['MPJPE_all_SD']:4.2f} | F1={sr_b['MacroF1_Mean']:5.2f}+/-{sr_b['MacroF1_SD']:4.2f}%")
        if do_kp:
            sr_k = summarize_group(recs_kp, "LMDHG_5Fold", "L4_Compound_CleanGT", reg_s, kp_name)
            summary_rows.append(sr_k)
            print(f"  [{reg_s:<7}] {kp_name:<28} | Miss={sr_k['MPJPE_miss_Mean']:5.2f}+/-{sr_k['MPJPE_miss_SD']:4.2f} | All={sr_k['MPJPE_all_Mean']:5.2f}+/-{sr_k['MPJPE_all_SD']:4.2f} | cROM={sr_k['cROM_VR_Mean']:5.2f}%")

    # Save master 5-seed summary CSV + SHA-256 manifest
    out_csv = OUT_V5 / "v5_step3_complete_5seed_symmetric_benchmarks.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    sha_csv = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    sha_ckpt = hashlib.sha256(CKPT_JSONL.read_bytes()).hexdigest()
    manifest = {
        "step": "Step 3 Complete 5-Seed Symmetric Benchmarks",
        "seeds": SEEDS_5,
        "total_summary_rows": len(summary_rows),
        "total_individual_seed_runs_logged": len(cache),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "sha256": {
            out_csv.name: sha_csv,
            CKPT_JSONL.name: sha_ckpt,
        },
    }
    (OUT_V5 / "v5_step3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"STEP 3 COMPLETE in {manifest['elapsed_sec']:.1f}s | Summary Rows = {len(summary_rows)} | Per-Seed Runs = {len(cache)}")
    print(f"  - CSV : {out_csv} (SHA-256: {sha_csv})")
    print(f"  - CKPT: {CKPT_JSONL} (SHA-256: {sha_ckpt})")
    print("=" * 96)
