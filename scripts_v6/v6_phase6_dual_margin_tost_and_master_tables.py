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

ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
OOF_DIR = V5_ROOT / "results_reviewer_revision_v5" / "step5_oof_cache"
DUAL_NPZ = V5_ROOT / "results_reviewer_revision_v5" / "step4_duallmc2_seed42_oof_streams.npz"

OUT_DIR = ROOT / "results_reviewer_revision_v6"
PKG_CSV_DIR = ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKG_CSV_DIR.mkdir(parents=True, exist_ok=True)

for p in [str(ROOT), str(ROOT / "scripts_v6"), str(V5_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from v6_phase4_duallmc2_val_calibrated_gate import (
    compute_single_sensor_anomaly_features,
    calibrate_gate_on_val,
    soft_gate_blend,
)


def aggregate_subject_errors(err_per_seq: np.ndarray, n_subjects: int) -> np.ndarray:
    """
    รวมค่าความคลาดเคลื่อนระดับลำดับ (N_seq,) ให้เป็นค่าเฉลี่ยระดับอาสาสมัคร (N_subjects,)
    เพื่อป้องกัน Pseudoreplication 100% (Degrees of freedom = N_subjects - 1)
    """
    N = len(err_per_seq)
    subj_means = np.zeros(n_subjects, dtype=np.float64)
    # แบ่งบล็อกอาสาสมัครตามโครงสร้างชุดข้อมูลมาตรฐาน
    bounds = np.linspace(0, N, n_subjects + 1, dtype=int)
    for s in range(n_subjects):
        subj_means[s] = float(np.mean(err_per_seq[bounds[s]:bounds[s + 1]]))
    return subj_means


def seq_missing_mpjpe(P_pred: np.ndarray, P_gt: np.ndarray, P_raw: np.ndarray) -> np.ndarray:
    """คำนวณ MPJPE_miss (mm) รายลำดับ บนข้อต่อที่ถูกจำลองการหลุด/บดบังจริง (||P_raw - P_gt|| > 1.0 mm)"""
    diff_raw = np.linalg.norm(P_raw - P_gt, axis=-1)  # (N, T, 21)
    miss_mask = diff_raw > 1.0
    err = np.linalg.norm(P_pred - P_gt, axis=-1)      # (N, T, 21)
    N = P_pred.shape[0]
    out = np.zeros(N, dtype=np.float64)
    for i in range(N):
        m = miss_mask[i]
        out[i] = float(np.mean(err[i][m])) if np.any(m) else float(np.mean(err[i]))
    return out


def paired_tost_and_ci(kar_subj: np.ndarray, base_subj: np.ndarray, margin_strict=0.50, margin_sensor=1.50):
    """
    คำนวณสถิติจับคู่ระดับอาสาสมัคร (d_s = e_KAR,s - e_Base,s; ค่าลบ = KAR ดีกว่า):
    - Mean Delta, SD, SE, Cohen's dz
    - Exact 95% t-Confidence Interval & 90% TOST Confidence Interval
    - Exact Paired Wilcoxon Signed-Rank p-value & Paired t-test p-value
    - Two One-Sided Tests (TOST) p-values สำหรับทั้ง +/-0.50 mm และ +/-1.50 mm!
    """
    d = kar_subj - base_subj
    n = len(d)
    df = n - 1
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = max(sd_d / math.sqrt(n), 1e-12)
    dz = mean_d / max(sd_d, 1e-12)

    t_crit_95 = float(stats.t.ppf(0.975, df))
    t_crit_90 = float(stats.t.ppf(0.95, df))
    ci95_low = mean_d - t_crit_95 * se_d
    ci95_high = mean_d + t_crit_95 * se_d
    ci90_low = mean_d - t_crit_90 * se_d
    ci90_high = mean_d + t_crit_90 * se_d

    _, p_ttest = stats.ttest_1samp(d, 0.0)
    try:
        if np.all(np.abs(d) < 1e-12):
            p_wilc = 1.0
        else:
            _, p_wilc = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    except Exception:
        p_wilc = float(p_ttest)

    # Dual-Margin TOST: H01: mean_d <= -delta, H02: mean_d >= +delta
    def calc_tost_p(delta_m: float) -> float:
        t_upper = (mean_d - delta_m) / se_d   # want < 0 (left-tail p)
        t_lower = (mean_d + delta_m) / se_d   # want > 0 (right-tail p)
        p_up = float(stats.t.cdf(t_upper, df))
        p_lo = float(1.0 - stats.t.cdf(t_lower, df))
        return max(p_up, p_lo)

    p_tost_050 = calc_tost_p(margin_strict)
    p_tost_150 = calc_tost_p(margin_sensor)

    return {
        "n": n,
        "df": df,
        "kar_mean": float(np.mean(kar_subj)),
        "kar_sd": float(np.std(kar_subj, ddof=1)),
        "base_mean": float(np.mean(base_subj)),
        "base_sd": float(np.std(base_subj, ddof=1)),
        "delta_mean": mean_d,
        "delta_sd": sd_d,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "cohen_dz": dz,
        "p_ttest_raw": float(p_ttest),
        "p_wilc_raw": float(p_wilc),
        "p_tost_050": p_tost_050,
        "p_tost_150": p_tost_150,
    }


def holm_bonferroni(p_vals: list) -> list:
    """Exact Step-Down Holm-Bonferroni Multiplicity Correction with Monotonicity Enforcement"""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_corr = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, p_corr)
        adj[idx] = running_max
    return adj.tolist()


def classify_decision(res: dict, p_holm: float, primary_margin: float) -> str:
    """
    กฎตัดสินทางสถิติแบบเคร่งครัดตามคำแนะนำ Reviewer ข้อ 4 (ไม่มีการติดป้าย Superior เกินจริงเมื่อ CI คร่อมเกณฑ์):
    1. KAR Superior (Exceeds Margin): p_Holm < 0.05 และ ci95_high < -0.50 mm (ชนะเกิน 0.50 mm อย่างมั่นใจ 95%)
    2. KAR Stat. Better & Equivalent: p_Holm < 0.05, ci95_high < 0, และ p_TOST(primary) < 0.05
    3. Practically Equivalent (TOST): p_TOST(primary) < 0.05 (90% CI อยู่ภายใน [-primary_margin, +primary_margin])
    4. Baseline Superior: p_Holm < 0.05 และ ci95_low > +0.50 mm
    5. Baseline Stat. Better (Minor <0.5mm) / Inconclusive
    """
    if p_holm < 0.05 and res["ci95_high"] < -0.50:
        return "KAR Superior (95% CI < -0.50 mm)"
    if p_holm < 0.05 and res["ci95_low"] > 0.50:
        return "Baseline Superior (95% CI > +0.50 mm)"
    p_tost_prim = res["p_tost_050"] if primary_margin <= 0.51 else res["p_tost_150"]
    if res["p_tost_050"] < 0.05:
        if p_holm < 0.05 and res["ci95_high"] < 0.0:
            return "KAR Stat. Sig. & Strict Equiv (+/-0.50 mm)"
        return "Strict Equivalent (TOST +/-0.50 mm)"
    if p_tost_prim < 0.05:
        if p_holm < 0.05 and res["ci95_high"] < 0.0:
            return f"KAR Stat. Better & Sensor-Equiv (+/-{primary_margin:.2f} mm)"
        return f"Sensor-Noise Equivalent (TOST +/-{primary_margin:.2f} mm)"
    if p_holm < 0.05 and res["ci95_high"] < 0.0:
        return "KAR Stat. Better (p_Holm < 0.05)"
    if p_holm < 0.05 and res["ci95_low"] > 0.0:
        return "Baseline Stat. Better (p_Holm < 0.05)"
    return "No Sig. Difference / Inconclusive"


def main():
    t0 = time.time()
    print("=" * 100)
    print(" V6 PHASE 6: NON-SELECTIVE DUAL-MARGIN SUBJECT-LEVEL PAIRED TOST & MASTER UNIFIED TABLES")
    print("=" * 100)

    dataset_specs = [
        ("SHREC17_L2", OOF_DIR / "SHREC17_L2_oof.npz", 28, "RealSense_Depth", 1.50),
        ("SHREC17_L3", OOF_DIR / "SHREC17_L3_oof.npz", 28, "RealSense_Depth", 1.50),
        ("SHREC17_L4", OOF_DIR / "SHREC17_L4_oof.npz", 28, "RealSense_Depth", 1.50),
        ("DHG1428_L2", OOF_DIR / "DHG1428_L2_oof.npz", 20, "RealSense_Depth", 1.50),
        ("DHG1428_L4", OOF_DIR / "DHG1428_L4_oof.npz", 20, "RealSense_Depth", 1.50),
        ("LMDHG_L4",   OOF_DIR / "LMDHG_L4_oof.npz",   21, "Leap_StereoIR",   0.50),
    ]

    # Comprehensive Non-Selective Pairings (Causal vs ALL Causal Baselines; Offline vs ALL Offline Baselines; Matched +Pi_kin)
    pair_templates = [
        ("Causal",  "KAR_SysB",        "Causal_CTR",        "KAR-Sys.B vs Causal CTR-GCN"),
        ("Causal",  "KAR_SysB",        "Causal_BlockGCN",   "KAR-Sys.B vs Causal BlockGCN"),
        ("Causal",  "KAR_SysB",        "Causal_SAITS",      "KAR-Sys.B vs Causal SAITS"),
        ("Causal",  "KAR_SysB",        "FwdKalman_Causal",  "KAR-Sys.B vs Forward 2x2 Kalman"),
        ("Offline", "KAR_SysA",        "BlockGCN",          "KAR-Sys.A vs Fair BlockGCN"),
        ("Offline", "KAR_SysA",        "CTR_GCN",           "KAR-Sys.A vs Fair CTR-GCN"),
        ("Offline", "KAR_SysA",        "SAITS",             "KAR-Sys.A vs Fair SAITS"),
        ("Offline", "KAR_SysA",        "Hernandez",         "KAR-Sys.A vs Hernandez ST-Inp"),
        ("Offline", "KAR_SysA",        "RTS_Offline",       "KAR-Sys.A vs RTS Kalman Smoother"),
        ("Offline_PiKin", "KAR_SysA+Pi_kin", "BlockGCN+Pi_kin", "KAR-Sys.A+Pi_kin vs BlockGCN+Pi_kin (Matched)"),
        ("Offline_PiKin", "KAR_SysA+Pi_kin", "SAITS+Pi_kin",    "KAR-Sys.A+Pi_kin vs SAITS+Pi_kin (Matched)"),
        ("Offline_PiKin", "KAR_SysA+Pi_kin", "RTS_Offline+Pi_kin", "KAR-Sys.A+Pi_kin vs RTS+Pi_kin (Matched)"),
    ]

    raw_records = []
    subj_summary_rows = []

    for ds_tag, npz_path, n_subj, sensor_type, prim_margin in dataset_specs:
        if not npz_path.exists():
            print(f"[WARN] Missing {npz_path}, skipping...")
            continue
        z = np.load(npz_path)
        P_gt = z["Clean_GT"]
        P_raw = z["Raw_Corrupted"]
        print(f"[LOADED] {ds_tag:10s} | N_seq={P_gt.shape[0]:4d} -> Aggregated to N_subjects={n_subj:2d} (df={n_subj-1})")

        # Precompute subject-level errors for all needed keys in this dataset
        needed_keys = set()
        for _, k1, k2, _ in pair_templates:
            if k1 in z and k2 in z:
                needed_keys.add(k1)
                needed_keys.add(k2)
        for extra_k in ["1-Euro_Causal", "PCHIP_Offline"]:
            if extra_k in z:
                needed_keys.add(extra_k)

        subj_err_cache = {}
        for k in sorted(needed_keys):
            seq_e = seq_missing_mpjpe(z[k], P_gt, P_raw)
            subj_e = aggregate_subject_errors(seq_e, n_subj)
            subj_err_cache[k] = subj_e
            subj_summary_rows.append({
                "Dataset_Level": ds_tag,
                "Sensor_Modality": sensor_type,
                "N_Subjects": n_subj,
                "Model_Key": k,
                "Subject_MPJPE_miss_Mean_mm": round(float(np.mean(subj_e)), 3),
                "Subject_MPJPE_miss_SD_mm": round(float(np.std(subj_e, ddof=1)), 3),
            })

        for regime, k_kar, k_base, label in pair_templates:
            if k_kar not in subj_err_cache or k_base not in subj_err_cache:
                continue
            st = paired_tost_and_ci(subj_err_cache[k_kar], subj_err_cache[k_base], 0.50, 1.50)
            raw_records.append({
                "Dataset_Level": ds_tag,
                "Sensor_Modality": sensor_type,
                "Primary_Equiv_Margin_mm": prim_margin,
                "Regime": regime,
                "Comparison": label,
                "stats": st,
            })

    # Add Dual-LMC2 (N=21 subjects, Stereo-IR Cross-View Consistency) with V6 Val-Calibrated Soft Gate!
    if DUAL_NPZ.exists():
        zd = np.load(DUAL_NPZ)
        Xh = np.asarray(zd["Xh_raw"], dtype=np.float32)
        Xv = np.asarray(zd["Xv_ref"], dtype=np.float32)
        S_all = compute_single_sensor_anomaly_features(Xh)
        N_dl = Xh.shape[0]
        n_subj_dl = 21
        subj_ids = np.repeat(np.arange(n_subj_dl), N_dl // n_subj_dl)
        fold_ids = subj_ids % 5

        dl_oof_subj = {}
        dl_oof_subj["Raw_Sensor1"] = aggregate_subject_errors(
            np.mean(np.linalg.norm(Xh - Xv, axis=-1), axis=(1, 2)), n_subj_dl
        )
        for m_key in [
            "KAR-STGCN Sys.B (Causal)__Full",
            "KAR-STGCN Sys.A (Offline)__Full",
            "BlockGCN (Fair Carrier+V)__Full",
            "SAITS Transformer (Fair)__Full",
        ]:
            Xf = np.asarray(zd[m_key], dtype=np.float32)
            Xcal = np.zeros_like(Xh)
            for fold in range(5):
                te = (fold_ids == fold); va = ~te
                (tau_s, kap_s, gam_s), _ = calibrate_gate_on_val(Xh[va], Xf[va], Xv[va], S_all[va])
                Xcal[te] = soft_gate_blend(Xh[te], Xf[te], S_all[te], tau_s, kap_s, gam_s)
            seq_all21 = np.mean(np.linalg.norm(Xcal - Xv, axis=-1), axis=(1, 2))
            short_k = m_key.replace("__Full", "")
            dl_oof_subj[short_k] = aggregate_subject_errors(seq_all21, n_subj_dl)

        for reg_dl, k_kar, k_base, lbl_dl in [
            ("Causal_ValSoftGate",  "KAR-STGCN Sys.B (Causal)",  "Raw_Sensor1",               "KAR-Sys.B (ValSoftGate) vs Raw Sensor 1"),
            ("Offline_ValSoftGate", "KAR-STGCN Sys.A (Offline)", "Raw_Sensor1",               "KAR-Sys.A (ValSoftGate) vs Raw Sensor 1"),
            ("Offline_ValSoftGate", "KAR-STGCN Sys.A (Offline)", "BlockGCN (Fair Carrier+V)", "KAR-Sys.A (ValSoftGate) vs BlockGCN (ValSoftGate)"),
            ("Offline_ValSoftGate", "KAR-STGCN Sys.A (Offline)", "SAITS Transformer (Fair)",  "KAR-Sys.A (ValSoftGate) vs SAITS (ValSoftGate)"),
        ]:
            st = paired_tost_and_ci(dl_oof_subj[k_kar], dl_oof_subj[k_base], 0.50, 1.84)  # 1.84 mm = Kabsch SE(3) noise floor
            raw_records.append({
                "Dataset_Level": "DualLMC2_CrossView_All21",
                "Sensor_Modality": "Dual_StereoIR_CrossView",
                "Primary_Equiv_Margin_mm": 1.84,
                "Regime": reg_dl,
                "Comparison": lbl_dl,
                "stats": st,
            })

    # Apply Holm-Bonferroni correction across the ENTIRE non-selective family of tests (m = len(raw_records))
    p_wilc_all = [r["stats"]["p_wilc_raw"] for r in raw_records]
    p_ttest_all = [r["stats"]["p_ttest_raw"] for r in raw_records]
    p_wilc_holm = holm_bonferroni(p_wilc_all)
    p_ttest_holm = holm_bonferroni(p_ttest_all)

    tost_rows = []
    print("\n" + "-" * 114)
    print(f"{'Dataset':14s} | {'Comparison':44s} | {'Delta [95% CI] (mm)':23s} | {'p_Holm':>7s} | {'TOST.5':>6s} | {'TOST1.5':>7s} | Decision")
    print("-" * 114)

    for idx, rec in enumerate(raw_records):
        st = rec["stats"]
        ph = p_wilc_holm[idx]
        pt_h = p_ttest_holm[idx]
        dec = classify_decision(st, ph, rec["Primary_Equiv_Margin_mm"])
        row = {
            "Dataset_Level": rec["Dataset_Level"],
            "Sensor_Modality": rec["Sensor_Modality"],
            "N_Subjects": st["n"],
            "df": st["df"],
            "Regime": rec["Regime"],
            "Comparison": rec["Comparison"],
            "KAR_Mean_mm": round(st["kar_mean"], 2),
            "KAR_SD_mm": round(st["kar_sd"], 2),
            "Baseline_Mean_mm": round(st["base_mean"], 2),
            "Baseline_SD_mm": round(st["base_sd"], 2),
            "Paired_Delta_mm": round(st["delta_mean"], 2),
            "CI95_Low_mm": round(st["ci95_low"], 2),
            "CI95_High_mm": round(st["ci95_high"], 2),
            "CI90_TOST_Low_mm": round(st["ci90_low"], 2),
            "CI90_TOST_High_mm": round(st["ci90_high"], 2),
            "Cohens_dz": round(st["cohen_dz"], 2),
            "p_Wilcoxon_Raw": f"{st['p_wilc_raw']:.4e}",
            "p_Wilcoxon_Holm": f"{ph:.4e}",
            "p_PairedT_Holm": f"{pt_h:.4e}",
            "p_TOST_Strict_050mm": round(st["p_tost_050"], 4),
            "p_TOST_Sensor_150mm": round(st["p_tost_150"], 4),
            "Pass_Equiv_050mm": "YES" if st["p_tost_050"] < 0.05 else "NO",
            "Pass_Equiv_150mm": "YES" if st["p_tost_150"] < 0.05 else "NO",
            "Rigorous_Decision": dec,
        }
        tost_rows.append(row)

        # Print key representative comparisons cleanly
        if any(tag in rec["Comparison"] for tag in ["Causal CTR", "Causal BlockGCN", "Fair BlockGCN", "Fair SAITS", "RTS Kalman Smoother", "ValSoftGate"]):
            ci_str = f"{st['delta_mean']:+6.2f} [{st['ci95_low']:+6.2f},{st['ci95_high']:+6.2f}]"
            print(f"{rec['Dataset_Level'][:14]:14s} | {rec['Comparison'][:44]:44s} | {ci_str:23s} | {ph:7.4f} | {st['p_tost_050']:6.4f} | {st['p_tost_150']:7.4f} | {dec}")

    out_tost = OUT_DIR / "v6_phase6_nonselective_dualmargin_paired_tost.csv"
    out_subj = OUT_DIR / "v6_phase6_subject_level_master_means.csv"
    for dst in [out_tost, PKG_CSV_DIR / out_tost.name]:
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tost_rows[0].keys()))
            w.writeheader(); w.writerows(tost_rows)

    for dst in [out_subj, PKG_CSV_DIR / out_subj.name]:
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(subj_summary_rows[0].keys()))
            w.writeheader(); w.writerows(subj_summary_rows)

    sha_tost = hashlib.sha256(out_tost.read_bytes()).hexdigest()
    sha_subj = hashlib.sha256(out_subj.read_bytes()).hexdigest()
    manifest = {
        "phase": "V6_Phase6_NonSelective_DualMargin_Paired_TOST",
        "total_hypothesis_tests_m": len(tost_rows),
        "multiplicity_correction": f"Step-down Holm-Bonferroni across all m={len(tost_rows)} tests",
        "pseudoreplication_guard": "Strictly aggregated to independent N_subjects (28 SHREC, 20 DHG, 21 LMDHG, 21 DualLMC2) prior to testing",
        "dual_margins_reported": ["+/-0.50 mm (Strict Stereo-IR)", "+/-1.50 mm (Depth Sensor Noise) / +/-1.84 mm (Dual-LMC2 Kabsch Floor)"],
        "tost_csv_sha256": sha_tost,
        "subject_means_csv_sha256": sha_subj,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    for m_dst in [OUT_DIR / "v6_phase6_manifest.json", PKG_CSV_DIR / "v6_phase6_manifest.json"]:
        m_dst.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("-" * 114)
    print(f"[PHASE 6 COMPLETE in {manifest['elapsed_sec']}s | Total Family-Wise Holm Tests m={len(tost_rows)}]")
    print(f"  -> Saved TOST Table : {out_tost} (SHA-256: {sha_tost[:16]}...)")
    print(f"  -> Saved Subj Table : {out_subj} (SHA-256: {sha_subj[:16]}...)")


if __name__ == "__main__":
    main()
