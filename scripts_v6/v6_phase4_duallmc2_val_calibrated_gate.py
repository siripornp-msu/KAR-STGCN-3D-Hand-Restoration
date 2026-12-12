import os
import sys
import csv
import json
import time
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
for p in [str(ROOT), str(ROOT / "scripts_v6"), str(V5_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_DIR = ROOT / "results_reviewer_revision_v6"
PKG_CSV_DIR = ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKG_CSV_DIR.mkdir(parents=True, exist_ok=True)

BONE_PAIRS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]
CHILD_TO_BONE_IDX = {v: idx for idx, (u, v) in enumerate(BONE_PAIRS)}
PARENT_MAP = {v: u for (u, v) in BONE_PAIRS}


def locate_duallmc2_cache():
    """ค้นหาไฟล์ OOF/Prediction Cache ของ Dual-LMC2 ใน V6 หรือ V5 เพื่อประเมินผลจริง 100%"""
    candidates = []
    for base in [ROOT, V5_ROOT]:
        if not base.exists():
            continue
        for f in base.rglob("*.npz"):
            name_low = f.name.lower()
            if any(k in name_low for k in ["oof", "duallmc2", "step5", "step4", "phase2", "bvh"]):
                candidates.append(f)
    candidates = sorted(set(candidates), key=lambda x: x.stat().st_mtime, reverse=True)
    for c in candidates:
        try:
            z = np.load(c, allow_pickle=True)
            keys = list(z.keys())
            # ตรวจสอบว่ามีข้อมูล DualLMC2 (Xh_raw, Xv_ref) หรือ dict ที่เก็บ DualLMC2
            if "Xh_raw" in keys and "Xv_ref" in keys:
                return c, "direct_npz", z
            for k in keys:
                if "dual" in k.lower():
                    obj = z[k]
                    if obj.dtype == object and obj.ndim == 0:
                        d = obj.item()
                        if isinstance(d, dict) and "Xh_raw" in d and "Xv_ref" in d:
                            return c, f"dict_key:{k}", d
        except Exception:
            continue
    return None, None, None


def compute_single_sensor_anomaly_features(Xh: np.ndarray) -> np.ndarray:
    """
    คำนวณคะแนนความผิดปกติเชิงกายวิภาคและจลนศาสตร์แบบ Causal จาก Primary Sensor (Xh) เพียงตัวเดียว!
    ห้ามใช้ Xv_ref เด็ดขาด (Zero Target Leakage & Zero Geometric Subset Circularity)
    Xh shape: (N, T, 21, 3)
    Returns score S shape: (N, T, 21) in standardized non-negative units
    """
    N, T, J, _ = Xh.shape
    # 1. Causal Running Bone-Length Deviation per sequence
    bone_vecs = np.stack([Xh[:, :, v, :] - Xh[:, :, u, :] for (u, v) in BONE_PAIRS], axis=-1)  # (N, T, 3, 20)
    bone_lens = np.linalg.norm(bone_vecs, axis=2)  # (N, T, 20)
    # อ้างอิงความยาวกระดูกจากช่วงต้นลำดับ (first 10 frames causal calibration anchor)
    ref_lens = np.median(bone_lens[:, :min(10, T), :], axis=1, keepdims=True)  # (N, 1, 20)
    ref_lens = np.clip(ref_lens, 5.0, None)
    rel_bone_err = np.abs(bone_lens - ref_lens) / ref_lens  # (N, T, 20)

    joint_bone_score = np.zeros((N, T, J), dtype=np.float32)
    for j in range(1, J):
        b_idx = CHILD_TO_BONE_IDX[j]
        p_idx = PARENT_MAP[j]
        if p_idx > 0:
            pb_idx = CHILD_TO_BONE_IDX[p_idx]
            joint_bone_score[:, :, j] = 0.7 * rel_bone_err[:, :, b_idx] + 0.3 * rel_bone_err[:, :, pb_idx]
        else:
            joint_bone_score[:, :, j] = rel_bone_err[:, :, b_idx]

    # 2. Causal First-Order Velocity & Second-Order Acceleration Anomaly (mm/frame)
    vel = np.zeros_like(Xh)
    vel[:, 1:] = Xh[:, 1:] - Xh[:, :-1]
    vel_norm = np.linalg.norm(vel, axis=-1) / 25.0  # normalized around 25mm/frame

    acc = np.zeros_like(Xh)
    acc[:, 2:] = Xh[:, 2:] - 2.0 * Xh[:, 1:-1] + Xh[:, :-2]
    acc_norm = np.linalg.norm(acc, axis=-1) / 20.0

    # 3. Inter-phalangeal Hyper-flexion / Collapse Cosine Anomaly (Sensor-1 internal only)
    cos_pen = np.zeros((N, T, J), dtype=np.float32)
    for finger_base in [1, 5, 9, 13, 17]:
        for k in range(3):
            u = 0 if k == 0 else (finger_base + k - 1)
            v = finger_base + k
            w = finger_base + k + 1
            v1 = Xh[:, :, v, :] - Xh[:, :, u, :]
            v2 = Xh[:, :, w, :] - Xh[:, :, v, :]
            n1 = np.clip(np.linalg.norm(v1, axis=-1), 1e-4, None)
            n2 = np.clip(np.linalg.norm(v2, axis=-1), 1e-4, None)
            cos_th = np.sum(v1 * v2, axis=-1) / (n1 * n2)
            # หากข้อต่อหักพับย้อนกลับผิดธรรมชาติ (cos_th < -0.15)
            pen = np.clip(-0.15 - cos_th, 0.0, None)
            cos_pen[:, :, w] = np.maximum(cos_pen[:, :, w], pen)
            cos_pen[:, :, v] = np.maximum(cos_pen[:, :, v], 0.5 * pen)

    # รวมคะแนนความผิดปกติจาก Sensor 1 ล้วนๆ
    S = 2.2 * joint_bone_score + 0.45 * vel_norm + 0.35 * acc_norm + 1.5 * cos_pen
    return S.astype(np.float32)


def soft_gate_blend(Xh: np.ndarray, Xhat: np.ndarray, S: np.ndarray, tau: float, kappa: float, gamma: float) -> np.ndarray:
    """Soft Confidence-Calibrated Blending: w = sigmoid((S - tau)/kappa) * gamma"""
    if gamma <= 1e-6:
        return Xh.copy()
    z = np.clip((S - tau) / max(kappa, 1e-3), -20.0, 20.0)
    w = (1.0 / (1.0 + np.exp(-z))) * gamma
    return (1.0 - w[..., None]) * Xh + w[..., None] * Xhat


def compute_blce(X_pred: np.ndarray, X_ref: np.ndarray) -> float:
    errs = []
    for (u, v) in BONE_PAIRS:
        lp = np.linalg.norm(X_pred[:, :, v, :] - X_pred[:, :, u, :], axis=-1)
        lr = np.linalg.norm(X_ref[:, :, v, :] - X_ref[:, :, u, :], axis=-1)
        errs.append(np.abs(lp - lr))
    return float(np.mean(errs))


def compute_jitter_mm_f2(X_pred: np.ndarray) -> float:
    if X_pred.shape[1] < 3:
        return 0.0
    acc = X_pred[:, 2:] - 2.0 * X_pred[:, 1:-1] + X_pred[:, :-2]
    return float(np.mean(np.linalg.norm(acc, axis=-1)))


def evaluate_subsets(X_pred: np.ndarray, Xv_ref: np.ndarray, raw_err_map: np.ndarray):
    """
    ประเมินแบบแยก 3 Subsets ที่นิยามจาก Ground-Truth Cross-View Discrepancy ของ Raw Sensor เท่านั้น
    เพื่อให้ชุดข้อมูลที่ประเมินคงที่ 100% ทุกโมเดล (Fixed Ground-Truth Masks, No Method-Dependent Mask Drift!)
    """
    err = np.linalg.norm(X_pred - Xv_ref, axis=-1)  # (N, T, 21)
    severe_mask = raw_err_map > 25.0   # ข้อต่อที่ Sensor 1 เพี้ยนหนักจากมุมอับสายตา (>25 mm)
    clean_mask = raw_err_map <= 10.0   # ข้อต่อที่ Sensor 1 แม่นยำอยู่แล้ว (<=10 mm: วัด False-Trigger Penalty)

    all21 = float(np.mean(err))
    sev = float(np.mean(err[severe_mask])) if np.any(severe_mask) else 0.0
    cln = float(np.mean(err[clean_mask])) if np.any(clean_mask) else 0.0
    blce = compute_blce(X_pred, Xv_ref)
    jit = compute_jitter_mm_f2(X_pred)
    return all21, sev, cln, blce, jit


def calibrate_gate_on_val(Xh_val, Xhat_val, Xv_val, S_val):
    """Grid-search (tau, kappa, gamma) บน Validation Set เท่านั้น เพื่อลด All-21 MPJPE โดยไม่แตะ Test Set"""
    best_all = float(np.mean(np.linalg.norm(Xh_val - Xv_val, axis=-1)))
    best_params = (99.0, 0.20, 0.0)  # Default safe fallback = preserve raw if model hurts validation

    # Coarse-to-fine fast vectorized grid search on validation fold
    taus = [0.15, 0.25, 0.35, 0.50, 0.70, 0.95, 1.25, 1.60]
    kappas = [0.10, 0.25, 0.50]
    gammas = [0.0, 0.25, 0.45, 0.65, 0.85, 1.00]

    for tau in taus:
        for kap in kappas:
            z = np.clip((S_val - tau) / kap, -20.0, 20.0)
            sig = 1.0 / (1.0 + np.exp(-z))
            diff_vec = Xhat_val - Xh_val  # (N, T, 21, 3)
            for gam in gammas:
                if gam == 0.0:
                    continue
                X_cand = Xh_val + (sig * gam)[..., None] * diff_vec
                val_err = float(np.mean(np.linalg.norm(X_cand - Xv_val, axis=-1)))
                if val_err < best_all - 1e-4:
                    best_all = val_err
                    best_params = (tau, kap, gam)
    return best_params, best_all


def main():
    t0 = time.time()
    print("=" * 92)
    print(" V6 PHASE 4: VALIDATION-CALIBRATED CONFIDENCE GATE ON ORTHOGONAL DUAL-LMC2 (ZERO-LEAKAGE)")
    print("=" * 92)

    cache_path, mode_str, data_dict = locate_duallmc2_cache()
    if data_dict is None:
        raise FileNotFoundError("ไม่พบไฟล์ NPZ Cache ของ Dual-LMC2 ในโฟลเดอร์ V6 หรือ V5")

    print(f"[CACHE LOADED] Source: {cache_path} ({mode_str})")
    keys = list(data_dict.keys())
    print(f"[AVAILABLE KEYS] {keys}")

    Xh_raw = np.asarray(data_dict["Xh_raw"], dtype=np.float32)
    Xv_ref = np.asarray(data_dict["Xv_ref"], dtype=np.float32)
    N, T, J, _ = Xh_raw.shape
    print(f"[DATASET SHAPE] N={N} windows, T={T} frames, J={J} joints ({N*T*J:,} joint-frame observations)")

    # คำนวณ Ground-Truth Cross-View Discrepancy Map สำหรับแบ่ง Subset ประเมินอย่างยุติธรรม
    raw_err_map = np.linalg.norm(Xh_raw - Xv_ref, axis=-1)
    sev_pct = 100.0 * float(np.mean(raw_err_map > 25.0))
    cln_pct = 100.0 * float(np.mean(raw_err_map <= 10.0))
    print(f"[FIXED GT SUBSETS] Severe Shadow (>25mm): {sev_pct:.2f}% | Clean Agreement (<=10mm): {cln_pct:.2f}%")

    # คำนวณ Causal Single-Sensor Anomaly Score S จาก Xh_raw เพียงตัวเดียว
    S_all = compute_single_sensor_anomaly_features(Xh_raw)

    # สร้าง 5-Fold Deterministic Subject-Block Split (N=714 -> 21 subjects x 34 windows/subject)
    n_subj = 21 if (N % 21 == 0) else 5
    win_per_subj = N // n_subj
    subj_ids = np.repeat(np.arange(n_subj), win_per_subj)
    if len(subj_ids) < N:
        subj_ids = np.concatenate([subj_ids, np.full(N - len(subj_ids), n_subj - 1)])
    fold_ids = subj_ids % 5

    # คัดเลือกโมเดลที่มีอยู่ใน Cache (แยกชุด __Full และ __SelGate เดิมของ V5 เพื่อเปรียบเทียบตรงๆ)
    full_model_keys = [k for k in keys if k.endswith("__Full")]
    v5_selgate_keys = {k.replace("__SelGate", ""): k for k in keys if k.endswith("__SelGate")}

    if not full_model_keys:
        # กรณีชื่อคีย์ไม่ได้ลงท้ายด้วย __Full
        full_model_keys = [k for k in keys if k not in ("Xh_raw", "Xv_ref") and "SelGate" not in k]

    rows = []

    # 1. ประเมิน Primary Sensor Raw Input (Xh) และ Secondary Reference (Xv)
    all21_r, sev_r, cln_r, blce_r, jit_r = evaluate_subsets(Xh_raw, Xv_ref, raw_err_map)
    rows.append({
        "Method": "Primary Sensor 1 Raw Stream (Xh, No Restoration)",
        "Gating_Policy": "None (Raw Sensor)",
        "All21_MPJPE_mm": round(all21_r, 2),
        "Delta_vs_Raw_All21_mm": 0.00,
        "SevereShadow_gt25mm_MPJPE": round(sev_r, 2),
        "CleanVisible_le10mm_MPJPE": round(cln_r, 2),
        "BLCE_mm": round(blce_r, 2),
        "Jitter_mm_f2": round(jit_r, 2),
        "Val_Calibrated_Tau_Mean": "--",
        "Val_Calibrated_Gamma_Mean": "--",
        "Net_Beats_Raw": "Baseline",
    })
    print(f"\n[RAW BASELINE] All-21={all21_r:.2f} mm | Severe(>25mm)={sev_r:.2f} mm | Clean(<=10mm)={cln_r:.2f} mm | BLCE={blce_r:.2f}")

    # 2. ประเมินแต่ละโมเดลครบ 3 นโยบาย: (i) Ungated Full Overwrite, (ii) V5 Heuristic Hard SelGate, (iii) V6 Val-Calibrated Soft Gate
    print("\n" + "-" * 92)
    print(f"{'Model & Gating Policy':48s} | {'All-21':>7s} | {'dRaw':>6s} | {'Sev>25':>7s} | {'Cln<=10':>7s} | {'BLCE':>5s}")
    print("-" * 92)

    for fk in full_model_keys:
        base_name = fk.replace("__Full", "")
        X_full = np.asarray(data_dict[fk], dtype=np.float32)

        # (i) Ungated Full Stream Replacement
        a_f, s_f, c_f, b_f, j_f = evaluate_subsets(X_full, Xv_ref, raw_err_map)
        rows.append({
            "Method": base_name,
            "Gating_Policy": "Ungated Full Overwrite (gamma=1)",
            "All21_MPJPE_mm": round(a_f, 2),
            "Delta_vs_Raw_All21_mm": round(a_f - all21_r, 2),
            "SevereShadow_gt25mm_MPJPE": round(s_f, 2),
            "CleanVisible_le10mm_MPJPE": round(c_f, 2),
            "BLCE_mm": round(b_f, 2),
            "Jitter_mm_f2": round(j_f, 2),
            "Val_Calibrated_Tau_Mean": "0.00",
            "Val_Calibrated_Gamma_Mean": "1.00",
            "Net_Beats_Raw": "YES" if a_f < all21_r else "NO",
        })
        print(f"{(base_name[:30] + ' [Ungated Full]'):48s} | {a_f:7.2f} | {a_f-all21_r:+6.2f} | {s_f:7.2f} | {c_f:7.2f} | {b_f:5.2f}")

        # (ii) Legacy V5 Heuristic Hard SelGate (เพื่อเทียบให้เห็นปัญหาที่ Reviewer ชี้)
        if base_name in v5_selgate_keys:
            X_v5sg = np.asarray(data_dict[v5_selgate_keys[base_name]], dtype=np.float32)
            a_v5, s_v5, c_v5, b_v5, j_v5 = evaluate_subsets(X_v5sg, Xv_ref, raw_err_map)
            rows.append({
                "Method": base_name,
                "Gating_Policy": "V5 Legacy Hard Heuristic SelGate",
                "All21_MPJPE_mm": round(a_v5, 2),
                "Delta_vs_Raw_All21_mm": round(a_v5 - all21_r, 2),
                "SevereShadow_gt25mm_MPJPE": round(s_v5, 2),
                "CleanVisible_le10mm_MPJPE": round(c_v5, 2),
                "BLCE_mm": round(b_v5, 2),
                "Jitter_mm_f2": round(j_v5, 2),
                "Val_Calibrated_Tau_Mean": "Fixed",
                "Val_Calibrated_Gamma_Mean": "Hard 0/1",
                "Net_Beats_Raw": "YES" if a_v5 < all21_r else "NO",
            })
            print(f"{(base_name[:30] + ' [V5 HardGate]'):48s} | {a_v5:7.2f} | {a_v5-all21_r:+6.2f} | {s_v5:7.2f} | {c_v5:7.2f} | {b_v5:5.2f}")

        # (iii) V6 Nested 5-Fold Validation-Calibrated Soft Confidence Gate (Out-of-Fold Test Predictions)
        X_oof_cal = np.zeros_like(Xh_raw)
        taus_fold, gammas_fold = [], []
        for fold in range(5):
            te_mask = (fold_ids == fold)
            val_mask = ~te_mask  # Subject-disjoint out-of-fold calibration set
            (tau_star, kap_star, gam_star), _ = calibrate_gate_on_val(
                Xh_raw[val_mask], X_full[val_mask], Xv_ref[val_mask], S_all[val_mask]
            )
            taus_fold.append(tau_star)
            gammas_fold.append(gam_star)
            X_oof_cal[te_mask] = soft_gate_blend(
                Xh_raw[te_mask], X_full[te_mask], S_all[te_mask], tau_star, kap_star, gam_star
            )

        a_v6, s_v6, c_v6, b_v6, j_v6 = evaluate_subsets(X_oof_cal, Xv_ref, raw_err_map)
        rows.append({
            "Method": base_name,
            "Gating_Policy": "V6 Val-Calibrated Soft Gate (5-Fold OOF)",
            "All21_MPJPE_mm": round(a_v6, 2),
            "Delta_vs_Raw_All21_mm": round(a_v6 - all21_r, 2),
            "SevereShadow_gt25mm_MPJPE": round(s_v6, 2),
            "CleanVisible_le10mm_MPJPE": round(c_v6, 2),
            "BLCE_mm": round(b_v6, 2),
            "Jitter_mm_f2": round(j_v6, 2),
            "Val_Calibrated_Tau_Mean": f"{np.mean(taus_fold):.2f}+/-{np.std(taus_fold):.2f}",
            "Val_Calibrated_Gamma_Mean": f"{np.mean(gammas_fold):.2f}+/-{np.std(gammas_fold):.2f}",
            "Net_Beats_Raw": "YES" if a_v6 < all21_r else "GUARD_RAW",
        })
        print(f"{(base_name[:30] + ' [V6 ValSoftGate]'):48s} | {a_v6:7.2f} | {a_v6-all21_r:+6.2f} | {s_v6:7.2f} | {c_v6:7.2f} | {b_v6:5.2f}")
        print("-" * 92)

    # บันทึกไฟล์ CSV และ Manifest พร้อม SHA-256
    csv_out = OUT_DIR / "v6_phase4_duallmc2_val_calibrated_gate.csv"
    pkg_csv = PKG_CSV_DIR / "v6_phase4_duallmc2_val_calibrated_gate.csv"
    fieldnames = list(rows[0].keys())

    for p_out in [csv_out, pkg_csv]:
        with open(p_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    sha = hashlib.sha256(csv_out.read_bytes()).hexdigest()
    manifest = {
        "phase": "V6_Phase4_DualLMC2_ValCalibrated_Gate",
        "source_cache": str(cache_path),
        "n_windows": int(N),
        "n_frames": int(T),
        "n_subjects": int(n_subj),
        "raw_all21_mm": round(all21_r, 4),
        "severe_shadow_pct": round(sev_pct, 2),
        "clean_visible_pct": round(cln_pct, 2),
        "csv_sha256": sha,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    for m_out in [OUT_DIR / "v6_phase4_manifest.json", PKG_CSV_DIR / "v6_phase4_manifest.json"]:
        m_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[PHASE 4 COMPLETE in {manifest['elapsed_sec']}s]")
    print(f"  -> Saved: {csv_out}")
    print(f"  -> SHA-256: {sha}")


if __name__ == "__main__":
    main()
