import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
OUT_DIR = ROOT / "results_reviewer_revision_v6"
PKG_CSV_DIR = ROOT / "JVCIR_Submission_Package_v6" / "verified_csv"

from v6_phase4_duallmc2_val_calibrated_gate import (
    locate_duallmc2_cache,
    compute_single_sensor_anomaly_features,
    BONE_PAIRS, CHILD_TO_BONE_IDX, PARENT_MAP,
    evaluate_subsets,
)

def extract_rich_joint_features(Xh: np.ndarray) -> np.ndarray:
    """สร้างเมทริกซ์คุณลักษณะ 6 มิติต่อ (N, T, 21) จาก Sensor 1 ล้วนๆ สำหรับฝึก Learned BCE Gate"""
    N, T, J, _ = Xh.shape
    bone_vecs = np.stack([Xh[:, :, v, :] - Xh[:, :, u, :] for (u, v) in BONE_PAIRS], axis=-1)
    bone_lens = np.linalg.norm(bone_vecs, axis=2)
    ref_lens = np.clip(np.median(bone_lens[:, :min(10, T), :], axis=1, keepdims=True), 5.0, None)
    rel_bone = np.abs(bone_lens - ref_lens) / ref_lens

    f_bone = np.zeros((N, T, J), dtype=np.float32)
    f_pbone = np.zeros((N, T, J), dtype=np.float32)
    for j in range(1, J):
        f_bone[:, :, j] = rel_bone[:, :, CHILD_TO_BONE_IDX[j]]
        p = PARENT_MAP[j]
        if p > 0:
            f_pbone[:, :, j] = rel_bone[:, :, CHILD_TO_BONE_IDX[p]]

    vel = np.zeros_like(Xh); vel[:, 1:] = Xh[:, 1:] - Xh[:, :-1]
    f_vel = np.linalg.norm(vel, axis=-1) / 25.0

    acc = np.zeros_like(Xh); acc[:, 2:] = Xh[:, 2:] - 2.0 * Xh[:, 1:-1] + Xh[:, :-2]
    f_acc = np.linalg.norm(acc, axis=-1) / 20.0

    palm_center = np.mean(Xh[:, :, [0, 5, 9, 13, 17], :], axis=2, keepdims=True)
    f_dist = np.linalg.norm(Xh - palm_center, axis=-1) / 100.0
    f_rule = compute_single_sensor_anomaly_features(Xh)

    return np.stack([f_bone, f_pbone, f_vel, f_acc, f_dist, f_rule], axis=-1).astype(np.float32)

def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Wilcoxon-Mann-Whitney rank-based ROC-AUC (no sklearn dependency required)"""
    y_true = y_true.astype(np.int32).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    auc = (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)

def train_bce_logistic_gate(X_feat: np.ndarray, y_bin: np.ndarray, lr=0.15, steps=180):
    """ฝึก Learned Confidence Gate ด้วย Weighted Binary Cross-Entropy (Detection Loss) บน Validation Fold"""
    mu = X_feat.mean(axis=0, keepdims=True)
    sd = X_feat.std(axis=0, keepdims=True) + 1e-5
    Xn = (X_feat - mu) / sd
    w = np.zeros((Xn.shape[1], 1), dtype=np.float32)
    b = np.float32(0.0)
    pos_rate = float(np.clip(np.mean(y_bin), 0.05, 0.95))
    pos_weight = (1.0 - pos_rate) / pos_rate

    # Subsample deterministically for fast exact convergence over 700k points
    idx = np.arange(0, Xn.shape[0], 4)
    Xs = Xn[idx]
    ys = y_bin[idx, None].astype(np.float32)
    sample_w = np.where(ys > 0.5, pos_weight, 1.0).astype(np.float32)

    for _ in range(steps):
        logits = np.clip(Xs @ w + b, -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        grad_z = (prob - ys) * sample_w / float(len(Xs))
        w -= lr * (Xs.T @ grad_z + 1e-4 * w)
        b -= lr * float(np.sum(grad_z))
    return w, b, mu, sd

def main():
    print("=" * 92)
    print(" V6 PHASE 4B: LEARNED BCE DETECTION GATE vs KINEMATIC ANOMALY GATE (AUC / P / R AUDIT)")
    print("=" * 92)
    _, _, data_dict = locate_duallmc2_cache()
    Xh_raw = np.asarray(data_dict["Xh_raw"], dtype=np.float32)
    Xv_ref = np.asarray(data_dict["Xv_ref"], dtype=np.float32)
    N, T, J, _ = Xh_raw.shape
    raw_err = np.linalg.norm(Xh_raw - Xv_ref, axis=-1)
    y_gt_occ = (raw_err > 25.0).astype(np.float32)  # Ground-truth severe cross-view shadow

    feats = extract_rich_joint_features(Xh_raw)  # (N, T, 21, 6)
    S_rule = feats[..., 5]

    n_subj = 21 if (N % 21 == 0) else 5
    subj_ids = np.repeat(np.arange(n_subj), N // n_subj)
    fold_ids = subj_ids % 5

    oof_prob_learned = np.zeros((N, T, J), dtype=np.float32)
    oof_thr_learned = np.zeros(5, dtype=np.float32)
    oof_thr_rule = np.zeros(5, dtype=np.float32)

    for fold in range(5):
        te = (fold_ids == fold)
        tr = ~te
        X_tr = feats[tr].reshape(-1, 6)
        y_tr = y_gt_occ[tr].reshape(-1)
        w, b, mu, sd = train_bce_logistic_gate(X_tr, y_tr)

        # Predict OOF probability on unseen subjects
        X_te = (feats[te].reshape(-1, 6) - mu) / sd
        p_te = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w + b, -20.0, 20.0)))
        oof_prob_learned[te] = p_te.reshape(-1, T, J)

        # Select F1-optimal detection threshold strictly on training/validation fold
        X_tr_n = (X_tr[::8] - mu) / sd
        p_tr = (1.0 / (1.0 + np.exp(-np.clip(X_tr_n @ w + b, -20.0, 20.0)))).ravel()
        y_tr_s = y_tr[::8]
        best_f1, best_t = -1.0, 0.5
        for t in np.linspace(0.25, 0.75, 21):
            pred = p_tr >= t
            tp = np.sum(pred & (y_tr_s == 1))
            fp = np.sum(pred & (y_tr_s == 0))
            fn = np.sum((~pred) & (y_tr_s == 1))
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        oof_thr_learned[fold] = best_t

        s_tr = S_rule[tr].ravel()[::8]
        best_f1_r, best_tr = -1.0, 0.35
        for t in np.linspace(0.10, 0.90, 25):
            pred = s_tr >= t
            tp = np.sum(pred & (y_tr_s == 1))
            fp = np.sum(pred & (y_tr_s == 0))
            fn = np.sum((~pred) & (y_tr_s == 1))
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1_r:
                best_f1_r, best_tr = f1, t
        oof_thr_rule[fold] = best_tr

    # Evaluate OOF Detection Metrics & Downstream KAR-Sys.A / KAR-Sys.B Restoration
    det_rows = []
    for g_name, score_map, thr_val in [
        ("Kinematic Anomaly Score Gate (Val-Calibrated)", S_rule, float(np.mean(oof_thr_rule))),
        ("Learned 6-Feat BCE Logistic Gate (5-Fold OOF)", oof_prob_learned, float(np.mean(oof_thr_learned))),
    ]:
        auc = compute_roc_auc(y_gt_occ, score_map)
        pred_bin = score_map >= thr_val
        gt_bin = y_gt_occ == 1
        tp = int(np.sum(pred_bin & gt_bin))
        fp = int(np.sum(pred_bin & (~gt_bin)))
        fn = int(np.sum((~pred_bin) & gt_bin))
        tn = int(np.sum((~pred_bin) & (~gt_bin)))
        prec = 100.0 * tp / max(tp + fp, 1)
        rec = 100.0 * tp / max(tp + fn, 1)
        spec = 100.0 * tn / max(tn + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)

        # Blend KAR-Sys.A & KAR-Sys.B using validation-calibrated gamma on OOF probabilities
        for m_key in ["KAR-STGCN Sys.B (Causal)__Full", "KAR-STGCN Sys.A (Offline)__Full", "SAITS Transformer (Fair)__Full"]:
            X_full = np.asarray(data_dict[m_key], dtype=np.float32)
            X_cal = np.zeros_like(Xh_raw)
            for fold in range(5):
                te = (fold_ids == fold); va = ~te
                # Calibrate gamma & midpoint on validation subjects
                best_e = float(np.mean(np.linalg.norm(Xh_raw[va] - Xv_ref[va], axis=-1)))
                best_g, best_m = 0.0, thr_val
                for mid in [thr_val * 0.85, thr_val, thr_val * 1.15]:
                    w_va = 1.0 / (1.0 + np.exp(-np.clip((score_map[va] - mid) / 0.15, -20.0, 20.0)))
                    for gam in [0.25, 0.45, 0.65, 0.85, 1.0]:
                        Xc = Xh_raw[va] + (w_va * gam)[..., None] * (X_full[va] - Xh_raw[va])
                        e = float(np.mean(np.linalg.norm(Xc - Xv_ref[va], axis=-1)))
                        if e < best_e - 1e-4:
                            best_e, best_g, best_m = e, gam, mid
                w_te = (1.0 / (1.0 + np.exp(-np.clip((score_map[te] - best_m) / 0.15, -20.0, 20.0)))) * best_g
                X_cal[te] = (1.0 - w_te[..., None]) * Xh_raw[te] + w_te[..., None] * X_full[te]

            a21, sev, cln, blce, _ = evaluate_subsets(X_cal, Xv_ref, raw_err)
            det_rows.append({
                "Gate_Detector": g_name,
                "Backbone": m_key.replace("__Full", ""),
                "ROC_AUC": round(auc, 4),
                "Val_Threshold": round(thr_val, 3),
                "Precision_pct": round(prec, 2),
                "Recall_Sensitivity_pct": round(rec, 2),
                "Specificity_UnoccPreserv_pct": round(spec, 2),
                "Det_F1_pct": round(f1, 2),
                "All21_MPJPE_mm": round(a21, 2),
                "SevereShadow_MPJPE_mm": round(sev, 2),
                "CleanVisible_MPJPE_mm": round(cln, 2),
                "BLCE_mm": round(blce, 2),
            })
            print(f"[{g_name[:26]:26s}] {m_key.replace('__Full','')[:24]:24s} | AUC={auc:.3f} | P={prec:5.1f}% R={rec:5.1f}% Spec={spec:5.1f}% | All21={a21:.2f} (Sev={sev:.2f}, Cln={cln:.2f})")

    out_csv = OUT_DIR / "v6_phase4b_gate_detection_auc_vs_learned.csv"
    for dst in [out_csv, PKG_CSV_DIR / out_csv.name]:
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
            w.writeheader(); w.writerows(det_rows)
    print(f"[PHASE 4B SAVED] {out_csv} (SHA-256: {hashlib.sha256(out_csv.read_bytes()).hexdigest()[:16]}...)\n")

if __name__ == "__main__":
    main()
