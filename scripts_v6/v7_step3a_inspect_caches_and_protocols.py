# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np

V6_ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")

print("=" * 100)
print(" V7 STEP 3A: READ-ONLY EDGE-CASE & PROTOCOL ALIGNMENT CHECK (STEP 3 vs STEP 4 vs STEP 5)")
print("=" * 100)

# 1. Check exact subject counts in SHREC'17, DHG-14/28, and LMDHG official splits vs OOF caches
for name, fn, te_slice in [
    ("SHREC17", "SHREC2017_genuine_N28_2800seq_T60.npz", slice(1960, 2800)),
    ("DHG1428", "DHG1428_genuine_N20_2800seq_T60.npz", slice(1960, 2800)),
    ("LMDHG",   "LMDHG_genuine_canonical21_T60.npz",     slice(None)),
    ("DualLMC2","Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz", slice(None)),
]:
    p = V5_ROOT / "LMC2_Benchmark_Dataset" / "02_genuine_real_npz" / fn
    with np.load(p) as z:
        ks = list(z.files)
        s_all = np.unique(z["subject_id"])
        s_te = np.unique(z["subject_id"][te_slice])
        x_key = "X_gt_mm" if "X_gt_mm" in ks else "X_horiz_mm"
        X = z[x_key]
        valid_gt_pct = 100.0 * float(np.mean(np.linalg.norm(X, axis=-1) > 1e-3))
        print(f"  [{name:8s}] shape={X.shape} | TotalSubj={len(s_all):2d} | TestSplitSubj={len(s_te):2d} ({s_te.tolist()[:10]}) | NonZeroGT={valid_gt_pct:6.2f}% | keys={ks}")

# 2. Verify LMDHG_L4_oof.npz exact missing mask WITH M_gt_valid guard!
oof_lm = V5_ROOT / "results_reviewer_revision_v5" / "step5_oof_cache" / "LMDHG_L4_oof.npz"
with np.load(oof_lm) as z:
    print("\n[2] ALL 25 KEYS IN OOF CACHE:", list(z.files))
    gt = z["Clean_GT"]
    raw = z["Raw_Corrupted"]
    m_gt_valid = np.linalg.norm(gt, axis=-1) > 1e-3
    pchip_diff = np.linalg.norm(z["PCHIP_Offline"] - raw, axis=-1) > 1e-4
    true_miss = pchip_diff & m_gt_valid
    for mk in ["KAR_SysB", "Causal_CTR", "Causal_BlockGCN", "KAR_SysA", "BlockGCN", "SAITS", "RTS_Offline"]:
        if mk in z:
            err_miss = float(np.mean(np.linalg.norm(z[mk] - gt, axis=-1)[true_miss]))
            err_all = float(np.mean(np.linalg.norm(z[mk] - gt, axis=-1)[m_gt_valid]))
            print(f"  LMDHG_L4_oof (M_gt_valid guarded) | {mk:18s} | MPJPE_miss={err_miss:6.2f} mm | MPJPE_all={err_all:6.2f} mm")

# 3. Check DHG1428 split in step3_complete_5seed_symmetric_benchmarks.py!
s3_py = V5_ROOT / "step3_complete_5seed_symmetric_benchmarks.py"
print("\n[3] EXACT SPLITS IN step3_complete_5seed_symmetric_benchmarks.py (lines 95..220):")
for i, ln in enumerate(s3_py.read_text(encoding="utf-8-sig").splitlines()[95:220], 96):
    if any(w in ln for w in ["dhg", "sh_", "lm_", "run_", "te_", "tr_", "subj", "Fold", "corrupt"]):
        print(f"  L{i:03d}: {ln}")

# 4. Locate step4 & step5 scripts in V5_ROOT to inspect Geometric-Shadow & .BVH definitions
for pat in ["*step4*.py", "*step5*.py"]:
    for sp in sorted(V5_ROOT.glob(pat)):
        print(f"\n[4] FOUND {sp.name} ({sp.stat().st_size/1024:.1f} KB) — key functions:")
        for i, ln in enumerate(sp.read_text(encoding="utf-8-sig").splitlines(), 1):
            if ln.strip().startswith(("def ", "class ")):
                print(f"    L{i:03d}: {ln.strip()}")
print("=" * 100)
