# -*- coding: utf-8 -*-
import sys
import csv
import json
import inspect
from pathlib import Path
import numpy as np

V6_ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")

for p in [str(V6_ROOT), str(V5_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

print("=" * 100)
print(" V7 STEP 1: READ-ONLY FORENSIC INVENTORY & ROOT-CAUSE VERIFICATION")
print("=" * 100)

# 1. Inspect canonical KAR-STGCN class & exact parameter breakdown from kar_stgcn_v4_refactored.py
print("\n[1] CANONICAL MODEL INSPECTION (kar_stgcn_v4_refactored.py):")
try:
    import kar_stgcn_v4_refactored as kmod
    classes = [name for name, obj in inspect.getmembers(kmod, inspect.isclass) if obj.__module__ == kmod.__name__]
    print("  Defined classes:", classes)
    for cname in classes:
        cls_obj = getattr(kmod, cname)
        sig = inspect.signature(cls_obj.__init__)
        print(f"  - {cname}.__init__{sig}")
    # Instantiate default KAR-STGCN if available
    for cand in ["KAR_STGCN", "KARSTGCN", "FairKARSTGCN"]:
        if hasattr(kmod, cand):
            m = getattr(kmod, cand)()
            tot_p = sum(p.numel() for p in m.parameters())
            by_mod = {}
            for name, p in m.named_parameters():
                top = name.split(".")[0]
                by_mod[top] = by_mod.get(top, 0) + p.numel()
            print(f"  -> Instantiated {cand}() | Total Params = {tot_p:,}")
            print(f"  -> Module breakdown: {by_mod}")
            src_lines = inspect.getsource(getattr(kmod, cand)).splitlines()
            for ln in src_lines:
                if any(k in ln for k in ["alpha", "vis", "TConv", "bridge", "blocks"]):
                    print("     code:", ln.strip()[:110])
            break
except Exception as e:
    print("  ! Import inspection note:", repr(e))

# 2. Inventory all cached .npz / .pt / .pth / .jsonl files across V6 and V5 workspaces
print("\n[2] AVAILABLE DATA & PREDICTION CACHES (.npz / .pt / .jsonl):")
for lbl, base in [("V6_DIR", V6_ROOT), ("V5_DIR", V5_ROOT)]:
    if not base.exists():
        continue
    found = sorted(
        [f for f in base.rglob("*") if f.is_file() and f.suffix.lower() in {".npz", ".pt", ".pth", ".jsonl"}],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    print(f"  [{lbl}] {len(found)} cache/checkpoint files found:")
    for f in found[:20]:
        sz_mb = f.stat().st_size / (1024 * 1024)
        extra = ""
        if f.suffix.lower() == ".npz":
            try:
                with np.load(f, allow_pickle=True) as z:
                    ks = list(z.files)
                    sh0 = z[ks[0]].shape if ks else ()
                    extra = f" | keys({len(ks)})={ks[:6]} | first_shape={sh0}"
            except Exception:
                pass
        print(f"    - {f.relative_to(base)} ({sz_mb:6.2f} MB){extra}")

# 3. Verify Root-Cause #3 & #4: Mask Bug (>1.0 mm jitter contamination vs True Dropout Mask) in OOF caches
print("\n[3] MASK BUG PROOF ON SHREC17_L3_oof.npz & LMDHG_L4_oof.npz:")
oof_dir = V5_ROOT / "results_reviewer_revision_v5" / "step5_oof_cache"
for fn in ["SHREC17_L2_oof.npz", "SHREC17_L3_oof.npz", "SHREC17_L4_oof.npz", "DHG1428_L4_oof.npz", "LMDHG_L4_oof.npz"]:
    fp = oof_dir / fn
    if not fp.exists():
        continue
    with np.load(fp, allow_pickle=True) as z:
        keys = list(z.files)
        gt = z["Clean_GT"]
        raw = z["Raw_Corrupted"]
        diff_raw = np.linalg.norm(raw - gt, axis=-1)  # (N, T, 21)
        # Check distribution of raw vs gt differences to identify exact missing mask vs visible joints!
        pct_gt0 = 100.0 * np.mean(diff_raw > 1e-4)
        pct_gt1 = 100.0 * np.mean(diff_raw > 1.0)
        pct_zero_raw = 100.0 * np.mean(np.linalg.norm(raw, axis=-1) < 1e-3)
        # In KAR-STGCN / Fair benchmarks with alpha_vis=0 or exact visible identity, check ||KAR_SysA - raw|| or ||1-Euro - raw|| or exact mask key!
        mask_keys = [k for k in keys if "mask" in k.lower() or "vis" in k.lower() or "v" == k.lower()]
        # Check where RTS_Offline differs from Raw_Corrupted! Because RTS Carrier keeps visible joints or check PCHIP_Offline!
        # Wait: PCHIP_Offline interpolates ONLY missing joints (v=0) and keeps visible joints EXACTLY equal to Raw_Corrupted!
        pchip_mask_pct = -1.0
        if "PCHIP_Offline" in z:
            pchip_diff = np.linalg.norm(z["PCHIP_Offline"] - raw, axis=-1)
            exact_miss = pchip_diff > 1e-4
            pchip_mask_pct = 100.0 * np.mean(exact_miss)
            kar_b = np.linalg.norm(z["KAR_SysB"] - gt, axis=-1)
            ctr_b = np.linalg.norm(z["Causal_CTR"] - gt, axis=-1)
            blk_b = np.linalg.norm(z["Causal_BlockGCN"] - gt, axis=-1)
            print(
                f"  {fn:20s} | keys_with_mask={mask_keys} | diff>1mm={pct_gt1:5.1f}% | raw==0={pct_zero_raw:5.1f}% | PCHIP_exact_miss={pchip_mask_pct:5.1f}%"
            )
            if np.any(exact_miss):
                print(
                    f"     -> Using EXACT PCHIP missing mask: KAR_SysB={kar_b[exact_miss].mean():.2f} mm | "
                    f"Causal_CTR={ctr_b[exact_miss].mean():.2f} mm (Delta={kar_b[exact_miss].mean()-ctr_b[exact_miss].mean():+.2f}) | "
                    f"Causal_Blk={blk_b[exact_miss].mean():.2f} mm (Delta={kar_b[exact_miss].mean()-blk_b[exact_miss].mean():+.2f})"
                )
            print(
                f"     -> Using BUGGY >1.0mm mask (V6)  : KAR_SysB={kar_b[diff_raw>1.0].mean():.2f} mm | "
                f"Causal_CTR={ctr_b[diff_raw>1.0].mean():.2f} mm (Delta={kar_b[diff_raw>1.0].mean()-ctr_b[diff_raw>1.0].mean():+.2f})"
            )

# 4. Check Table 9 Latency CSV vs Manuscript numbers
print("\n[4] LATENCY CSV CHECK (v6_phase5_o1_window_sweep_and_rig_latency.csv):")
lat_csv = V6_ROOT / "results_reviewer_revision_v6" / "v6_phase5_o1_window_sweep_and_rig_latency.csv"
if lat_csv.exists():
    with open(lat_csv, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            print(f"  {r['Execution_Mode']:38s} | W={r['Window_Size_W']:3s} | {r['Device']:18s} | Mean={r['Mean_ms']} | P99={r['P99_ms']} | Hz={r['Throughput_Hz']}")

print("=" * 100)
