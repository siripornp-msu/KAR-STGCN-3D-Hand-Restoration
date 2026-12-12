# -*- coding: utf-8 -*-
import os
import sys
import json
import inspect
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")

# 1. Check and fix top-level relative-path FileNotFoundError in local V6 copy (or chdir guard)
r6b_v6 = V6_ROOT / "step_r6b_fix_stateful_latency_and_paired_lmm.py"
r6b_v5 = V5_ROOT / "step_r6b_fix_stateful_latency_and_paired_lmm.py"
if not r6b_v6.exists() and r6b_v5.exists():
    txt_r6 = r6b_v5.read_text(encoding="utf-8-sig")
    # Guard any top-level file open outside functions/classes
    lines_out = []
    in_main = False
    for ln in txt_r6.splitlines():
        if not ln.startswith((" ", "\t", "import ", "from ", "def ", "class ", "#", "@", '"""', "'''")) and ("open(" in ln or "read_text(" in ln or "json.loads(" in ln):
            if not in_main:
                lines_out.append("if False:  # Guarded legacy V3 summary read for standalone import hygiene")
                in_main = True
        if in_main and ln.startswith(("def ", "class ", "if __name__")):
            in_main = False
        lines_out.append(("    " + ln) if in_main and not ln.startswith("if False:") else ln)
    r6b_v6.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print("[HYGIENE FIX] Created standalone-safe step_r6b_fix_stateful_latency_and_paired_lmm.py in V6_ROOT")

# Temporarily chdir to V5_ROOT during import just in case other modules resolve relative paths
orig_cwd = os.getcwd()
os.chdir(str(V5_ROOT))
for p in [str(V6_ROOT), str(V5_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import kar_stgcn_v4_refactored as kmod
os.chdir(orig_cwd)

print("=" * 100)
print(" V7 STEP 2A: EXACT 489,365-PARAM ARCHITECTURE & STEP-3 5-SEED TRAINING CONFIG AUDIT")
print("=" * 100)

# 2. List all classes & functions in kar_stgcn_v4_refactored
cls_list = [n for n, o in inspect.getmembers(kmod, inspect.isclass) if o.__module__ == kmod.__name__]
fn_list = [n for n, o in inspect.getmembers(kmod, inspect.isfunction) if o.__module__ == kmod.__name__]
print("Classes  :", cls_list)
print("Functions:", fn_list)

# 3. Instantiate KARSTGCN and all Fair Baselines to audit EXACT parameter counts!
print("\n[EXACT PARAMETER AUDIT FROM ACTUAL CODE]:")
for cname in cls_list:
    cobj = getattr(kmod, cname)
    try:
        sig = inspect.signature(cobj.__init__)
        kwargs = {}
        if "num_classes" in sig.parameters:
            kwargs["num_classes"] = 14
        inst = cobj(**kwargs)
        if hasattr(inst, "parameters"):
            tot = sum(p.numel() for p in inst.parameters())
            trainable = sum(p.numel() for p in inst.parameters() if p.requires_grad)
            sub_counts = {}
            for k_n, p in inst.named_parameters():
                prefix = k_n.split(".")[0]
                sub_counts[prefix] = sub_counts.get(prefix, 0) + p.numel()
            print(f"  * {cname:28s} | Total={tot:9,d} | Trainable={trainable:9,d} | Breakdown={sub_counts}")
    except Exception as e:
        print(f"  - {cname:28s} | (requires args: {sig})")

# 4. Print exact source code of KARSTGCN (and CoupledKARSTGCN if present) to inspect every equation & edge case
for target_cls in ["KARSTGCN", "CoupledKARSTGCN", "KARBlock", "DilatedTemporalBridge"]:
    if hasattr(kmod, target_cls):
        print(f"\n--- SOURCE OF {target_cls} ---")
        print(inspect.getsource(getattr(kmod, target_cls)))

# 5. Inspect step3_5seed_per_run_ckpt.jsonl & step3 training script in V5_ROOT
ckpt3 = V5_ROOT / "results_reviewer_revision_v5" / "step3_5seed_per_run_ckpt.jsonl"
if ckpt3.exists():
    lines3 = ckpt3.read_text(encoding="utf-8").splitlines()
    print(f"\n[STEP-3 5-SEED CHECKPOINT] {len(lines3)} runs logged. Sample 3 records:")
    for sample_ln in [lines3[0], lines3[len(lines3)//2], lines3[-1]]:
        print(" ", json.loads(sample_ln))

step3_scripts = sorted(V5_ROOT.glob("*step3*.py"))
print("\n[STEP-3 SCRIPTS IN V5_ROOT]:", [s.name for s in step3_scripts])
if step3_scripts:
    s3_txt = step3_scripts[0].read_text(encoding="utf-8-sig").splitlines()
    print(f"--- HEADER / LOSS / HYPERPARAMS OF {step3_scripts[0].name} (first 95 lines) ---")
    for idx, ln in enumerate(s3_txt[:95], 1):
        print(f"L{idx:03d}: {ln}")
print("=" * 100)
