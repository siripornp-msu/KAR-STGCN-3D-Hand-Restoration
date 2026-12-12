# -*- coding: utf-8 -*-
import os, sys, inspect
from pathlib import Path

V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
orig_cwd = os.getcwd()
os.chdir(str(V5_ROOT))
sys.path.insert(0, str(V5_ROOT))
import kar_stgcn_v4_refactored as kmod
os.chdir(orig_cwd)

print("=== [1] SOURCE OF TrueCachedO1StreamKARSTGCN ===")
print(inspect.getsource(kmod.TrueCachedO1StreamKARSTGCN))

p5 = V5_ROOT / "patch_and_finish_step5.py"
if p5.exists():
    print("\n=== [2] SOURCE OF patch_and_finish_step5.py ===")
    print(p5.read_text(encoding="utf-8-sig"))
