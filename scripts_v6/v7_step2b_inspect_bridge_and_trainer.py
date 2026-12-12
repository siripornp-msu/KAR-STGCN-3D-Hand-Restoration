# -*- coding: utf-8 -*-
import os, sys, inspect
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
orig_cwd = os.getcwd()
os.chdir(str(V5_ROOT))
for p in [str(V5_ROOT), str(V6_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import kar_stgcn_core as kcore
import step_v2_fair_benchmarks_5seed_subject_cv as sv2
os.chdir(orig_cwd)

print("=== 1. MaskConditionedDilatedBridge & FusedKinematicSTGCNBlock (ACTUAL DISK SOURCE) ===")
print(inspect.getsource(kcore.MaskConditionedDilatedBridge))
print(inspect.getsource(kcore.FusedKinematicSTGCNBlock))

print("=== 2. train_v4_model & eval_v4_metrics (ACTUAL STEP-3 TRAINING FUNCTION) ===")
print(inspect.getsource(sv2.train_v4_model))
