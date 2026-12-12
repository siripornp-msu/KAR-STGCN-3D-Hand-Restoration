# -*- coding: utf-8 -*-
from pathlib import Path

V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")

print("=== [A] PURE GEOMETRIC SHADOW & GATE IN step4_duallmc2_selective_shadow_5seed.py (Lines 1..188) ===")
s4 = (V5_ROOT / "step4_duallmc2_selective_shadow_5seed.py").read_text(encoding="utf-8-sig").splitlines()
for i, ln in enumerate(s4[:188], 1):
    print(f"L{i:03d}: {ln}")

print("\n=== [B] .BVH FK/IK METROLOGY FUNCTIONS IN v5_verified_metrics.py (Lines 1..165) ===")
v5m = (V5_ROOT / "v5_verified_metrics.py").read_text(encoding="utf-8-sig").splitlines()
for i, ln in enumerate(v5m[:165], 1):
    print(f"L{i:03d}: {ln}")
