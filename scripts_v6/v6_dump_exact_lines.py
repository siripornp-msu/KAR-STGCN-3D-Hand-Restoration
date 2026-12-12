# -*- coding: utf-8 -*-
from pathlib import Path

bak = Path(r"baseline_v5_snapshot\KAR_STGCN_JVCIR_Revised_v6_pre_phase8_backup.tex")
lines = bak.read_text(encoding="utf-8-sig").splitlines()

print("=== PREAMBLE & ABSTRACT (L001..L108) ===")
for i in range(0, min(108, len(lines))):
    print(f"L{i+1:03d}: {lines[i]}")

print("\n=== ABLATION TABLE & METHODOLOGY TAIL (L171..L194 & L420..L438) ===")
for i in list(range(170, 194)) + list(range(419, 438)):
    print(f"L{i+1:03d}: {lines[i]}")

print("\n=== SEC 4.2..CONCLUSION & BIBITEMS (L556..L653) ===")
for i in range(555, len(lines)):
    print(f"L{i+1:03d}: {lines[i]}")
