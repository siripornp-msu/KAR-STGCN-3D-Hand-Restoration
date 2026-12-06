#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path

bundle = json.loads(Path("results_real_execution_v21/master_verified_jvci_bundle.json").read_text(encoding="utf-8"))
hw = json.loads(Path("results_real_execution_v21/real_hardware_summary.json").read_text(encoding="utf-8"))
tex = Path("manuscript/KAR_STGCN_JVCI_Elsevier_Final.tex").read_text(encoding="utf-8")

checks = []
for r in bundle["table7_stats"]:
    checks.append((f"{r['Dataset']} {r['Regime']} KAR MPJPE_miss", f"{r['KAR_MPJPE_miss']:.2f}"))
    checks.append((f"{r['Dataset']} {r['Regime']} CTR MPJPE_miss", f"{r['CTR_MPJPE_miss']:.2f}"))
    checks.append((f"{r['Dataset']} {r['Regime']} Diff Mean", f"{r['Diff_Mean']:.2f}"))
checks.append(("RTX 2050 Tier-1 Fwd p50 ms", f"{hw['tier1_fwd_ms']['p50']:.2f}"))
checks.append(("RTX 2050 Tier-2 Stream p50 ms", f"{hw['tier2_stream_ms']['p50']:.2f}"))
checks.append(("Corrected Gil-Martin DOI", "10.1038/s41597-024-03968-9"))
checks.append(("Corrected Nguyen KSE DOI", "10.1109/KSE59128.2023.10299418"))
checks.append(("Corrected Xu ICIT DOI", "10.1109/ICIT58233.2024.10540720"))

print("=" * 85)
print("KAR-STGCN v2.1.0 — REAL-DATA MANUSCRIPT SYNCHRONIZATION AUDIT")
print("=" * 85)
for label, needle in checks:
    assert needle in tex, f"[MISMATCH] {label}: '{needle}' not found in .tex!"
    print(f"  [PASS] {label:<44} -> Verified '{needle}' in .tex")
assert "Submitted to" not in tex, "Preprint banner still present!"
print("  [PASS] Preprint 'Submitted to' header removed cleanly")
print("=" * 85)
print(f"ALL {len(checks)+1} AUDIT CHECKS PASSED WITH ZERO DISCREPANCIES!")
print("=" * 85)

zenodo_meta = {
    "title": "KAR-STGCN & KAR-Bench Studio v2.1.0: 3D Hand Skeletal Restoration and Gesture Recognition under Optical Tracking Dropouts",
    "upload_type": "software",
    "version": "2.1.0",
    "creators": [{"name": "Noiumkar, Siriporn", "affiliation": "Mahasarakham University, Thailand", "orcid": "0009-0006-8444-7177"}],
    "license": "MIT"
}
Path(".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2), encoding="utf-8")
Path("CITATION.cff").write_text(
    "cff-version: 1.2.0\ntitle: \"KAR-STGCN: 3D Hand Skeletal Restoration\"\nversion: 2.1.0\nauthors:\n  - family-names: \"Noiumkar\"\n    given-names: \"Siriporn\"\n    orcid: \"https://orcid.org/0009-0006-8444-7177\"\nrepository-code: \"https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration\"\nlicense: MIT\n",
    encoding="utf-8"
)
print("[READY] Generated .zenodo.json and CITATION.cff for GitHub Release v2.1.0!")
