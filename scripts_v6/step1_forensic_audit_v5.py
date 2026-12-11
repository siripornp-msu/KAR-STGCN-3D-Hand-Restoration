#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 1: READ-ONLY FORENSIC AUDIT OF CURRENT MANUSCRIPT, REFERENCES & V4 CSV LOGS
Principle: Zero Estimation / 100% Real Execution (No file modifications in Step 1)
"""
import re
import csv
import hashlib
from pathlib import Path

print("=" * 92)
print("STEP 1: JVCIR REVISION FORENSIC AUDIT (READ-ONLY)")
print("=" * 92)

cwd = Path.cwd()
print(f"[WORKSPACE] {cwd}")

# 1. Inspect target .tex files
tex_candidates = [
    cwd / "KAR_STGCN_JVCIR_Revised_v3.tex",
    cwd / "manuscript" / "KAR_STGCN_JVCI_Elsevier_Final.tex",
    cwd / "KAR_STGCN_JVCI_Elsevier_Final.tex",
]
existing_tex = [p for p in tex_candidates if p.exists()]
if not existing_tex:
    existing_tex = sorted(cwd.glob("*.tex"), key=lambda p: p.stat().st_mtime, reverse=True)

for tp in existing_tex:
    sha = hashlib.sha256(tp.read_bytes()).hexdigest()[:16]
    print(f"[TEX FOUND] {tp.relative_to(cwd)} | {tp.stat().st_size:,} bytes | SHA256: {sha}")

main_tex = existing_tex[0]
tex_text = main_tex.read_text(encoding="utf-8", errors="replace")
print(f"\n>>> AUDITING PRIMARY MANUSCRIPT: {main_tex.relative_to(cwd)} <<<")

# 2. Abstract word count & exact text inspection
abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex_text, re.S)
if abs_m:
    abs_raw = abs_m.group(1).strip()
    abs_plain = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^}]*)\}", r"\1", abs_raw)
    abs_plain = re.sub(r"\\[a-zA-Z]+", " ", abs_plain)
    abs_words = [w for w in re.split(r"\s+", abs_plain) if w]
    print(f"\n[A] ABSTRACT WORD COUNT: {len(abs_words)} words (Reviewer limit: <= 250 words)")
    print("    Abstract snippet:", " ".join(abs_words[:45]), "...")

# 3. Scan for Reviewer-flagged internal jargon & problematic claims
flagged_patterns = [
    "98.8%", "Error-Free", "Pitfall", "v4", "debugged", "bug-audited",
    "Single-Source-of-Truth", "complete empirical candor", "candor",
    "rigorous", "honest", "Journal of Visual Communication and Image Representation",
    "JVCIR", "3.810", "2.821", "103241", "103248"
]
print("\n[B] REVIEWER-FLAGGED PHRASES & NUMBERS IN MANUSCRIPT:")
for pat in flagged_patterns:
    cnt = len(re.findall(re.escape(pat), tex_text, re.IGNORECASE))
    if cnt > 0:
        print(f"    - '{pat:<56}' : {cnt:>2} occurrence(s)")

# 4. Complete Bibliography Audit (every \bibitem printed with index, key, DOI check)
print("\n[C] COMPLETE BIBLIOGRAPHY AUDIT (ALL \\bibitem ENTRIES):")
bib_m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", tex_text, re.S)
if bib_m:
    parts = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_m.group(0))
    keys, bodies = parts[1::2], parts[2::2]
    no_doi_count = 0
    for idx, (k, b) in enumerate(zip(keys, bodies), 1):
        clean_b = " ".join(b.strip().split())
        doi_m = re.search(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", clean_b, re.I)
        status = f"DOI:{doi_m.group(0)}" if doi_m else "MISSING_DOI!"
        if not doi_m:
            no_doi_count += 1
        print(f"  [{idx:02d}] key={k:<26} | {status:<34} | {clean_b[:115]}")
    print(f"  --> Total References: {len(keys)} | Missing DOIs: {no_doi_count}")
else:
    print("  [!] No inline thebibliography block found; checking .bib files:", [p.name for p in cwd.rglob("*.bib")])

# 5. Audit existing CSV result logs in results_reviewer_revision_v4
res_dir = cwd / "results_reviewer_revision_v4"
print(f"\n[D] EXISTING V4 RESULT CSV INVENTORY ({res_dir}):")
if res_dir.exists():
    for cp in sorted(res_dir.glob("*.csv")):
        sha = hashlib.sha256(cp.read_bytes()).hexdigest()[:16]
        with cp.open("r", encoding="utf-8", errors="replace") as f:
            reader = list(csv.reader(f))
        hdr = reader[0] if reader else []
        n_rows = max(0, len(reader) - 1)
        print(f"  - {cp.name:<44} | rows={n_rows:>4} | SHA256={sha} | cols={hdr[:7]}")
else:
    print("  [!] results_reviewer_revision_v4 folder not found; listing CSVs in root:")
    for cp in sorted(cwd.rglob("*.csv"))[:15]:
        print(f"  - {cp.relative_to(cwd)}")

# 6. Check existing Python scripts for v4 experiments to reuse exact data loaders & hyperparams
print("\n[E] CORE PYTHON MODULES PRESENT:")
for py_name in [
    "kar_stgcn_core.py",
    "kar_stgcn_v4_refactored.py",
    "step_v2_fair_benchmarks_5seed_subject_cv.py",
    "step_v3_dual_lmc2_bvh_metrology.py",
    "step_v4_build_honest_jvcir_and_sync.py",
]:
    pp = cwd / py_name
    if pp.exists():
        sha = hashlib.sha256(pp.read_bytes()).hexdigest()[:16]
        print(f"  - [OK] {py_name:<45} ({pp.stat().st_size:>8,} bytes | SHA256={sha})")
    else:
        matches = [m.name for m in cwd.glob("step_v*.py")]
        print(f"  - [--] {py_name:<45} (Available step_v*.py: {matches})")
        break

print("=" * 92)
print("STEP 1 AUDIT COMPLETE — PASTE OUTPUT TO PROCEED TO STEP 2")
print("=" * 92)
