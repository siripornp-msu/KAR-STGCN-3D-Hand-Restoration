# -*- coding: utf-8 -*-
import re
from pathlib import Path

bak = Path(r"baseline_v5_snapshot\KAR_STGCN_JVCIR_Revised_v6_pre_phase8_backup.tex")
txt = bak.read_text(encoding="utf-8-sig")
lines = txt.splitlines()

print(f"=== FULL STRUCTURE MAP OF {bak.name} ({len(lines)} lines) ===")
for i, ln in enumerate(lines, 1):
    s = ln.strip()
    if any(k in s for k in [
        "\\begin{abstract}", "\\end{abstract}",
        "\\section", "\\subsection",
        "\\begin{table", "\\end{table", "\\caption{", "\\label{",
        "\\begin{figure", "\\end{figure", "\\includegraphics",
        "Algorithm 1", "\\SafeFitTable"
    ]):
        print(f"L{i:03d}: {s[:118]}")

print("\n=== ALL 26 BIBITEMS IN BACKUP (FOR PHASE 8.1 AUDIT) ===")
bib_sec = txt[txt.index("\\begin{thebibliography}"):]
for m in re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^\}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", bib_sec, re.S):
    k = m.group(1)
    body_b = " ".join(m.group(2).split())
    print(f"  [{k:24s}] -> {body_b[:115]}")

# Also check if all 26 bibkeys were cited in the backup itself
cited_bak = set()
for cm in re.findall(r"\\cite\{([^\}]+)\}", txt[:txt.index("\\begin{thebibliography}")]):
    for ck in cm.split(","):
        cited_bak.add(ck.strip())
uncited_bak = [m.group(1) for m in re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^\}]+)\}", bib_sec) if m.group(1) not in cited_bak]
print(f"\n[BACKUP CITATION COVERAGE]: Cited {len(cited_bak)}/26 | Uncited in backup: {uncited_bak}")
