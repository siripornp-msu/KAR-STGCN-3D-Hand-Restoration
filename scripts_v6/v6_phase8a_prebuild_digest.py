import re
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_reviewer_revision_v6"
PKG_DIR = ROOT / "JVCIR_Submission_Package_v6"

print("=" * 96)
print(" V6 PHASE 8A: PRE-BUILD DIGEST (INSPECTING EXISTING .TEX STRUCTURE & PHASE 2B/4B/5 ARTIFACTS)")
print("=" * 96)

print(f"\n[1] LATEX COMPILER CHECK: pdflatex = {shutil.which('pdflatex')} | bibtex = {shutil.which('bibtex')}")

print("\n[2] PHASE 5 SO(3) GIMBAL-LOCK PATCH VERIFICATION:")
p5_m = RES_DIR / "v6_phase5_manifest.json"
if p5_m.exists():
    print(p5_m.read_text(encoding="utf-8"))

print("\n[3] PHASE 2B NON-CIRCULAR .BVH RETARGETING TABLE (v6_table8_noncircular_bvh_retargeting.csv):")
t8_p = RES_DIR / "v6_table8_noncircular_bvh_retargeting.csv"
if t8_p.exists():
    with open(t8_p, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("  Columns:", list(rows[0].keys()) if rows else "EMPTY")
    for r in rows[:18]:
        print("  ", dict(r))
    if len(rows) > 18:
        print(f"   ... (+{len(rows)-18} more rows, total={len(rows)})")

print("\n[4] PHASE 4B GATE DETECTION ROC-AUC / PRECISION / RECALL:")
p4b_p = RES_DIR / "v6_phase4b_gate_detection_auc_vs_learned.csv"
if p4b_p.exists():
    with open(p4b_p, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            print("  ", dict(r))

print("\n[5] EXISTING FILES IN JVCIR_Submission_Package_v6:")
for f in sorted(PKG_DIR.rglob("*")):
    if f.is_file():
        print(f"  - {f.relative_to(PKG_DIR)} ({f.stat().st_size/1024:.1f} KB)")

tex_files = list(PKG_DIR.glob("*.tex")) + list(ROOT.glob("*.tex"))
for tf in tex_files:
    txt = tf.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()
    secs = [l.strip() for l in lines if l.strip().startswith(("\\section", "\\subsection"))]
    tabs = re.findall(r"\\label\{(tab:[^\}]+)\}", txt)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^\}]+)\}", txt)
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", txt, re.S)
    abs_wc = len(re.findall(r"\b\w+\b", re.sub(r"\\[a-zA-Z]+\*?(\{[^\}]*\})?", " ", abs_m.group(1)))) if abs_m else 0
    print(f"\n[6] TEX AUDIT: {tf.relative_to(ROOT)} | {len(lines)} lines | Abstract ~{abs_wc} words")
    print("  Sections :", secs)
    print("  Tables   :", tabs)
    print("  Figures  :", figs)
print("=" * 96)
