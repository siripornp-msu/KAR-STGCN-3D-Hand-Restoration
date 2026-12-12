# -*- coding: utf-8 -*-
r"""
DEEP COMPLETENESS, PAGE-BY-PAGE LAYOUT, FLOAT-BEFORE-CONCLUSION & VERSION-DIFF AUDIT
Compares Current Manuscript vs. Previous V6-Base & V5-Final across Figures, Data, Tables, Formatting & Order.
"""
import re
import shutil
import zipfile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_V6 = ROOT / "JVCIR_Submission_Package_v6"
BAK_TEX = ROOT / "baseline_v5_snapshot" / "KAR_STGCN_JVCIR_Revised_v6_pre_phase8_backup.tex"
V5_TEX = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts\JVCIR_Submission_Package_v5\KAR_STGCN_JVCIR_Revised_v5.tex")
CUR_TEX = PKG_V6 / "KAR_STGCN_JVCIR_Revised_v6.tex"

print("=" * 106)
print(" DEEP COMPLETENESS & PAGE-BY-PAGE LAYOUT COMPARISON (CURRENT vs. PREVIOUS VERSIONS)")
print("=" * 106)

# 1. Compile current manuscript keeping .aux and .log in a temp inspection pass (then clean up)
pdflatex = shutil.which("pdflatex") or r"C:\Users\ACER\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.EXE"
for _ in range(2):
    subprocess.run([pdflatex, "-interaction=nonstopmode", CUR_TEX.name], cwd=str(PKG_V6), capture_output=True, text=True)

aux_p = CUR_TEX.with_suffix(".aux")
log_p = CUR_TEX.with_suffix(".log")
aux_txt = aux_p.read_text(encoding="utf-8", errors="ignore")
log_txt = log_p.read_text(encoding="utf-8", errors="ignore")

# 2. Structural Comparison: Current vs Previous Backup (V6-base) vs V5
def extract_structure(tex_path: Path) -> dict:
    if not tex_path.exists():
        return {"exists": False}
    t = tex_path.read_text(encoding="utf-8-sig")
    secs = re.findall(r"\\(section|subsection)\*?\{([^\}]+)\}", t)
    decls = re.findall(r"\\DeclHeading\{([^\}]+)\}", t)
    eq_lbls = re.findall(r"\\label\{(eq:[^\}]+)\}", t)
    tab_lbls = re.findall(r"\\label\{(tab:[^\}]+)\}", t)
    fig_lbls = re.findall(r"\\label\{(fig:[^\}]+)\}", t)
    figs_inc = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^\}]+)\}", t)
    bibs = re.findall(r"\\bibitem\{([^\}]+)\}", t)
    has_algo1 = "Algorithm 1" in t
    has_kw = "Keywords" in t
    has_github = "github.com/siripornp-msu" in t
    return {
        "exists": True, "lines": len(t.splitlines()), "secs": secs, "decls": decls,
        "eqs": eq_lbls, "tabs": tab_lbls, "figs": fig_lbls, "figs_inc": figs_inc,
        "bibs": bibs, "algo1": has_algo1, "kw": has_kw, "github": has_github, "raw": t,
    }

st_cur = extract_structure(CUR_TEX)
st_bak = extract_structure(BAK_TEX)
st_v5 = extract_structure(V5_TEX)

print("\n[1] STRUCTURAL PARITY TABLE (V5 -> PREVIOUS V6 -> CURRENT REVISED):")
for metric, k_fn in [
    ("Total .tex Lines",          lambda d: d["lines"]),
    ("Numbered Sections/Subsecs", lambda d: len(d["secs"])),
    ("Declaration Headings",      lambda d: len(d["decls"])),
    ("Labeled Equations (14)",    lambda d: len(d["eqs"])),
    ("Tables (10)",               lambda d: len(d["tabs"])),
    ("Figures (5)",               lambda d: len(d["figs"])),
    ("Bibliography Items",        lambda d: len(d["bibs"])),
    ("Algorithm 1 Box Present",   lambda d: d["algo1"]),
    ("Keywords Block Present",    lambda d: d["kw"]),
    ("Public GitHub URL Present", lambda d: d["github"]),
]:
    v5_v = k_fn(st_v5) if st_v5["exists"] else "N/A"
    bk_v = k_fn(st_bak) if st_bak["exists"] else "N/A"
    cu_v = k_fn(st_cur)
    print(f"  - {metric:28s} | V5={str(v5_v):8s} | Prev_V6={str(bk_v):8s} | Current={str(cu_v):8s}")

print("\n  Declaration Headings in Current:", st_cur["decls"])
print("  Equation Labels in Current     :", st_cur["eqs"])
if st_bak["exists"]:
    missing_eqs = [e for e in st_bak["eqs"] if e not in st_cur["eqs"]]
    missing_tabs = [tb for tb in st_bak["tabs"] if tb not in st_cur["tabs"]]
    missing_figs = [fg for fg in st_bak["figs"] if fg not in st_cur["figs"]]
    print(f"  Missing vs Prev_V6             : Equations={missing_eqs} | Tables={missing_tabs} | Figures={missing_figs}")

# 3. Parse .AUX for Exact Page Numbers of Every Section, Figure, and Table!
newlabels = {}
for m in re.finditer(r"\\newlabel\{([^\}]+)\}\{\{([^\}]*)\}\{(\d+)\}", aux_txt):
    newlabels[m.group(1)] = (m.group(2), int(m.group(3)))

toc_entries = []
for m in re.finditer(r"\\@writefile\{toc\}\{\\contentsline \{(section|subsection)\}\{\\numberline \{([^\}]+)\}(.*?)\}\{(\d+)\}", aux_txt):
    lvl, num, title, pg = m.group(1), m.group(2), m.group(3), int(m.group(4))
    clean_t = re.sub(r"\\[a-zA-Z]+\s*", "", title).replace("{", "").replace("}", "").strip()
    toc_entries.append((lvl, num, clean_t, pg))

print("\n[2] COMPLETE SECTION & PAGE HIERARCHY FROM COMPILED .AUX:")
conc_pg = -1
for lvl, num, clean_t, pg in toc_entries:
    indent = "  " if lvl == "section" else "      "
    print(f"  {indent}Sec. {num:4s} (p.{pg:2d}): {clean_t[:72]}")
    if "Conclusion" in clean_t:
        conc_pg = pg

print("\n[3] FIGURE & TABLE PAGE POSITIONS + FIRST-CITATION ORDER CHECK:")
raw_body = st_cur["raw"]
fig_pages = []
for fl in st_cur["figs"]:
    num_s, pg_i = newlabels.get(fl, ("?", -1))
    first_ref_pos = raw_body.find(f"\\ref{{{fl}}}")
    inc_idx = st_cur["figs"].index(fl)
    inc_file = st_cur["figs_inc"][inc_idx] if inc_idx < len(st_cur["figs_inc"]) else "?"
    f_kb = round((PKG_V6 / inc_file).stat().st_size / 1024, 1) if (PKG_V6 / inc_file).exists() else 0.0
    fig_pages.append((int(num_s) if num_s.isdigit() else 99, fl, pg_i, first_ref_pos, inc_file, f_kb))

for fnum, fl, pg_i, rpos, inc_f, fkb in fig_pages:
    after_conc = " [!! AFTER CONCLUSION !!]" if (conc_pg > 0 and pg_i > conc_pg) else " [OK <= Conclusion]"
    print(f"  Fig.{fnum:2d} ({fl:18s}) -> Page {pg_i:2d}{after_conc:24s} | FirstRefChar={rpos:6d} | File={inc_f} ({fkb} KB)")

tab_pages = []
for tl in st_cur["tabs"]:
    num_s, pg_i = newlabels.get(tl, ("?", -1))
    first_ref_pos = raw_body.find(f"\\ref{{{tl}}}")
    tab_pages.append((int(num_s) if num_s.isdigit() else 99, tl, pg_i, first_ref_pos))

print("")
for tnum, tl, pg_i, rpos in tab_pages:
    after_conc = " [!! AFTER CONCLUSION !!]" if (conc_pg > 0 and pg_i > conc_pg) else " [OK <= Conclusion]"
    print(f"  Tab.{tnum:2d} ({tl:20s}) -> Page {pg_i:2d}{after_conc:24s} | FirstRefChar={rpos:6d}")

# Check monotonic page order & monotonic first-citation order
fig_pg_list = [x[2] for x in fig_pages]
tab_pg_list = [x[2] for x in tab_pages]
fig_ref_list = [x[3] for x in fig_pages]
tab_ref_list = [x[3] for x in tab_pages]

print("\n[4] LAYOUT & TYPOGRAPHY QUALITY DIAGNOSTICS (.LOG):")
all_over_h = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9]+\.[0-9]+)pt too wide\)", log_txt)]
all_under_v = re.findall(r"Underfull \\vbox \(badness (\d+)\)", log_txt)
float_too_large = re.findall(r"Float too large for page by ([0-9]+\.[0-9]+)pt", log_txt)
pg_total_m = re.search(r"Output written on .*?\((\d+) page", log_txt)
tot_pages = int(pg_total_m.group(1)) if pg_total_m else 0

print(f"  - Total Compiled Pages          : {tot_pages} pages (Conclusion on Page {conc_pg})")
print(f"  - Monotonic Figure Page Order   : {fig_pg_list} -> {'PASS' if fig_pg_list == sorted(fig_pg_list) else 'OUT-OF-ORDER!'}")
print(f"  - Monotonic Table Page Order    : {tab_pg_list} -> {'PASS' if tab_pg_list == sorted(tab_pg_list) else 'OUT-OF-ORDER!'}")
print(f"  - Monotonic Fig Citation Order  : {fig_ref_list == sorted(fig_ref_list)} ({fig_ref_list})")
print(f"  - Monotonic Tab Citation Order  : {tab_ref_list == sorted(tab_ref_list)} ({tab_ref_list})")
print(f"  - Max Fig/Tab Page vs Conclusion: MaxFig=p.{max(fig_pg_list)}, MaxTab=p.{max(tab_pg_list)} vs Conclusion=p.{conc_pg}")
print(f"  - Overfull \\hbox (any > 0pt)    : {len(all_over_h)} occurrences {all_over_h[:8]}")
print(f"  - Underfull \\vbox warnings      : {len(all_under_v)} occurrences (badness={all_under_v[:8]})")
print(f"  - Float Too Large warnings      : {len(float_too_large)} occurrences {float_too_large}")

# Page-by-page float occupancy map
print("\n[5] PAGE-BY-PAGE CONTINUITY MAP (PAGES 1 TO " + str(tot_pages) + "):")
for p_i in range(1, tot_pages + 1):
    fl_here = [f"Fig.{fn}" for fn, _, pg, _, _, _ in fig_pages if pg == p_i] + [f"Tab.{tn}" for tn, _, pg, _ in tab_pages if pg == p_i]
    sc_here = [f"Sec.{num}" for _, num, _, pg in toc_entries if pg == p_i]
    print(f"  Page {p_i:2d}: Floats={str(fl_here):32s} | Sections={sc_here}")

# 6. Submission Package File Inventory & Naming Consistency Check
print("\n[6] SUBMISSION PACKAGE & OVERLEAF ZIP FILE ORDER / NAMING INVENTORY:")
for f in sorted(PKG_V6.rglob("*")):
    if f.is_file() and f.suffix not in {".aux", ".log", ".out"}:
        print(f"  - [PKG] {f.relative_to(PKG_V6).as_posix():58s} ({f.stat().st_size/1024:7.1f} KB)")

ovl_zip = ROOT / "Overleaf_KAR_STGCN_JVCIR_Clean_Project.zip"
if ovl_zip.exists():
    with zipfile.ZipFile(ovl_zip, "r") as zf:
        print("  - [OVERLEAF ZIP CONTENTS]:", zf.namelist())

# Clean temporary .aux / .log / .out
for ext in [".aux", ".log", ".out"]:
    tp = CUR_TEX.with_suffix(ext)
    if tp.exists():
        tp.unlink()
print("=" * 106)
