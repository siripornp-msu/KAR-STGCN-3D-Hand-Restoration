# -*- coding: utf-8 -*-
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V5_DIR = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
BAK_V6 = ROOT / "baseline_v5_snapshot" / "KAR_STGCN_JVCIR_Revised_v6_pre_phase8_backup.tex"
CUR_V6 = ROOT / "JVCIR_Submission_Package_v6" / "KAR_STGCN_JVCIR_Revised_v6.tex"

# ค้นหาไฟล์ .tex ฉบับเต็มใน V5 ด้วย (เผื่อมีไฟล์ที่ยาวกว่า 653 บรรทัด เช่น 840+ บรรทัด)
v5_tex_candidates = sorted(V5_DIR.glob("*.tex"), key=lambda p: p.stat().st_size, reverse=True) if V5_DIR.exists() else []

def analyze_tex(path: Path):
    txt = path.read_text(encoding="utf-8-sig", errors="ignore")
    lines = txt.splitlines()
    secs = re.findall(r"\\((?:sub)*section\*?\{[^\}]+\})", txt)
    eq_labels = re.findall(r"\\begin\{(equation|align|aligned|gather)", txt)
    algos = re.findall(r"(Algorithm\s+1|\\begin\{algorithm)", txt)
    tab_caps = re.findall(r"\\caption\{([^\n\}]+)\}\s*\\label\{(tab:[^\}]+)\}", txt)
    if not tab_caps:
        tab_labels = re.findall(r"\\label\{(tab:[^\}]+)\}", txt)
    else:
        tab_labels = [ f"{lbl}: {cap[:65]}" for cap, lbl in tab_caps ]
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^\}]+)\}", txt)
    bibs = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^\}]+)\}", txt)
    words = len(re.findall(r"\b[A-Za-z]{2,}\b", re.sub(r"\\[a-zA-Z]+", " ", txt)))
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "lines": len(lines),
        "prose_words_approx": words,
        "sections": secs,
        "equation_envs": len(eq_labels),
        "algo_mentions": len(algos),
        "tables": tab_labels,
        "figures": figs,
        "bib_count": len(bibs),
        "bib_keys": bibs,
        "raw": txt,
    }

print("=" * 100)
print(" FORENSIC COMPARISON: PREVIOUS FULL MANUSCRIPT(S) vs CURRENT V6 MANUSCRIPT")
print("=" * 100)

cur_info = analyze_tex(CUR_V6)
bak_info = analyze_tex(BAK_V6) if BAK_V6.exists() else None

print(f"[CURRENT V6 ] {CUR_V6.name:45s} | {cur_info['lines']:4d} lines | {cur_info['bytes']/1024:6.1f} KB | ~{cur_info['prose_words_approx']} words | Eqs={cur_info['equation_envs']} | Tabs={len(cur_info['tables'])} | Figs={len(cur_info['figures'])} | Bibs={cur_info['bib_count']}")
if bak_info:
    print(f"[BACKUP V6  ] {BAK_V6.name:45s} | {bak_info['lines']:4d} lines | {bak_info['bytes']/1024:6.1f} KB | ~{bak_info['prose_words_approx']} words | Eqs={bak_info['equation_envs']} | Tabs={len(bak_info['tables'])} | Figs={len(bak_info['figures'])} | Bibs={bak_info['bib_count']}")

for vp in v5_tex_candidates[:4]:
    vi = analyze_tex(vp)
    print(f"[V5 ARCHIVE ] {vp.name:45s} | {vi['lines']:4d} lines | {vi['bytes']/1024:6.1f} KB | ~{vi['prose_words_approx']} words | Eqs={vi['equation_envs']} | Tabs={len(vi['tables'])} | Figs={len(vi['figures'])} | Bibs={vi['bib_count']}")

if bak_info:
    print("\n--- [1] SECTIONS IN BACKUP THAT ARE MISSING OR RENAMED IN CURRENT V6 ---")
    cur_sec_set = set(cur_info["sections"])
    for s in bak_info["sections"]:
        if s not in cur_sec_set:
            print(f"  [MISSING/CHANGED SECTION] \\{s}")

    print("\n--- [2] TABLES IN BACKUP vs CURRENT V6 ---")
    bak_tabs = re.findall(r"\\label\{(tab:[^\}]+)\}", bak_info["raw"])
    cur_tabs = re.findall(r"\\label\{(tab:[^\}]+)\}", cur_info["raw"])
    print(f"  Backup Tables ({len(bak_tabs)}) : {bak_tabs}")
    print(f"  Current Tables ({len(cur_tabs)}): {cur_tabs}")
    print(f"  -> Dropped Table Labels : {[t for t in bak_tabs if t not in cur_tabs]}")

    print("\n--- [3] FIGURES IN BACKUP vs CURRENT V6 ---")
    print(f"  Backup Figures ({len(bak_info['figures'])}) : {bak_info['figures']}")
    print(f"  Current Figures ({len(cur_info['figures'])}): {cur_info['figures']}")

    print("\n--- [4] EQUATION LABELS & ALGORITHMS IN BACKUP vs CURRENT V6 ---")
    bak_eqs = re.findall(r"\\label\{(eq:[^\}]+)\}", bak_info["raw"])
    cur_eqs = re.findall(r"\\label\{(eq:[^\}]+)\}", cur_info["raw"])
    print(f"  Backup Eq Labels ({len(bak_eqs)}) : {bak_eqs}")
    print(f"  Current Eq Labels ({len(cur_eqs)}): {cur_eqs}")
    print(f"  -> Dropped Eq Labels : {[e for e in bak_eqs if e not in cur_eqs]}")

    print("\n--- [5] BIBLIOGRAPHY &UNCITED REFERENCES CHECK ---")
    cited_in_cur = set()
    for m in re.findall(r"\\cite\{([^\}]+)\}", cur_info["raw"]):
        for k in m.split(","):
            cited_in_cur.add(k.strip())
    uncited = [b for b in cur_info["bib_keys"] if b not in cited_in_cur]
    print(f"  Total \\bibitem in Current V6: {len(cur_info['bib_keys'])} | Actually \\cite{{}}d in body: {len(cited_in_cur)} | UNCITED \\bibitem: {len(uncited)}")
    if uncited:
        print(f"  -> Uncited keys (never cited in body_tex!): {uncited}")

    # Check specific Reviewer #1 / Phase 8.1 bibliography items (Bregler, Perepelkina, ML2HP Hz)
    print("\n--- [6] PHASE 8.1 SPECIFIC BIBLIOGRAPHY & TEXT CHECKS ---")
    for kw in ["bregler", "perepelkina", "ml2hp", "gilmartin", "120 Hz", "60 Hz", "v4_refactored", "v5_verified"]:
        cnt_b = len(re.findall(kw, bak_info["raw"], re.I))
        cnt_c = len(re.findall(kw, cur_info["raw"], re.I))
        print(f"  Keyword '{kw:15s}' -> Backup: {cnt_b:2d} hits | Current V6: {cnt_c:2d} hits")

print("=" * 100)
