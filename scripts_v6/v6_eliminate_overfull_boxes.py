# -*- coding: utf-8 -*-
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "JVCIR_Submission_Package_v6"
SYNC_PY = ROOT / "scripts_v6" / "v6_restore_full_manuscript_and_sync.py"
TEX_P = PKG_DIR / "KAR_STGCN_JVCIR_Revised_v6.tex"

# 1. Run 1 pass of pdflatex keeping .log to inspect the exact 6 Overfull > 10pt lines
pdflatex_bin = shutil.which("pdflatex") or r"C:\Users\ACER\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.EXE"
subprocess.run([pdflatex_bin, "-interaction=nonstopmode", TEX_P.name], cwd=str(PKG_DIR), capture_output=True, text=True)

log_txt = TEX_P.with_suffix(".log").read_text(encoding="utf-8", errors="ignore")
tex_lines = TEX_P.read_text(encoding="utf-8").splitlines()

print("--- INSPECTING THE 6 OVERFULL > 10PT LINES ---")
for m in re.finditer(r"Overfull \\hbox \(([0-9]+\.[0-9]+)pt too wide\) in (?:paragraph|alignment) at lines (\d+)--(\d+)", log_txt):
    pt, l1, l2 = float(m.group(1)), int(m.group(2)), int(m.group(3))
    if pt > 10.0:
        snippet = " ".join(tex_lines[max(0, l1-1):min(len(tex_lines), l2)])[:135]
        print(f"  [{pt:6.2f}pt] L{l1}--L{l2}: {snippet}")

for m in re.finditer(r"Overfull \\hbox \(([0-9]+\.[0-9]+)pt too wide\) detected at line (\d+)", log_txt):
    pt, l1 = float(m.group(1)), int(m.group(2))
    if pt > 10.0:
        snippet = tex_lines[max(0, l1-1)][:135]
        print(f"  [{pt:6.2f}pt] L{l1} (display math): {snippet}")

# 2. Patch v6_restore_full_manuscript_and_sync.py to wrap wide equations & allow clean line breaks in \texttt / URLs
s = SYNC_PY.read_text(encoding="utf-8")

# Allow hyphenless breaking inside \texttt{KAR-STGCN Sys.A + SoftPi_kin + SO(3)} and long equations in 2-col layout
s = s.replace(
    r"(\texttt{KAR-STGCN Sys.A + SoftPi\_kin + SO(3)})",
    r"(\texttt{KAR-STGCN\allowbreak\ Sys.A\allowbreak\ +\allowbreak\ SoftPi\_kin\allowbreak\ +\allowbreak\ SO(3)})"
)

# Inject safe column-width scaling on wide inherited single-column equations (eq:vis, eq:kalman_fwd, eq:rts_back, eq:bridge, eq:stgcn_blk, eq:gate, eq:pikin, eq:ikres/angjit)
inject_anchor = "    return tex\n\n\ndef build_synchronized_response_tex()"
eq_autofit_code = r'''    # Ensure all single-column display equations and long \texttt tokens fit strictly within \columnwidth (0 Overfull > 10pt)
    tex = tex.replace(r"\usepackage{url}", "\\usepackage{xurl}")
    def _fit_wide_eq(match_obj):
        env_name = match_obj.group(1)
        inner = match_obj.group(2)
        if "\\resizebox" in inner or "cases" in inner:
            return match_obj.group(0)
        lbl_m = re.search(r"(\\label\{[^\}]+\})", inner)
        lbl_str = lbl_m.group(1) if lbl_m else ""
        math_only = inner.replace(lbl_str, "").strip()
        if len(math_only) > 95 and env_name == "equation":
            return f"\\begin{{equation}}\n\\resizebox{{0.90\\columnwidth}}{{!}}{{$\\displaystyle {math_only}$}} {lbl_str}\n\\end{{equation}}"
        return match_obj.group(0)

    tex = re.sub(r"\\begin\{(equation)\}(.*?)\\end\{\1\}", _fit_wide_eq, tex, flags=re.S)

    # Also fit the wide 2-line align block (eq:ikres & eq:angjit) cleanly into \columnwidth
    align_pat = re.compile(r"\\begin\{align\}(.*?\\label\{eq:angjit\}.*?)\\end\{align\}", re.S)
    def _fit_align(m):
        body_a = m.group(1)
        body_no_lbl = body_a.replace(r"\label{eq:ikres}", "").replace(r"\label{eq:angjit}", "").strip()
        return (
            "\\begin{equation}\n\\label{eq:ikres}\\label{eq:angjit}\n"
            "\\resizebox{0.91\\columnwidth}{!}{$\\begin{aligned}\n" + body_no_lbl + "\n\\end{aligned}$}\n"
            "\\end{equation}"
        )
    tex = align_pat.sub(_fit_align, tex)
    return tex


def build_synchronized_response_tex()'''

if inject_anchor in s:
    s = s.replace(inject_anchor, eq_autofit_code, 1)

compile(s, str(SYNC_PY), "exec")
SYNC_PY.write_text(s, encoding="utf-8")
print("[PATCHED] Auto-fitted wide 2-column display equations + enabled xurl line wrapping!")
