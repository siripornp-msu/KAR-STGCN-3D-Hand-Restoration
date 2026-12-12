from pathlib import Path

p = Path(r"scripts_v6\v6_phase8b_manuscript_audit_and_build.py")
s = p.read_text(encoding="utf-8-sig")

# 1. Fix line 361 unescaped underscore in `KAR-STGCN Sys.A + SoftPi_kin + SO(3)` (eliminates all 4 LaTeX errors!)
s = s.replace(
    "(`KAR-STGCN Sys.A + SoftPi_kin + SO(3)`)",
    r"(\texttt{KAR-STGCN Sys.A + SoftPi\_kin + SO(3)})"
)
s = s.replace("(`V5 HardGate`)", r"(\texttt{V5 HardGate})")
s = s.replace("(`Clean <= 10 mm`", r"(Clean $\le 10$~mm")
s = s.replace("(`20.95 mm`)", "($20.95$~mm)")

# 2. Wrap Eq. (3) (line 169, 10.07pt wide) across 2 clean aligned lines for two-column layout
old_eq3 = r"\mathcal{L} = \mathcal{L}_{\mathrm{all}} + \lambda_{\mathrm{mis}}\mathcal{L}_{\mathrm{mis}} + \lambda_{\mathrm{vel}}\mathcal{L}_{\mathrm{vel}} + \lambda_{\mathrm{acc}}\mathcal{L}_{\mathrm{acc}} + \lambda_{\mathrm{bone}}\mathcal{L}_{\mathrm{bone}} + \lambda_{\mathrm{cls}}\mathcal{L}_{\mathrm{cls}}."
new_eq3 = (
    "\\begin{aligned}\n"
    "\\mathcal{L} &= \\mathcal{L}_{\\mathrm{all}} + \\lambda_{\\mathrm{mis}}\\mathcal{L}_{\\mathrm{mis}} + \\lambda_{\\mathrm{vel}}\\mathcal{L}_{\\mathrm{vel}} \\\\\n"
    "&\\quad + \\lambda_{\\mathrm{acc}}\\mathcal{L}_{\\mathrm{acc}} + \\lambda_{\\mathrm{bone}}\\mathcal{L}_{\\mathrm{bone}} + \\lambda_{\\mathrm{cls}}\\mathcal{L}_{\\mathrm{cls}}.\n"
    "\\end{aligned}"
)
assert old_eq3 in s, "Eq. (3) anchor not found"
s = s.replace(old_eq3, new_eq3, 1)

# 3. Fit Eq. (4) cases block (line 180, 107.44pt wide) cleanly inside single column width
old_eq4 = (
    "L^{\\mathrm{soft}}_{t,b} = \\begin{cases}\n"
    "L_{t,b}, & \\text{if } |L_{t,b} - L_{0,b}| / L_{0,b} \\le \\tau, \\\\\n"
    "L_{t,b} - \\gamma\\,\\mathrm{sign}(L_{t,b} - L_{0,b})\\big(|L_{t,b} - L_{0,b}| - \\tau L_{0,b}\\big), & \\text{otherwise.}\n"
    "\\end{cases}"
)
new_eq4 = (
    "\\resizebox{0.89\\columnwidth}{!}{$%\n"
    "L^{\\mathrm{soft}}_{t,b} = \\begin{cases}\n"
    "L_{t,b}, & |L_{t,b} - L_{0,b}| / L_{0,b} \\le \\tau, \\\\\n"
    "L_{t,b} - \\gamma\\,\\mathrm{sign}(L_{t,b} - L_{0,b})(|L_{t,b} - L_{0,b}| - \\tau L_{0,b}), & \\text{otherwise.}\n"
    "\\end{cases}%\n"
    "$}"
)
assert old_eq4 in s, "Eq. (4) anchor not found"
s = s.replace(old_eq4, new_eq4, 1)

compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print("[PATCHED 100%] Fixed SoftPi_kin underscore + wrapped Eq.(3) & Eq.(4) to fit 2-column width!")
