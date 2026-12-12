# -*- coding: utf-8 -*-
from pathlib import Path

p = Path(r"scripts_v6\v6_restore_full_manuscript_and_sync.py")
s = p.read_text(encoding="utf-8-sig")

# 1. Allow eq:guarded_scale (which contains \begin{cases}) to also auto-fit within 0.90\columnwidth (eliminates the last Overfull > 10pt!)
s = s.replace(
    'if "\\\\resizebox" in inner or "cases" in inner:',
    'if "\\\\resizebox" in inner:'
)

# 2. Split eq:ikres and eq:angjit into two separate numbered equation environments (eliminates amsmath Multiple \label error!)
old_align_sub = '''    def _fit_align(m):
        body_a = m.group(1)
        body_no_lbl = body_a.replace(r"\\label{eq:ikres}", "").replace(r"\\label{eq:angjit}", "").strip()
        return (
            "\\\\begin{equation}\\n\\\\label{eq:ikres}\\\\label{eq:angjit}\\n"
            "\\\\resizebox{0.91\\\\columnwidth}{!}{$\\\\begin{aligned}\\n" + body_no_lbl + "\\n\\\\end{aligned}$}\\n"
            "\\\\end{equation}"
        )'''

new_align_sub = '''    def _fit_align(m):
        lines_a = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
        ln1 = lines_a[0].replace("&=", "=").replace(r"\\label{eq:ikres}", "").rstrip("\\\\").strip()
        ln2 = lines_a[1].replace("&=", "=").replace(r"\\label{eq:angjit}", "").rstrip("\\\\").strip()
        return (
            "\\\\begin{equation}\\n"
            "\\\\resizebox{0.90\\\\columnwidth}{!}{$\\\\displaystyle " + ln1 + "$} \\\\label{eq:ikres}\\n"
            "\\\\end{equation}\\n"
            "\\\\begin{equation}\\n"
            "\\\\resizebox{0.90\\\\columnwidth}{!}{$\\\\displaystyle " + ln2 + "$} \\\\label{eq:angjit}\\n"
            "\\\\end{equation}"
        )'''

assert old_align_sub in s, "Could not locate _fit_align block!"
s = s.replace(old_align_sub, new_align_sub, 1)

compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print("[PATCHED 100%] Split eq:ikres & eq:angjit into 2 clean equations + fitted eq:guarded_scale cases block!")
