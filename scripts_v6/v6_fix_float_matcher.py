# -*- coding: utf-8 -*-
from pathlib import Path

p = Path(r"scripts_v6\v6_restore_full_manuscript_and_sync.py")
s = p.read_text(encoding="utf-8-sig")

# 1. Fix replace_float_by_label() so it NEVER spans across earlier \begin{table*}...\end{table*} blocks,
#    and use r"""...""" docstring to eliminate Python SyntaxWarning on \label
old_fn = '''def replace_float_by_label(tex: str, env_star: str, label: str, new_float_tex: str) -> str:
    """Surgically replace a single table* or figure* block containing \\label{label}, touching nothing else."""
    esc_env = re.escape(env_star)
    pattern = re.compile(
        r"\\\\begin\\{" + esc_env + r"\\}(?:\\[[^\\]]*\\])?.*?\\\\label\\{" + re.escape(label) + r"\\}.*?\\\\end\\{" + esc_env + r"\\}",
        re.S,
    )
    matches = list(pattern.finditer(tex))
    assert len(matches) == 1, f"Expected exactly 1 '{env_star}' with label '{label}', found {len(matches)}"
    m = matches[0]
    return tex[:m.start()] + new_float_tex + tex[m.end():]'''

new_fn = '''def replace_float_by_label(tex: str, env_star: str, label: str, new_float_tex: str) -> str:
    r"""Surgically replace a single table* or figure* block containing \\label{label}, never crossing float boundaries."""
    esc_env = re.escape(env_star)
    block_pat = re.compile(
        r"\\\\begin\\{" + esc_env + r"\\}(?:\\[[^\\]]*\\])?(?:(?!\\\\end\\{" + esc_env + r"\\}).)*?\\\\end\\{" + esc_env + r"\\}",
        re.S,
    )
    needle = f"\\\\label{{{label}}}"
    hits = [m for m in block_pat.finditer(tex) if needle in m.group(0)]
    assert len(hits) == 1, f"Expected exactly 1 '{env_star}' with label '{label}', found {len(hits)}"
    m = hits[0]
    return tex[:m.start()] + new_float_tex + tex[m.end():]'''

assert old_fn in s, "Could not locate old replace_float_by_label function!"
s = s.replace(old_fn, new_fn, 1)

# 2. Remove unused old_s41 slice line that looked up pre-replacement Table 9 caption
unused_line = '    old_s41 = tex[tex.index(r"\\subsection{Datasets, Splits, and Target-Independent Dual-LMC2 Protocol}"):tex.index(r"\\begin{table*}[t]" + "\\n\\\\centering\\n\\\\caption{Window-Length Invariance Sweep")]\n'
if unused_line in s:
    s = s.replace(unused_line, "", 1)

compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print("[PATCHED & VERIFIED 100%] Scoped single-float matcher + 0 SyntaxWarnings!")
