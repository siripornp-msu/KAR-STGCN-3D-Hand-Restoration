import re
from pathlib import Path

p = Path(r"scripts_v6\v7_step7_macro_manuscript_supplement_and_audit.py")
s = p.read_text(encoding="utf-8-sig")

# Replace ALL 6 digit-containing LaTeX macro names with pure alphabetical TeX control sequence names
repls = [
    ("LatOOneP99Max", "LatOOnePNineNineMax"),
    ("LatE2EMemMean", "LatEndToEndMemMean"),
    ("LatE2EMemHz",   "LatEndToEndMemHz"),
    ("LatUdpP50",     "LatUdpPFifty"),
    ("LatUdpP95",     "LatUdpPNineFive"),
    ("LatUdpP99",     "LatUdpPNineNine"),
]
for old_k, new_k in repls:
    s = s.replace(old_k, new_k)

# Strictly verify ZERO digits or non-letters remain in ANY macro name inside `macros = { ... }`
m_blk = re.search(r"macros\s*=\s*\{(.*?)\n    \}", s, re.S)
assert m_blk, "Could not locate macros dict!"
all_keys = re.findall(r'"([^"]+)"\s*:', m_blk.group(1))
bad_keys = [k for k in all_keys if not re.fullmatch(r"[A-Za-z]+", k)]
assert not bad_keys, f"Illegal LaTeX \\newcommand names remaining: {bad_keys}"

compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print(f"[PATCHED & VERIFIED 100%] All {len(all_keys)} LaTeX macro names are pure [A-Za-z]+ letters!")
