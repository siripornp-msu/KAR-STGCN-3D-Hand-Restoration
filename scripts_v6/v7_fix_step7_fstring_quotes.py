import re
import warnings
from pathlib import Path

p = Path(r"scripts_v6\v7_step7_macro_manuscript_supplement_and_audit.py")
s = p.read_text(encoding="utf-8-sig")

# 1. Make module docstring raw r""" to eliminate SyntaxWarning on \input
s = re.sub(r'^(\# -\*- coding: utf-8 -\*-\s+)"""', r'\1r"""', s, count=1)

# 2. Inject clean key variables right before `macros = {`
if "k_sh2, k_sh3, k_sh4 =" not in s:
    s = s.replace(
        "    macros = {",
        '    k_sh2, k_sh3, k_sh4 = "SHREC\'17 L2", "SHREC\'17 L3", "SHREC\'17 L4"\n'
        '    k_hern = "Hernandez ST-Inp (ICCV\'19)"\n'
        "    macros = {",
        1,
    )

# 3. Replace backslash-escaped quotes inside f"{...}" expressions
s = s.replace('\\"SHREC\'17 L2\\"', "k_sh2")
s = s.replace('\\"SHREC\'17 L3\\"', "k_sh3")
s = s.replace('\\"SHREC\'17 L4\\"', "k_sh4")
s = s.replace('\\"Hernandez ST-Inp (ICCV\'19)\\"', "k_hern")

# 4. Let Python's real AST compiler verify 0 SyntaxErrors AND 0 SyntaxWarnings!
with warnings.catch_warnings():
    warnings.simplefilter("error", SyntaxWarning)
    compile(s, str(p), "exec")

p.write_text(s, encoding="utf-8")
print("[PATCHED & AST-COMPILED 100%] 0 SyntaxErrors | 0 SyntaxWarnings!")
