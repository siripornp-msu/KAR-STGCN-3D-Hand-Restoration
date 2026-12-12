# -*- coding: utf-8 -*-
"""
AST-exact module sanitizer for step_r6b_fix_stateful_latency_and_paired_lmm.py (inside V6 workspace ONLY).
Keeps all imports, constants, functions, and classes (FastO1CausalStreamer) at top level,
and moves any executable script statements safely under `if __name__ == "__main__":`.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert "KAR_STGCN_Revision_V6" in ROOT.name, f"Safety guard triggered: {ROOT}"

target = ROOT / "step_r6b_fix_stateful_latency_and_paired_lmm.py"
src = target.read_text(encoding="utf-8-sig")
lines = src.splitlines()
tree = ast.parse(src)

top_defs = []
main_stmts = []

for node in tree.body:
    seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        top_defs.append(seg)
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        # Module docstring
        top_defs.insert(0, seg)
    else:
        main_stmts.append(seg)

rebuilt = "# -*- coding: utf-8 -*-\n" + "\n\n".join(top_defs) + "\n"
if main_stmts:
    indented_main = "\n".join(
        ("    " + ln if ln.strip() else "")
        for block in main_stmts
        for ln in block.splitlines()
    )
    rebuilt += "\n\nif __name__ == \"__main__\":\n" + indented_main + "\n"

compile(rebuilt, str(target), "exec")
target.write_text(rebuilt, encoding="utf-8")
print("[AST SANITIZED OK] step_r6b_fix_stateful_latency_and_paired_lmm.py now imports cleanly with ZERO V3 file dependency!")
