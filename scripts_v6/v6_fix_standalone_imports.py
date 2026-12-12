# -*- coding: utf-8 -*-
"""
1. Decouples V6 local copy of step_r6b_fix_stateful_latency_and_paired_lmm.py from legacy v3 JSON files
2. Re-runs complete V6 Phase 1 Forensic Audit, Exact Parameter Breakdown & V5 Discrepancy Diagnosis
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert "KAR_STGCN_Revision_V6" in ROOT.name, f"Must run inside KAR_STGCN_Revision_V6, got {ROOT}"

# ------------------------------------------------------------------------------
# STEP 1: Sanitize top-level execution in legacy helper step_r6b (inside V6 only!)
# ------------------------------------------------------------------------------
r6b_p = ROOT / "step_r6b_fix_stateful_latency_and_paired_lmm.py"
if r6b_p.exists():
    lines = r6b_p.read_text(encoding="utf-8-sig").splitlines()
    # Find where classes/functions end and top-level script execution begins
    patched_lines = []
    in_main_guard = False
    # Inspect structure safely: wrap top-level r56_path execution under if __name__ == "__main__":
    raw_txt = "\n".join(lines)
    if 'if __name__ == "__main__":' not in raw_txt and "r56_path" in raw_txt:
        new_lines = []
        guarded = False
        for ln in lines:
            if not guarded and ("r56_path =" in ln or "results_reviewer_revision_v3" in ln):
                # Check if this line is at indentation level 0
                if not ln.startswith((" ", "\t")):
                    new_lines.append('if __name__ == "__main__":')
                    guarded = True
            if guarded:
                new_lines.append("    " + ln if ln.strip() else "")
            else:
                new_lines.append(ln)
        candidate = "\n".join(new_lines) + "\n"
        try:
            compile(candidate, str(r6b_p), "exec")
            r6b_p.write_text(candidate, encoding="utf-8")
            print("[CLEANED] Guarded top-level legacy V3 script block in step_r6b_fix_stateful_latency_and_paired_lmm.py")
        except SyntaxError:
            # Fallback if class definitions appear AFTER r56_path: replace missing file read with empty dict fallback
            safe_txt = raw_txt.replace(
                'r56 = json.loads(r56_path.read_text(encoding="utf-8"))',
                'r56 = json.loads(r56_path.read_text(encoding="utf-8")) if r56_path.exists() else {}'
            )
            # Also guard any downstream top-level usage if needed
            idx_cls = safe_txt.find("class FastO1CausalStreamer")
            if idx_cls != -1:
                # Extract imports + FastO1CausalStreamer class cleanly!
                tree_lines = raw_txt.splitlines()
                clean_mod = [
                    "# -*- coding: utf-8 -*-",
                    "import time, math",
                    "import numpy as np",
                    "import torch",
                    "import torch.nn as nn",
                    "import torch.nn.functional as F",
                    "",
                ]
                capture = False
                for ln in tree_lines:
                    if ln.startswith("class ") or ln.startswith("def "):
                        capture = True
                    elif capture and ln and not ln.startswith((" ", "\t", "#", "@", "class ", "def ")):
                        capture = False
                    if capture:
                        clean_mod.append(ln)
                clean_code = "\n".join(clean_mod) + "\n"
                compile(clean_code, str(r6b_p), "exec")
                r6b_p.write_text(clean_code, encoding="utf-8")
                print("[EXTRACTED CLEAN MODULE] Kept pure classes/functions in step_r6b_fix_stateful_latency_and_paired_lmm.py (zero V3 file dependency!)")

print("[OK] Standalone import decoupling complete.\n")
