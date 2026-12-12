import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(".").resolve()
audit_dir = root / "reproducibility_audit"
audit_dir.mkdir(exist_ok=True)

report = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "principle": "Zero Estimation / 100% Real Execution",
    "csv_audits": [],
    "edge_case_warnings": [],
}

for csv_p in sorted(root.rglob("*.csv")):
    if "reproducibility_audit" in csv_p.parts:
        continue
    rel = str(csv_p.relative_to(root))
    sha = hashlib.sha256(csv_p.read_bytes()).hexdigest()
    try:
        df = pd.read_csv(csv_p)
        nan_cells = int(df.isna().sum().sum())
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        inf_cells = 0
        col_stats = {}
        for c in num_cols:
            arr = df[c].to_numpy(dtype=np.float64)
            inf_c = int(np.isinf(arr).sum())
            inf_cells += inf_c
            fin = arr[np.isfinite(arr)]
            if fin.size > 0:
                col_stats[c] = {
                    "count": int(fin.size),
                    "mean": float(np.mean(fin)),
                    "sd": float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0,
                    "min": float(np.min(fin)),
                    "max": float(np.max(fin)),
                }
            else:
                report["edge_case_warnings"].append(f"{rel} [{c}]: no finite values")
        if df.empty:
            report["edge_case_warnings"].append(f"{rel}: empty DataFrame")
        if nan_cells > 0 or inf_cells > 0:
            report["edge_case_warnings"].append(f"{rel}: NaN={nan_cells}, Inf={inf_cells}")
        report["csv_audits"].append({
            "file": rel,
            "sha256": sha,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "nan_cells": nan_cells,
            "inf_cells": inf_cells,
            "numeric_columns_audited": len(col_stats),
            "column_stats": col_stats,
        })
    except Exception as exc:
        report["edge_case_warnings"].append(f"{rel}: read error -> {exc}")

out_json = audit_dir / "math_and_csv_edge_case_audit.json"
out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

# Create Zenodo metadata template & CITATION.cff template (pending live Zenodo DOI after deposit)
zenodo_meta = {
    "title": "KAR-STGCN: 3D Hand Trajectory Restoration, O(1) Causal Streaming, and Regime-Matched SO(3) Retargeting",
    "upload_type": "software",
    "creators": [
        {
            "name": "Noiumkar, Siriporn",
            "affiliation": "Mahasarakham University, Thailand",
            "orcid": "0009-0006-8444-7177",
        }
    ],
    "license": "MIT",
    "notes": "Generated from verified real-execution artifacts (Zero Estimation). Populate 'doi' / 'prereserve_doi' only after Zenodo deposit.",
}
(audit_dir / "zenodo_metadata_template.json").write_text(
    json.dumps(zenodo_meta, indent=2, ensure_ascii=False), encoding="utf-8"
)

cff_text = (
    "cff-version: 1.2.0\n"
    "message: \"If you use this software or verification suite, please cite it using the metadata below.\"\n"
    "title: \"KAR-STGCN: 3D Hand Trajectory Restoration\"\n"
    "authors:\n"
    "  - family-names: \"Noiumkar\"\n"
    "    given-names: \"Siriporn\"\n"
    "    orcid: \"https://orcid.org/0009-0006-8444-7177\"\n"
    "    affiliation: \"Mahasarakham University, Thailand\"\n"
    "license: MIT\n"
    "# Add repository-code and doi after GitHub push and Zenodo deposit creation.\n"
)
(audit_dir / "CITATION_template.cff").write_text(cff_text, encoding="utf-8")

print(f"Audited {len(report['csv_audits'])} CSV files | Warnings: {len(report['edge_case_warnings'])}")
for w in report["edge_case_warnings"][:15]:
    print("  [WARN]", w)
print(f"Saved: {out_json}")
