import json
from pathlib import Path
import pandas as pd

root = Path(".").resolve()
targets = [
    root / "JVCIR_Submission_Package_Final/07_Supplementary_Media_and_Verified_CSVs/verified_csv/table2_4_5seed_symmetric_benchmarks.csv",
    root / "JVCIR_Submission_Package_Final/07_Supplementary_Media_and_Verified_CSVs/verified_csv/table6_duallmc2_pure_geometric_shadow_5seed.csv",
]

detail = {}
for p in targets:
    df = pd.read_csv(p)
    nan_by_col = {c: int(df[c].isna().sum()) for c in df.columns if int(df[c].isna().sum()) > 0}
    sample_rows = df[df.isna().any(axis=1)].head(5).to_dict(orient="records")
    detail[str(p.relative_to(root))] = {
        "total_rows": int(len(df)),
        "nan_by_column": nan_by_col,
        "sample_nan_rows": sample_rows,
    }
    print(f"File: {p.name} | rows={len(df)} | nan_by_col={nan_by_col}")

out_p = root / "reproducibility_audit/nan_root_cause_detail.json"
out_p.write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved detail -> {out_p}")
