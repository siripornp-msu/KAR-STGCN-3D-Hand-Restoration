import hashlib
import zipfile
from pathlib import Path

root = Path(".").resolve()
out_zip = root / "reproducibility_audit" / "KAR_STGCN_Zenodo_Deposit_v6.zip"

include_dirs = [
    "scripts_v6",
    "JVCIR_Submission_Package_Final",
    "reproducibility_audit",
]
include_root_files = [
    "kar_stgcn_models.py",
    "kar_stgcn_metrics.py",
    "kar_stgcn_v6_kinematics_and_stats.py",
    "check_pipeline_status.py",
    "verified_macros_v7.tex",
    "05_Manuscript_KAR_STGCN_JVCIR.pdf",
]

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rf in include_root_files:
        p = root / rf
        if p.exists() and p.is_file():
            zf.write(p, arcname=rf)
    for d in include_dirs:
        dp = root / d
        if dp.exists() and dp.is_dir():
            for f in sorted(dp.rglob("*")):
                if f.is_file() and f.resolve() != out_zip.resolve() and "__pycache__" not in f.parts:
                    zf.write(f, arcname=str(f.relative_to(root)))

sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
print(f"Created Zenodo package: {out_zip} ({out_zip.stat().st_size / (1024*1024):.2f} MB)")
print(f"SHA-256: {sha}")
