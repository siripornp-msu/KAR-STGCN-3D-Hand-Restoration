import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

root = Path(".").resolve()
backup_root = Path(r"E:\TeachPree\Research_Academic_Services\_KAR_STGCN_Cleanup_Backup")
backup_root.mkdir(parents=True, exist_ok=True)

keep_exact = {
    ".gitignore",
    ".zenodo.json",
    "05_Manuscript_KAR_STGCN_JVCIR.pdf",
    "KAR_STGCN_JVCIR_Revised_v6.tex",
    "verified_macros_v7.tex",
    "kar_stgcn_models.py",
    "kar_stgcn_metrics.py",
    "kar_stgcn_v6_kinematics_and_stats.py",
    "check_pipeline_status.py",
    "step_r6b_fix_stateful_latency_and_paired_lmm.py",
}
keep_prefixes = (
    "JVCIR_Submission_Package_Final/",
    "reproducibility_audit/",
    "manuscript/",
)
keep_v7_scripts = {
    "scripts_v6/v7_apply_author_signature_fig1.py",
    "scripts_v6/v7_deep_comparison_and_layout_audit.py",
    "scripts_v6/v7_final_completeness_polish_and_packaging.py",
    "scripts_v6/v7_fix_latex_macro_names.py",
    "scripts_v6/v7_step7_macro_manuscript_supplement_and_audit.py",
}

moved = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(root).as_posix()
    if rel.startswith(".git/"):
        continue
    if rel in keep_exact or rel.startswith(keep_prefixes) or rel in keep_v7_scripts:
        continue
    dst = backup_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(p), str(dst))
    moved.append(rel)

# Remove empty directories left behind (except .git and kept folders)
for d in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
    if d.is_dir() and ".git" not in d.parts:
        try:
            d.rmdir()
        except OSError:
            pass

log_file = root / "reproducibility_audit" / "cleanup_moved_files_log.json"
log_file.write_text(json.dumps({
    "moved_at_utc": datetime.now(timezone.utc).isoformat(),
    "backup_dir": str(backup_root),
    "moved_count": len(moved),
    "moved_files": moved,
}, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"Moved {len(moved)} files to {backup_root}")
print(f"Log saved: {log_file}")
