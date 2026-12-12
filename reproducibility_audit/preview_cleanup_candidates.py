from pathlib import Path

root = Path(".").resolve()

# Core files/folders intended to stay clean on GitHub
keep_exact = {
    ".gitignore",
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

to_clean = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(root).as_posix()
    if ".git/" in rel or rel.startswith(".git/"):
        continue
    if rel in keep_exact or rel.startswith(keep_prefixes) or rel in keep_v7_scripts:
        continue
    to_clean.append(rel)

print(f"Found {len(to_clean)} non-core / superseded / draft files:")
for r in to_clean[:60]:
    print("  -", r)
if len(to_clean) > 60:
    print(f"  ... and {len(to_clean) - 60} more files.")
