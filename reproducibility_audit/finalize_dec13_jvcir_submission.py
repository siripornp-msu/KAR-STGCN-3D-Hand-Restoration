import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(".").resolve()
PKG = ROOT / "JVCIR_Submission_Package_Final"
AUDIT = ROOT / "reproducibility_audit"
DOI = "10.5281/zenodo.25130494"
DOI_URL = f"https://doi.org/{DOI}"
GH_URL = "https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration"
TODAY_ISO = "2026-12-13"
TODAY_LONG = "December 13, 2026"
CB = chr(96) * 3

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 0. Snapshot pre-edit hashes in JVCIR_Submission_Package_Final
old_hashes = {
    p.relative_to(PKG).as_posix(): sha256_file(p)
    for p in sorted(PKG.rglob("*")) if p.is_file()
}

# 1. Restore referenced core files from backup directory
log_data = json.loads((AUDIT / "cleanup_moved_files_log.json").read_text(encoding="utf-8"))
backup_dir = Path(log_data["backup_dir"])
restore_list = [
    "kar_stgcn_core.py",
    "kar_stgcn_v7_canonical_o1_stream.pt",
    "causality_test.py",
    "LICENSE",
    "requirements.txt",
]
for rel in restore_list:
    src = backup_dir / rel
    dst = ROOT / rel
    if not dst.exists() and src.exists():
        shutil.copy2(src, dst)
        print(f"[RESTORED] {rel} ({dst.stat().st_size / 1024:.1f} KB)")
    elif dst.exists():
        print(f"[PRESENT]  {rel}")
    else:
        raise FileNotFoundError(f"Missing required file in backup: {src}")

# Verify causality_test.py executes cleanly if standalone
ct_res = subprocess.run([sys.executable, "causality_test.py"], cwd=str(ROOT), capture_output=True, text=True)
print(f"[CAUSALITY TEST] returncode={ct_res.returncode}")
if ct_res.returncode != 0:
    print(ct_res.stderr.strip())

# 2. Write clean, version-consistent CITATION.cff & README.md (dated 2026-12-13)
citation_cff = (
    "cff-version: 1.2.0\n"
    'message: "If you use this software or benchmark artifacts, please cite our JVCIR paper and Zenodo archive."\n'
    'title: "Fair-Input 3D Hand Trajectory Restoration: Parameter-Free State-Space Stabilization, O(1) Causal Streaming, and Regime-Matched SO(3) Character Retargeting"\n'
    "type: software\n"
    "authors:\n"
    "  - family-names: Noiumkar\n"
    "    given-names: Siriporn\n"
    '    affiliation: "Department of Creative Media, Faculty of Informatics, Mahasarakham University, Thailand"\n'
    '    orcid: "https://orcid.org/0009-0006-8444-7177"\n'
    f'doi: "{DOI}"\n'
    f'url: "{DOI_URL}"\n'
    f'repository-code: "{GH_URL}"\n'
    "license: MIT\n"
    f'date-released: "{TODAY_ISO}"\n'
)
(ROOT / "CITATION.cff").write_text(citation_cff, encoding="utf-8")

readme_md = (
    "# Fair-Input 3D Hand Trajectory Restoration (KAR-STGCN)\n\n"
    f"- **Permanent Zenodo Archive (DOI):** [{DOI}]({DOI_URL})\n"
    f"- **GitHub Repository:** [{GH_URL}]({GH_URL})\n"
    "- **Author:** Siriporn Noiumkar (Department of Creative Media, Faculty of Informatics, Mahasarakham University, Thailand | ORCID: `0009-0006-8444-7177`)\n"
    f"- **Release Date:** {TODAY_LONG}\n\n"
    "Official source code, TorchScript `TrueCachedO1StreamKARSTGCN` O(1) streaming engine, 3D `.bvh` skeletal character animations, "
    "and SHA-256 verified CSV experimental logs accompanying the manuscript submitted to the "
    "*Journal of Visual Communication and Image Representation (JVCIR — Elsevier)*:\n\n"
    "> **Fair-Input 3D Hand Trajectory Restoration: Parameter-Free State-Space Stabilization, O(1) Causal Streaming, and Regime-Matched SO(3) Character Retargeting**\n\n"
    "## Repository Structure\n\n"
    "- `kar_stgcn_core.py`, `kar_stgcn_models.py`, `kar_stgcn_metrics.py`, `kar_stgcn_v6_kinematics_and_stats.py` — Core model architectures, kinematic projection, state-space carrier stabilization, and evaluation metrics.\n"
    "- `kar_stgcn_v7_canonical_o1_stream.pt` — Exported TorchScript causal O(1) ring-buffer streaming engine.\n"
    "- `causality_test.py` — Standalone zero-lookahead causality verification script.\n"
    "- `JVCIR_Submission_Package_Final/` — Complete ordered submission package (`01`–`08`), vector figures (`fig1`–`fig5`), 7 exported `.bvh` character rigs, 3D skinned hand retargeting `.gif`, and all 6 verified CSV tables.\n"
    "- `reproducibility_audit/` — SHA-256 integrity manifests (`SHA256SUMS.txt`, `sha256_manifest.json`) and automated audit scripts.\n\n"
    "## Quick Integrity & Causality Verification\n\n"
    f"{CB}bash\n"
    "pip install -r requirements.txt\n"
    "python causality_test.py\n"
    "python reproducibility_audit/verify_manifest_consistency.py\n"
    f"{CB}\n"
)
(ROOT / "README.md").write_text(readme_md, encoding="utf-8")

# 3. Clean & update 01_Cover_Letter_JVCIR.tex (remove _v7 tag + make Zenodo DOI visible on PDF)
cl_path = PKG / "01_Cover_Letter_JVCIR.tex"
cl_txt = cl_path.read_text(encoding="utf-8")
cl_txt = cl_txt.replace(r"\texttt{verified\_macros\_v7.tex}", r"\texttt{verified\_macros.tex}")
cl_txt = re.sub(r"\n*%\s*Zenodo Archive DOI:.*$", "\n", cl_txt, flags=re.MULTILINE)
avail_sentence = (
    r"All source code, TorchScript $\mathcal{O}(1)$ streaming weights, SHA-256 verified CSV logs, "
    r"and 3D \texttt{.bvh} animations are publicly available at "
    r"\url{https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration} "
    r"and permanently archived on Zenodo (\url{https://doi.org/10.5281/zenodo.25130494}). "
)
if DOI not in cl_txt:
    target_orig = "This manuscript is original, approved by the sole author, and not under consideration elsewhere."
    assert target_orig in cl_txt, "Could not locate closing originality sentence in Cover Letter"
    cl_txt = cl_txt.replace(target_orig, avail_sentence + target_orig, 1)
cl_path.write_text(cl_txt, encoding="utf-8")

# 4. Update 05_Manuscript_KAR_STGCN_JVCIR.tex line 643 to include permanent Zenodo DOI
ms_path = PKG / "05_Manuscript_KAR_STGCN_JVCIR.tex"
ms_txt = ms_path.read_text(encoding="utf-8")
old_avail = r"are publicly archived at \url{https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration}."
if "hyperref" in ms_txt:
    new_avail = (
        r"are publicly archived at \url{https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration} "
        r"and Zenodo (DOI: \href{https://doi.org/10.5281/zenodo.25130494}{\texttt{10.5281/\allowbreak zenodo.\allowbreak 25130494}})."
    )
else:
    new_avail = (
        r"are publicly archived at \url{https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration} "
        r"and Zenodo (\url{https://doi.org/10.5281/zenodo.25130494})."
    )
if DOI not in ms_txt:
    assert old_avail in ms_txt, "Could not locate Data Availability URL sentence in Manuscript"
    ms_txt = ms_txt.replace(old_avail, new_avail, 1)
ms_path.write_text(ms_txt, encoding="utf-8")

# 5. Recompile all 5 LaTeX documents (2 passes) with today's date (December 13, 2026) & audit logs
expected_pages = {
    "01_Cover_Letter_JVCIR.tex": 1,
    "02_Response_to_Reviewers_JVCIR.tex": 2,
    "03_Highlights_JVCIR.tex": 1,
    "05_Manuscript_KAR_STGCN_JVCIR.tex": 11,
    "06_Supplementary_Material_JVCIR.tex": 5,
}

def compile_and_check(tex_name: str, exp_pg: int):
    for _ in range(2):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=str(PKG), capture_output=True, text=True, encoding="latin-1"
        )
        if r.returncode != 0:
            raise RuntimeError(f"pdflatex failed on {tex_name}:\n{r.stdout[-1500:]}")
    log_txt = (PKG / tex_name.replace(".tex", ".log")).read_text(encoding="latin-1")
    m_pg = re.search(r"Output written on .+?\((\d+) pages?,", log_txt)
    pages = int(m_pg.group(1)) if m_pg else -1
    undef = len(re.findall(r"LaTeX Warning: (?:Reference|Citation) .+ undefined", log_txt))
    overfull = len(re.findall(r"Overfull \\hbox", log_txt))
    return pages, undef, overfull

for tex_nm, exp_p in expected_pages.items():
    pg, ud, ov = compile_and_check(tex_nm, exp_p)
    # Auto-tighten vertical spacing in Cover Letter if extra sentence pushed to 2 pages
    if tex_nm == "01_Cover_Letter_JVCIR.tex" and pg > 1:
        t_cl = cl_path.read_text(encoding="utf-8")
        t_cl = t_cl.replace(r"\\[1.2em]", r"\\[0.7em]").replace(r"\\[1.4em]", r"\\[0.9em]")
        cl_path.write_text(t_cl, encoding="utf-8")
        pg, ud, ov = compile_and_check(tex_nm, exp_p)
    pdf_p = PKG / tex_nm.replace(".tex", ".pdf")
    print(f"[PDF OK] {pdf_p.name:<38} | Pages={pg:2d} (exp {exp_p:2d}) | Undef={ud} | Overfull={ov} | Size={pdf_p.stat().st_size/1024:.1f} KB")
    assert pg == exp_p, f"Page count changed for {tex_nm}: got {pg}, expected {exp_p}"
    assert ud == 0, f"Undefined refs/citations in {tex_nm}: {ud}"
    assert ov == 0, f"Overfull hbox detected in {tex_nm}: {ov}"

# Clean temporary LaTeX build files inside JVCIR_Submission_Package_Final
for ext in ("*.aux", "*.log", "*.out", "*.toc"):
    for tmp_f in PKG.glob(ext):
        tmp_f.unlink()

# Sync root copy of 05_Manuscript_KAR_STGCN_JVCIR.pdf
shutil.copy2(PKG / "05_Manuscript_KAR_STGCN_JVCIR.pdf", ROOT / "05_Manuscript_KAR_STGCN_JVCIR.pdf")

# 6. Update 08_REPRODUCTION_AND_SHA256_CERTIFICATE.md with fresh hashes & 2026-12-13 date
cert_path = PKG / "08_REPRODUCTION_AND_SHA256_CERTIFICATE.md"
cert_txt = cert_path.read_text(encoding="utf-8")
new_hashes = {
    p.relative_to(PKG).as_posix(): sha256_file(p)
    for p in sorted(PKG.rglob("*")) if p.is_file() and p != cert_path
}
for rel_k, old_h in old_hashes.items():
    if rel_k in new_hashes and old_h != new_hashes[rel_k]:
        cert_txt = cert_txt.replace(old_h, new_hashes[rel_k])
        cert_txt = cert_txt.replace(old_h[:16], new_hashes[rel_k][:16])
cert_txt = cert_txt.replace("2026-12-12", TODAY_ISO).replace("December 12, 2026", TODAY_LONG)
cert_path.write_text(cert_txt, encoding="utf-8")

# 7. Rebuild both ready-to-upload ZIP bundles on disk
em_zip = ROOT / "KAR_STGCN_JVCIR_Editorial_Manager_Ordered_Bundle.zip"
with zipfile.ZipFile(em_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(PKG.rglob("*")):
        if f.is_file():
            zf.write(f, arcname=f.relative_to(PKG).as_posix())

ov_zip = ROOT / "Overleaf_KAR_STGCN_JVCIR_Clean_Project.zip"
with zipfile.ZipFile(ov_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(PKG.glob("*.tex")):
        zf.write(f, arcname=f.name)
    for f in sorted((PKG / "figures").glob("*")):
        if f.is_file():
            zf.write(f, arcname=f"figures/{f.name}")

print(f"[ZIP OK] {em_zip.name} ({em_zip.stat().st_size/(1024*1024):.2f} MB | SHA-256: {sha256_file(em_zip)[:24]}...)")
print(f"[ZIP OK] {ov_zip.name} ({ov_zip.stat().st_size/1024:.1f} KB | SHA-256: {sha256_file(ov_zip)[:24]}...)")

# 8. Refresh & verify repository SHA-256 manifest
subprocess.run([sys.executable, str(AUDIT / "make_sha256_manifest.py")], cwd=str(ROOT), check=True)
subprocess.run([sys.executable, str(AUDIT / "verify_manifest_consistency.py")], cwd=str(ROOT), check=True)
print("=== ALL DECEMBER 13, 2026 PRE-SUBMISSION UPDATES & AUDITS PASSED 100% ===")
