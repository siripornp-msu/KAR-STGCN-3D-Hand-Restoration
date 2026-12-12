import hashlib
import json
from pathlib import Path

doi = "10.5281/zenodo.25130494"
doi_url = f"https://doi.org/{doi}"
root = Path(".").resolve()

targets = [
    root / "JVCIR_Submission_Package_Final" / "08_REPRODUCTION_AND_SHA256_CERTIFICATE.md",
    root / "JVCIR_Submission_Package_Final" / "REPRODUCTION_CERTIFICATE_v6.md",
    root / "JVCIR_Submission_Package_Final" / "01_Cover_Letter_JVCIR.tex",
    root / "JVCIR_Submission_Package_Final" / "COVER_LETTER_JVCIR_v6.tex",
]

updated = []
for p in targets:
    if not p.exists():
        continue
    txt = p.read_text(encoding="utf-8")
    if doi in txt:
        print(f"Already contains DOI: {p.relative_to(root)}")
        continue
    if p.suffix.lower() == ".md":
        addition = f"\n\n- **Zenodo Archive DOI:** `{doi}` ({doi_url})\n"
    elif p.suffix.lower() == ".tex":
        addition = f"\n% Zenodo Archive DOI: {doi} ({doi_url})\n"
    else:
        addition = f"\nDOI: {doi} ({doi_url})\n"
    p.write_text(txt.rstrip() + addition, encoding="utf-8")
    updated.append(str(p.relative_to(root)))
    print(f"Updated: {p.relative_to(root)}")

print(f"Total submission files updated: {len(updated)}")
