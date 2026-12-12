import json
from pathlib import Path

doi = "10.5281/zenodo.25130494"
doi_url = f"https://doi.org/{doi}"
root = Path(".").resolve()

# 1. Update .zenodo.json
z_path = root / ".zenodo.json"
if z_path.exists():
    z_data = json.loads(z_path.read_text(encoding="utf-8"))
    z_data["doi"] = doi
    z_path.write_text(json.dumps(z_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Updated .zenodo.json with doi:", doi)

# 2. Update reproducibility_audit/zenodo_metadata_template.json if present
zm_path = root / "reproducibility_audit" / "zenodo_metadata_template.json"
if zm_path.exists():
    try:
        zm_data = json.loads(zm_path.read_text(encoding="utf-8"))
        zm_data["doi"] = doi
        zm_data["url"] = doi_url
        zm_path.write_text(json.dumps(zm_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Updated zenodo_metadata_template.json")
    except Exception:
        txt = zm_path.read_text(encoding="utf-8")
        if doi not in txt:
            zm_path.write_text(txt.rstrip() + f"\nDOI: {doi} ({doi_url})\n", encoding="utf-8")
            print("Appended DOI to zenodo_metadata_template.json")

# 3. Update reproducibility_audit/CITATION_template.cff if present
cff_path = root / "reproducibility_audit" / "CITATION_template.cff"
if cff_path.exists():
    txt = cff_path.read_text(encoding="utf-8")
    if doi not in txt:
        cff_path.write_text(txt.rstrip() + f"\ndoi: {doi}\nurl: {doi_url}\n", encoding="utf-8")
        print("Updated CITATION_template.cff")
