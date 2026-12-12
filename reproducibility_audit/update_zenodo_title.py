import hashlib
import json
from pathlib import Path

p = Path(".zenodo.json")
data = json.loads(p.read_text(encoding="utf-8"))
data["title"] = (
    "KAR-STGCN: 3D Hand Skeletal Restoration, Causal O(1) Streaming, "
    "and Regime-Matched SO(3) Retargeting (JVCIR v7 Submission Artifacts)"
)
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
sha = hashlib.sha256(p.read_bytes()).hexdigest()
print("Updated .zenodo.json title ->", data["title"])
print("New SHA-256 (.zenodo.json) ->", sha)
