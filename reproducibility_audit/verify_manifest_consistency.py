import hashlib
import json
from pathlib import Path

root = Path(".").resolve()
manifest_path = root / "reproducibility_audit" / "sha256_manifest.json"
data = json.loads(manifest_path.read_text(encoding="utf-8"))

entries = data.get("files", data) if isinstance(data, dict) else data
mismatches = []
checked = 0

if isinstance(entries, dict):
    items = list(entries.items())
elif isinstance(entries, list):
    items = [(item.get("path") or item.get("file"), item.get("sha256")) for item in entries]
else:
    items = []

for rel, expected_hash in items:
    if not rel or not expected_hash:
        continue
    p = root / rel
    if not p.exists():
        mismatches.append((rel, "MISSING"))
        continue
    actual_hash = hashlib.sha256(p.read_bytes()).hexdigest()
    checked += 1
    if actual_hash.lower() != str(expected_hash).lower():
        mismatches.append((rel, f"HASH_MISMATCH (actual={actual_hash[:12]}...)"))

print(f"Checked {checked} manifest entries. Mismatches: {len(mismatches)}")
for m in mismatches:
    print("  MISMATCH:", m)
