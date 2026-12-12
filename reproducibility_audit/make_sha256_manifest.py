import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(".").resolve()
targets = sorted([
    p for p in root.rglob("*")
    if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl", ".tex", ".pdf", ".md"}
])

records = []
for p in targets:
    if "reproducibility_audit" in p.parts:
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    records.append({
        "file": str(p.relative_to(root)),
        "size_bytes": p.stat().st_size,
        "sha256": h,
    })

out_dir = root / "reproducibility_audit"
out_dir.mkdir(exist_ok=True)
log_path = out_dir / "sha256_manifest.json"
txt_path = out_dir / "SHA256SUMS.txt"

payload = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "principle": "Zero Estimation / 100% Real Execution",
    "file_count": len(records),
    "files": records,
}
log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
txt_path.write_text("\n".join(f"{r['sha256']}  {r['file']}" for r in records) + "\n", encoding="utf-8")
print(f"Verified {len(records)} files -> {log_path}")
