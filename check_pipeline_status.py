import os
import json
import subprocess
from pathlib import Path
from datetime import datetime

# ตรวจสอบโฟลเดอร์หลักทั้ง V6 (ล่าสุด) และ V5
v6_dir = Path(r"E:\TeachPree\Research_Academic_Services\KAR_STGCN_Revision_V6")
v5_dir = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
cwd = Path.cwd()

target_dir = v6_dir if v6_dir.exists() else (v5_dir if v5_dir.exists() else cwd)

print("=" * 90)
print(f" KAR-STGCN PIPELINE & PROCESS STATUS MONITOR")
print(f" Active Workspace : {target_dir}")
print(f" Checked At       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 90)

# 1. เช็กโปรเซส Python / LaTeX ที่กำลังรันอยู่ในเครื่องตอนนี้
print("\n[1] RUNNING PYTHON / LATEX PROCESSES (LIVE):")
try:
    ps_cmd = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -match 'python|pdflatex|blender' } | "
        "Select-Object ProcessId, Name, CreationDate, CommandLine | ConvertTo-Json"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
    out = res.stdout.strip()
    if out:
        procs = json.loads(out)
        if isinstance(procs, dict):
            procs = [procs]
        for p in procs:
            cmd_line = (p.get("CommandLine") or "")
            if "check_pipeline_status.py" in cmd_line:
                continue
            print(f"  [RUNNING] PID={p.get('ProcessId')} | {p.get('Name')} | CMD: {cmd_line[:110]}")
    else:
        print("  -> ไม่มีสคริปต์ Python หรือ pdflatex กำลังรันค้างอยู่ในพื้นหลังตอนนี้")
except Exception as e:
    print(f"  -> ไม่สามารถอ่านรายการ Process ได้: {e}")

# 2. เช็กสถานะราย Phase ของ KAR_STGCN_Revision_V6
print("\n[2] V6 REVISION MASTER CHECKLIST STATUS (Phase 1 - Phase 8):")
phases = [
    ("Phase 1: Forensic Preflight & Unit Tests", ["*phase1*forensic*", "*phase1*.json", "*phase1*.csv"]),
    ("Phase 2A: Diagnostic & Pilot Verification", ["*phase2a*", "*step5_oof_cache*"]),
    ("Phase 2B: 5-Seed Smooth Training & .BVH Table 8", ["*phase2b_5seed_jerkloss*.csv", "*table8*.csv", "*pareto*.csv"]),
    ("Phase 3: Internal KAR-STGCN Ablation Study", ["*phase3*ablation*.csv", "*phase3*ckpt*", "*phase3*.json"]),
    ("Phase 4: Validation-Calibrated Confidence Gate (Dual-LMC2)", ["*phase4*.csv", "*phase4*.json"]),
    ("Phase 5: True O(1) Window Sweep & Live Rig Telemetry", ["*phase5*.csv", "*window_sweep*.csv"]),
    ("Phase 6: Dual-Margin 5-Seed TOST & Master Tables", ["*phase6*.csv", "*tost*.csv"]),
    ("Phase 7: Skinned 3D Hand Mesh & Video/User Study", ["*phase7*", "*.mp4", "*skinned*"]),
    ("Phase 8: Final V6 Manuscript Audit & Submission ZIP", ["*phase8*", "*V6*Submission*.zip", "*Revised_v6.pdf"]),
]

all_files = [f for f in target_dir.rglob("*") if f.is_file() and ".git" not in f.parts]

for title, patterns in phases:
    matched = []
    for pat in patterns:
        matched.extend([f for f in all_files if f.match(pat) and not f.name.endswith(".py")])
    matched = sorted(set(matched), key=lambda x: x.stat().st_mtime, reverse=True)
    if matched:
        latest = matched[0]
        mtime = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        size_kb = latest.stat().st_size / 1024
        rel_p = latest.relative_to(target_dir)
        print(f"  [DONE / ARTIFACT FOUND] {title}")
        print(f"       Latest: {rel_p} ({size_kb:.1f} KB | Updated: {mtime})")
    else:
        # เช็กว่ามีสคริปต์ .py ของเฟสนี้ถูกสร้างไว้หรือยัง
        py_matched = []
        for pat in patterns:
            py_matched.extend([f for f in all_files if f.match(pat) and f.name.endswith(".py")])
        if py_matched:
            rel_py = py_matched[0].relative_to(target_dir)
            print(f"  [IN PROGRESS / SCRIPT READY, NO OUTPUT YET] {title}")
            print(f"       Script exists: {rel_py} (ยังไม่มีไฟล์ผลลัพธ์ CSV/JSON ของเฟสนี้)")
        else:
            print(f"  [PENDING] {title}")

# 3. เช็กไฟล์ Checkpoint (.jsonl / .ckpt) ว่าเขียนไปกี่แถวแล้ว
print("\n[3] INCREMENTAL CHECKPOINTS (.jsonl) PROGRESS:")
jsonl_files = sorted([f for f in all_files if f.suffix == ".jsonl"], key=lambda x: x.stat().st_mtime, reverse=True)
if jsonl_files:
    for jf in jsonl_files[:8]:
        lines = jf.read_text(encoding="utf-8", errors="ignore").splitlines()
        mtime = datetime.fromtimestamp(jf.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  - {jf.relative_to(target_dir)} : {len(lines)} completed runs logged (Last update: {mtime})")
else:
    print("  -> ไม่พบไฟล์ .jsonl checkpoint ในโฟลเดอร์นี้")

# 4. แสดงไฟล์ล่าสุด 12 ไฟล์ที่เพิ่งถูกสร้างหรืออัปเดต
print("\n[4] 12 MOST RECENTLY MODIFIED ARTIFACTS (CSV / JSON / NPZ / PDF / ZIP / PY):")
interesting_exts = {".csv", ".json", ".jsonl", ".npz", ".pdf", ".zip", ".tex", ".bvh", ".py"}
recent_files = sorted(
    [f for f in all_files if f.suffix.lower() in interesting_exts and f.name != "check_pipeline_status.py"],
    key=lambda x: x.stat().st_mtime,
    reverse=True
)[:12]

for rf in recent_files:
    mtime = datetime.fromtimestamp(rf.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    size_kb = rf.stat().st_size / 1024
    print(f"  [{mtime}] {size_kb:9.1f} KB | {rf.relative_to(target_dir)}")

print("=" * 90)
