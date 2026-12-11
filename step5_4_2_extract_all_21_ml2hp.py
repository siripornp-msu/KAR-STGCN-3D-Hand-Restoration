#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 5.4.2: Automated Remote ZIP64 Skeleton Extractor for All 21 Subjects of
Genuine Orthogonal Dual-LMC2 (ML2HP, doi:10.21950/ZKWE6Z)
Downloads ONLY the compressed CSV skeleton tables (skipping ~330 GB of raw BMP images),
caches each subject locally for instant resume, and builds the genuine N=21 benchmark tensor.
"""

import io
import ssl
import time
import zlib
import json
import struct
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

from kar_stgcn_core import so3_kabsch_align, CausalVisibilityDetector

ctx = ssl._create_unverified_context()
cache_dir = Path("LMC2_Benchmark_Dataset/01_raw_public/Dual_LMC2_2024/extracted_subject_npz")
cache_dir.mkdir(parents=True, exist_ok=True)
real_out_dir = Path("LMC2_Benchmark_Dataset/02_genuine_real_npz")
real_out_dir.mkdir(parents=True, exist_ok=True)

api_js = json.loads(Path("official_raw_sources_check.json").read_text(encoding="utf-8"))
ml2hp_zips = [f for f in api_js["ML2HP_Dataverse_API"] if f["filename"].endswith(".zip")]
ml2hp_zips = sorted(ml2hp_zips, key=lambda x: x["filename"])  # 001.zip .. 021.zip

POSE_NAMES_17 = [
    "C", "Call", "ClosedFist", "Dislike", "Four", "L", "Like", "OK",
    "One", "OpenPalm", "Rock", "Spiderman", "Spok", "Stop", "Three", "Tiger", "Two"
]


def http_range_get(url: str, byte_range: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={byte_range}"}
            )
            with urllib.request.urlopen(req, context=ctx, timeout=45) as r:
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return b""


def df_to_canonical_21(df: pd.DataFrame) -> np.ndarray:
    coords = [df[["arm_next_joint_x", "arm_next_joint_y", "arm_next_joint_z"]].to_numpy(dtype=np.float32)]
    for fg in ["thumb", "index", "middle", "ring", "pinky"]:
        for bone in ["metacarpal", "proximal", "intermediate", "distal"]:
            cols = [f"{fg}_{bone}_next_joint_x", f"{fg}_{bone}_next_joint_y", f"{fg}_{bone}_next_joint_z"]
            coords.append(df[cols].to_numpy(dtype=np.float32))
    return np.stack(coords, axis=1)  # (1000, 21, 3)


def extract_one_subject(zip_meta: dict) -> Path:
    subj_str = zip_meta["filename"].replace(".zip", "")  # '001'..'021'
    subj_id = int(subj_str)
    subj_cache = cache_dir / f"subject_{subj_str}_righthand_17poses.npz"
    if subj_cache.exists():
        print(f"  [CACHED] Subject {subj_str} already downloaded ({subj_cache.name})")
        return subj_cache

    url = f"https://edatos.consorciomadrono.es/api/access/datafile/{zip_meta['id']}"
    tail_b = http_range_get(url, "-131072")
    idx_loc = tail_b.rfind(b"PK\x06\x07")
    if idx_loc == -1:
        raise RuntimeError(f"ZIP64 locator not found for {subj_str}")
    _, z64_off, _ = struct.unpack("<IQI", tail_b[idx_loc + 4: idx_loc + 20])
    z64_b = http_range_get(url, f"{z64_off}-{z64_off + 128}")
    cd_sz, cd_off = struct.unpack("<QQ", z64_b[40:56])
    cd_b = http_range_get(url, f"{cd_off}-{cd_off + cd_sz - 1}")

    pos = 0
    csv_map = {}
    while pos + 46 <= len(cd_b) and cd_b[pos:pos + 4] == b"PK\x01\x02":
        cm, _, _, _, csz, usz, fn_l, ex_l, cm_l, _, _, _, lhoff = struct.unpack(
            "<HHHIIIHHHHHII", cd_b[pos + 10: pos + 46]
        )
        fn = cd_b[pos + 46: pos + 46 + fn_l].decode("utf-8", errors="ignore")
        ex = cd_b[pos + 46 + fn_l: pos + 46 + fn_l + ex_l]
        ep = 0
        while ep + 4 <= len(ex):
            hid, hsz = struct.unpack("<HH", ex[ep:ep + 4])
            ed = ex[ep + 4: ep + 4 + hsz]
            if hid == 0x0001:
                p = 0
                if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", ed[p:p + 8])[0]; p += 8
                if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", ed[p:p + 8])[0]; p += 8
                if lhoff == 0xFFFFFFFF: lhoff = struct.unpack("<Q", ed[p:p + 8])[0]; p += 8
            ep += 4 + hsz
        # Extract Right_Hand across all 17 poses (Horizontal & Vertical = 34 CSVs/subject -> 21*17*2 = 714 windows!)
        if fn.endswith("hand_properties.csv") and "/right_hand/" in fn.lower():
            csv_map[fn] = (cm, csz, lhoff)
        pos += 46 + fn_l + ex_l + cm_l

    def fetch_entry(item):
        fn, (cm, csz, lhoff) = item
        buf = http_range_get(url, f"{lhoff}-{lhoff + csz + 512}")
        fl, el = struct.unpack("<HH", buf[26:30])
        cdata = buf[30 + fl + el: 30 + fl + el + csz]
        raw = zlib.decompress(cdata, -zlib.MAX_WBITS) if cm == 8 else cdata
        df = pd.read_csv(io.BytesIO(raw))
        return fn, df_to_canonical_21(df)

    pose_horiz, pose_vert = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fetch_entry, it) for it in csv_map.items()]
        for ft in as_completed(futs):
            fn, arr21 = ft.result()
            parts = fn.split("/")
            pose_name = parts[2]
            dev_name = parts[3].lower()
            if "horizontal" in dev_name:
                pose_horiz[pose_name] = arr21
            elif "vertical" in dev_name:
                pose_vert[pose_name] = arr21

    horiz_stack, vert_stack, label_list = [], [], []
    for p_idx, p_name in enumerate(POSE_NAMES_17):
        # Match case-insensitively just in case a folder differs in capitalization
        h_match = next((v for k, v in pose_horiz.items() if k.lower() == p_name.lower()), None)
        v_match = next((v for k, v in pose_vert.items() if k.lower() == p_name.lower()), None)
        if h_match is not None and v_match is not None:
            T_min = min(len(h_match), len(v_match))
            horiz_stack.append(h_match[:T_min])
            vert_stack.append(v_match[:T_min])
            label_list.append(p_idx)

    np.savez_compressed(
        subj_cache,
        subject_id=subj_id,
        horiz_1000=np.stack(horiz_stack, axis=0),  # (17, 1000, 21, 3)
        vert_1000=np.stack(vert_stack, axis=0),    # (17, 1000, 21, 3)
        pose_labels=np.array(label_list, dtype=np.int64),
    )
    print(f"  [EXTRACTED] Subject {subj_str}: {len(label_list)} stereo pose trials saved ({round(subj_cache.stat().st_size/(1024**2), 2)} MB)")
    return subj_cache


def main():
    print("=" * 85)
    print(f"STEP 5.4.2: EXTRACTING ALL {len(ml2hp_zips)} SUBJECTS OF GENUINE DUAL-LMC2 (ML2HP)")
    print("=" * 85)
    t_start = time.time()
    cached_files = []
    for zm in ml2hp_zips:
        cached_files.append(extract_one_subject(zm))

    # Build deterministic 714 evaluation windows (21 subjects * 17 poses * 2 non-overlapping 60-frame windows)
    det = CausalVisibilityDetector()
    win_horiz, win_vert_aligned, win_labels, win_subjs = [], [], [], []
    subj_calib_residuals = []

    for cf in sorted(cached_files):
        with np.load(cf) as d:
            sid = int(d["subject_id"])
            H = d["horiz_1000"]   # (17, 1000, 21, 3)
            V = d["vert_1000"]    # (17, 1000, 21, 3)
            labs = d["pose_labels"]

        # Kabsch SE(3) registration per trial/subject on first 30 valid calibration frames
        trial_res = []
        for p_i in range(len(labs)):
            h_seq = H[p_i]
            v_seq = V[p_i]
            _, R_c, t_c = so3_kabsch_align(v_seq[:30].reshape(-1, 3), h_seq[:30].reshape(-1, 3))
            v_reg = (v_seq.reshape(-1, 3) @ R_c.T + t_c).reshape(v_seq.shape).astype(np.float32)

            # Calibration residual on first 30 frames (wrist-centered articulated hand alignment)
            h_rel = h_seq[:30] - h_seq[:30, 0:1, :]
            v_rel = v_reg[:30] - v_reg[:30, 0:1, :]
            cal_err = float(np.linalg.norm(v_rel - h_rel, axis=-1).mean())
            trial_res.append(cal_err)

            # Extract 2 deterministic 60-frame windows from central & oblique interaction phases (frames 200:260 and 600:660)
            for start_f in (200, 600):
                win_horiz.append(h_seq[start_f:start_f + 60])
                win_vert_aligned.append(v_reg[start_f:start_f + 60])
                win_labels.append(int(labs[p_i]))
                win_subjs.append(sid)

        subj_calib_residuals.append((sid, float(np.mean(trial_res))))

    Xh = np.stack(win_horiz, axis=0)
    Xv = np.stack(win_vert_aligned, axis=0)
    y_arr = np.array(win_labels, dtype=np.int64)
    s_arr = np.array(win_subjs, dtype=np.int64)

    out_npz = real_out_dir / "Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz"
    np.savez_compressed(
        out_npz,
        X_horiz_mm=Xh,
        X_vert_kabsch_mm=Xv,
        y=y_arr,
        subject_id=s_arr,
    )
    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    res_vals = np.array([r[1] for r in subj_calib_residuals])
    palm_mm = np.linalg.norm(Xh[:, :, 9, :] - Xh[:, :, 0, :], axis=-1)

    print("=" * 85)
    print(f"[SUCCESS] Saved Genuine Dual-LMC2 ML2HP Tensor: {out_npz} in {time.time() - t_start:.1f}s")
    print(f"  Windows Shape        : {Xh.shape} (Subjects={len(np.unique(s_arr))}, Classes={len(np.unique(y_arr))})")
    print(f"  Real Palm ||p9-p0||_2: {palm_mm.mean():.2f} +/- {palm_mm.std():.2f} mm")
    print(f"  Articulated Kabsch Residual (30f cal): {res_vals.mean():.2f} +/- {res_vals.std(ddof=1):.2f} mm (Median={np.median(res_vals):.2f} mm)")
    print(f"  SHA-256              : {sha}")
    print("=" * 85)


if __name__ == "__main__":
    main()
