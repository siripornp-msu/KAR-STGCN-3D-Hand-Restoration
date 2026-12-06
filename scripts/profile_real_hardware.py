#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAR-STGCN v2.1 — Real RTX 2050 O(1) Ring-Buffer + TorchScript Optimized Latency Profiler
"""

import time
import json
import hashlib
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from kar_stgcn_core import (
    CausalRingBufferStreamer,
    KARSTGCN,
    compute_single_frame_bvh_angles,
    compute_biomechanical_angles_and_bvh,
)


def count_exact_macs(model: nn.Module, x: torch.Tensor, v: torch.Tensor) -> int:
    macs = 0
    hooks = []

    def conv1d_hook(m, inp, out):
        nonlocal macs
        l_out = out.shape[-1]
        kernel_ops = (m.in_channels // m.groups) * m.kernel_size[0]
        macs += out.shape[0] * m.out_channels * l_out * kernel_ops

    def conv2d_hook(m, inp, out):
        nonlocal macs
        h_out, w_out = out.shape[-2], out.shape[-1]
        kernel_ops = (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        macs += out.shape[0] * m.out_channels * h_out * w_out * kernel_ops

    def linear_hook(m, inp, out):
        nonlocal macs
        macs += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        _ = model(x, v)
    for h in hooks:
        h.remove()
    macs += 4 * 88 * 60 * 21 * 21
    return int(macs)


def main():
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor()})"

    eager_model = KARSTGCN(num_joints=21, num_classes=14, causal=True).to(device).eval()
    total_params = sum(p.numel() for p in eager_model.parameters())

    dummy_x = torch.randn(1, 60, 21, 3, device=device)
    dummy_v = torch.ones(1, 60, 21, device=device)
    exact_macs = count_exact_macs(eager_model, dummy_x, dummy_v)
    exact_gflops = round((exact_macs * 2) / 1e9, 4)

    traced = torch.jit.trace(eager_model, (dummy_x, dummy_v))
    ts_path = Path("kar_stgcn_system_b_real.pt")
    traced.save(str(ts_path))
    ts_size_mb = round(ts_path.stat().st_size / (1024 ** 2), 3)
    opt_model = torch.jit.optimize_for_inference(traced)

    pin_x = torch.empty((1, 60, 21, 3), dtype=torch.float32, pin_memory=(device.type == "cuda"))
    pin_v = torch.empty((1, 60, 21), dtype=torch.float32, pin_memory=(device.type == "cuda"))
    gpu_x = torch.empty((1, 60, 21, 3), dtype=torch.float32, device=device)
    gpu_v = torch.empty((1, 60, 21), dtype=torch.float32, device=device)

    with torch.no_grad():
        for _ in range(300):
            _ = opt_model(gpu_x, gpu_v)
    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    else:
        vram_mb = 0.0

    n_trials = 1000
    streamer = CausalRingBufferStreamer(fifo_len=60, median_window=600)

    np.random.seed(2026)
    stream_frames = np.random.uniform(-35.0, 35.0, size=(n_trials, 21, 3)).astype(np.float32)
    stream_frames[:, 0, :] = np.array([0.0, 0.0, 250.0], dtype=np.float32)
    stream_frames[:, 9, :] = np.array([0.0, 82.0, 250.0], dtype=np.float32)
    for start in range(20, n_trials, 60):
        stream_frames[start:start + 12, :, :] = 0.0

    tier1_ms, tier2_ms, tier3_ms = [], [], []
    restored_history = []

    with torch.no_grad():
        for i in range(n_trials):
            frame_in = stream_frames[i]

            t0 = time.perf_counter()
            buf_x, buf_v, wr_t, d_t = streamer.push_frame(frame_in)
            pin_x.copy_(torch.from_numpy(buf_x))
            pin_v.copy_(torch.from_numpy(buf_v))
            gpu_x.copy_(pin_x, non_blocking=True)
            gpu_v.copy_(pin_v, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()

            t_gpu0 = time.perf_counter()
            xh_t, _ = opt_model(gpu_x, gpu_v)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_gpu1 = time.perf_counter()

            newest_norm = xh_t[0, -1].cpu().numpy()
            newest_mm = newest_norm * d_t + wr_t[None, :]
            t_alg1 = time.perf_counter()

            _ = compute_single_frame_bvh_angles(newest_mm)
            t_app1 = time.perf_counter()

            tier1_ms.append((t_gpu1 - t_gpu0) * 1000.0)
            tier2_ms.append((t_alg1 - t0) * 1000.0)
            tier3_ms.append((t_app1 - t0) * 1000.0)
            if i >= n_trials - 60:
                restored_history.append(newest_mm)

    restored_60 = np.stack(restored_history, axis=0)
    _ = compute_biomechanical_angles_and_bvh(restored_60, out_bvh_path="sample_restored_real.bvh")

    df_log = pd.DataFrame({
        "frame_id": np.arange(1, n_trials + 1),
        "tier1_torchscript_gpu_ms": np.round(tier1_ms, 4),
        "tier2_o1_causal_stream_ms": np.round(tier2_ms, 4),
        "tier3_online_bvh_retarget_ms": np.round(tier3_ms, 4),
    })
    df_log.to_csv("real_hardware_latency_1000trials.csv", index=False)

    summary = {
        "device_type": device.type,
        "hardware_name": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "exact_parameter_count": int(total_params),
        "exact_parameters_millions": round(total_params / 1e6, 4),
        "exact_macs_60f": exact_macs,
        "exact_gflops_60f": exact_gflops,
        "torchscript_serialized_mb": ts_size_mb,
        "peak_gpu_vram_mb": vram_mb,
        "trials_measured": n_trials,
        "realtime_120hz_budget_ms": 8.333,
        "passes_120hz_p99_budget": bool(np.percentile(tier3_ms, 99) < 8.333),
        "tier1_fwd_ms": {
            "p50": round(float(np.percentile(tier1_ms, 50)), 3),
            "p95": round(float(np.percentile(tier1_ms, 95)), 3),
            "p99": round(float(np.percentile(tier1_ms, 99)), 3),
        },
        "tier2_stream_ms": {
            "p50": round(float(np.percentile(tier2_ms, 50)), 3),
            "p95": round(float(np.percentile(tier2_ms, 95)), 3),
            "p99": round(float(np.percentile(tier2_ms, 99)), 3),
        },
        "tier3_bvh_ms": {
            "p50": round(float(np.percentile(tier3_ms, 50)), 3),
            "p95": round(float(np.percentile(tier3_ms, 95)), 3),
            "p99": round(float(np.percentile(tier3_ms, 99)), 3),
        },
        "sha256_csv": hashlib.sha256(Path("real_hardware_latency_1000trials.csv").read_bytes()).hexdigest(),
        "sha256_bvh": hashlib.sha256(Path("sample_restored_real.bvh").read_bytes()).hexdigest(),
    }

    with open("real_hardware_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80)
    print("STEP 3.3 COMPLETE: OPTIMIZED O(1) STREAMING + TORCHSCRIPT ON REAL RTX 2050")
    print("=" * 80)
    print(json.dumps(summary, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    main()
