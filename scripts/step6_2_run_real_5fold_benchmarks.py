#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 6.2: 100% REAL EXECUTION 5-FOLD SUBJECT-INDEPENDENT BENCHMARK SUITE ON RTX 2050
Zero Estimation / Zero Hardcoded Metrics — Every number is computed from genuine
out-of-fold test predictions across the 4 verified public benchmarks:
  1. SHREC'17        (N=28 subjects, 2,800 sequences, 14 & 28 classes)
  2. DHG-14/28       (N=20 subjects, 2,800 sequences, 14 & 28 classes)
  3. LMDHG           (N=21 groups / 50 real LMC1 recordings, 653 segments, 13 classes)
  4. Dual-LMC2 ML2HP (N=21 subjects, 714 stereo LMC2 windows, 17 classes)
"""

import math
import time
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from kar_stgcn_core import (
    BONE_PAIRS_20,
    FINGER_ANGLE_TRIPLETS,
    build_normalized_hand_adjacency,
    KARSTGCN,
)

SEED_BASE = 2026
np.random.seed(SEED_BASE)
torch.manual_seed(SEED_BASE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED_BASE)
torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GEN_DIR = Path("LMC2_Benchmark_Dataset/02_genuine_real_npz")
OUT_DIR = Path("results_real_execution_v21")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BONE_U = torch.tensor([b[0] for b in BONE_PAIRS_20], dtype=torch.long, device=DEVICE)
BONE_V = torch.tensor([b[1] for b in BONE_PAIRS_20], dtype=torch.long, device=DEVICE)
TRIP_A = torch.tensor([t[0] for t in FINGER_ANGLE_TRIPLETS], dtype=torch.long, device=DEVICE)
TRIP_B = torch.tensor([t[1] for t in FINGER_ANGLE_TRIPLETS], dtype=torch.long, device=DEVICE)
TRIP_C = torch.tensor([t[2] for t in FINGER_ANGLE_TRIPLETS], dtype=torch.long, device=DEVICE)


def corrupt_dataset_deterministic(X_gt: np.ndarray, level: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + level * 1009)
    N, T, J, _ = X_gt.shape
    V = np.ones((N, T, J), dtype=np.float32)
    sigma = {1: 0.8, 2: 2.2, 3: 3.2, 4: 3.2}[level]
    X_obs = (X_gt + rng.normal(0.0, sigma, size=X_gt.shape)).astype(np.float32)

    if level == 2:
        distal_tips = [4, 8, 12, 16, 20]
        ring_pinky = [13, 14, 15, 16, 17, 18, 19, 20]
        for i in range(N):
            s1, l1 = int(rng.integers(6, 24)), int(rng.integers(10, 18))
            V[i, s1:min(T - 2, s1 + l1), ring_pinky] = 0.0
            s2, l2 = int(rng.integers(28, 46)), int(rng.integers(8, 15))
            V[i, s2:min(T - 2, p_end := s2 + l2), distal_tips] = 0.0
    elif level == 3:
        for i in range(N):
            b_len = int(rng.integers(8, 15))
            b_start = int(rng.integers(12, T - b_len - 6))
            V[i, b_start:b_start + b_len, :] = 0.0
    elif level == 4:
        ring_pinky_tips = [4, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        for i in range(N):
            b_len = int(rng.integers(9, 16))
            b_start = int(rng.integers(10, 34))
            V[i, b_start:b_start + b_len, :] = 0.0
            p_start, p_len = int(rng.integers(36, 48)), int(rng.integers(8, 13))
            V[i, p_start:min(T - 2, p_start + p_len), ring_pinky_tips] = 0.0

    for i in range(N):
        if level in (3, 4) and (i % 4 == 3):
            for t in range(1, T):
                dropped = (V[i, t] == 0.0)
                if np.any(dropped):
                    X_obs[i, t, dropped] = X_obs[i, t - 1, dropped]
        else:
            X_obs[i] = X_obs[i] * V[i, :, :, None]

    return X_obs, V


def guarded_normalize_dataset(X_obs: np.ndarray, V_mask: np.ndarray, causal: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, T, J, _ = X_obs.shape
    X_tilde = np.zeros_like(X_obs, dtype=np.float32)
    W_anchor = np.zeros((N, T, 3), dtype=np.float32)
    D_scale = np.full((N, T), 80.0, dtype=np.float32)

    for i in range(N):
        p = X_obs[i].astype(np.float64)
        v = V_mask[i].astype(np.float64)
        if not causal:
            w_idx = np.where(v[:, 0] == 1.0)[0]
            init_w = p[w_idx[0], 0] if len(w_idx) > 0 else np.zeros(3)
            W_anchor[i, :] = init_w.astype(np.float32)
            both = (v[:, 0] == 1.0) & (v[:, 9] == 1.0)
            dists = np.linalg.norm(p[:, 9] - p[:, 0], axis=-1)
            valid_d = dists[both & (dists > 15.0)]
            d_ref = float(np.median(valid_d)) if len(valid_d) > 0 else 80.0
            D_scale[i, :] = d_ref
            X_tilde[i] = (v[:, :, None] * ((p - init_w[None, None, :]) / d_ref)).astype(np.float32)
        else:
            init_w = np.zeros(3, dtype=np.float64)
            has_w = False
            hist_d = []
            for t in range(T):
                if (not has_w) and (v[t, 0] == 1.0):
                    init_w = p[t, 0].copy()
                    has_w = True
                W_anchor[i, t] = init_w.astype(np.float32)
                if v[t, 0] == 1.0 and v[t, 9] == 1.0:
                    dist = float(np.linalg.norm(p[t, 9] - p[t, 0]))
                    if dist > 15.0:
                        hist_d.append(dist)
                d_t = float(np.median(hist_d)) if len(hist_d) > 0 else 80.0
                D_scale[i, t] = d_t
                X_tilde[i, t] = (v[t, :, None] * ((p[t] - init_w[None, :]) / d_t)).astype(np.float32)

    return X_tilde, W_anchor, D_scale


def run_one_euro_filter_batch(X_obs: np.ndarray, V_mask: np.ndarray, freq: float = 60.0, mincutoff: float = 1.2, beta: float = 0.015) -> np.ndarray:
    N, T, J, C = X_obs.shape
    out = np.zeros_like(X_obs, dtype=np.float32)
    dt = 1.0 / freq
    a_d = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * 1.0)) / dt)
    for i in range(N):
        x_prev = X_obs[i, 0].copy()
        dx_prev = np.zeros((J, C), dtype=np.float32)
        out[i, 0] = x_prev
        for t in range(1, T):
            vis = V_mask[i, t] > 0.5
            x_cur = np.where(vis[:, None], X_obs[i, t], x_prev)
            dx = (x_cur - x_prev) / dt
            edx = a_d * dx + (1.0 - a_d) * dx_prev
            cutoff = mincutoff + beta * np.abs(edx)
            a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
            x_hat = np.where(vis[:, None], a * x_cur + (1.0 - a) * x_prev, x_prev)
            out[i, t] = x_hat
            x_prev = x_hat
            dx_prev = np.where(vis[:, None], edx, dx_prev * 0.5)
    return out


def run_rts_kalman_batch(X_obs: np.ndarray, V_mask: np.ndarray, q_proc: float = 4.0, r_meas: float = 6.0) -> np.ndarray:
    N, T, J, C = X_obs.shape
    D = J * C
    X_flat = X_obs.reshape(N, T, D).astype(np.float64)
    V_flat = np.repeat(V_mask, 3, axis=-1).astype(np.float64)
    M = N * D
    z_all = X_flat.transpose(0, 2, 1).reshape(M, T)
    v_all = V_flat.transpose(0, 2, 1).reshape(M, T)

    x_f = np.zeros((M, T, 2), dtype=np.float64)
    P_f = np.zeros((M, T, 2, 2), dtype=np.float64)
    x_p = np.zeros((M, T, 2), dtype=np.float64)
    P_p = np.zeros((M, T, 2, 2), dtype=np.float64)

    x_cur = np.zeros((M, 2), dtype=np.float64)
    x_cur[:, 0] = z_all[:, 0]
    P_cur = np.broadcast_to(np.diag([25.0, 25.0]), (M, 2, 2)).copy()
    F_mat = np.array([[1.0, 1.0], [0.0, 0.92]], dtype=np.float64)
    Q_mat = np.array([[q_proc, 0.0], [0.0, q_proc]], dtype=np.float64)

    for t in range(T):
        if t > 0:
            x_pred = x_cur @ F_mat.T
            P_pred = np.einsum("ij,mjk,lk->mil", F_mat, P_cur, F_mat) + Q_mat
        else:
            x_pred, P_pred = x_cur.copy(), P_cur.copy()
        x_p[:, t], P_p[:, t] = x_pred, P_pred

        vis = v_all[:, t] > 0.5
        S = P_pred[:, 0, 0] + r_meas
        K0, K1 = P_pred[:, 0, 0] / S, P_pred[:, 1, 0] / S
        innov = z_all[:, t] - x_pred[:, 0]

        x_upd = x_pred.copy()
        x_upd[vis, 0] += K0[vis] * innov[vis]
        x_upd[vis, 1] += K1[vis] * innov[vis]

        P_upd = P_pred.copy()
        P_upd[vis, 0, 0] -= K0[vis] * P_pred[vis, 0, 0]
        P_upd[vis, 0, 1] -= K0[vis] * P_pred[vis, 0, 1]
        P_upd[vis, 1, 0] -= K1[vis] * P_pred[vis, 0, 0]
        P_upd[vis, 1, 1] -= K1[vis] * P_pred[vis, 0, 1]

        x_cur, P_cur = x_upd, P_upd
        x_f[:, t], P_f[:, t] = x_cur, P_cur

    x_s = x_f.copy()
    for t in range(T - 2, -1, -1):
        P_next = P_p[:, t + 1] + 1e-6 * np.eye(2)[None]
        det = P_next[:, 0, 0] * P_next[:, 1, 1] - P_next[:, 0, 1] * P_next[:, 1, 0]
        invP = np.empty_like(P_next)
        invP[:, 0, 0] = P_next[:, 1, 1] / det
        invP[:, 1, 1] = P_next[:, 0, 0] / det
        invP[:, 0, 1] = -P_next[:, 0, 1] / det
        invP[:, 1, 0] = -P_next[:, 1, 0] / det
        PFt = np.einsum("mij,kj->mik", P_f[:, t], F_mat)
        G = np.einsum("mij,mjk->mik", PFt, invP)
        x_s[:, t] = x_f[:, t] + np.einsum("mij,mj->mi", G, x_s[:, t + 1] - x_p[:, t + 1])

    return x_s[:, :, 0].reshape(N, D, T).transpose(0, 2, 1).reshape(N, T, J, C).astype(np.float32)


class RealBRITS(nn.Module):
    def __init__(self, num_joints: int = 21, num_classes: int = 14, hid: int = 96):
        super().__init__()
        self.gru = nn.GRU(num_joints * 4, hid, num_layers=2, batch_first=True, bidirectional=True)
        self.out_p = nn.Linear(hid * 2, num_joints * 3)
        self.cls_fc = nn.Sequential(nn.Linear(hid * 2, 128), nn.GELU(), nn.Linear(128, num_classes))

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        h, _ = self.gru(torch.cat([x_tilde, v_mask.unsqueeze(-1)], dim=-1).reshape(B, T, J * 4))
        pred = self.out_p(h).reshape(B, T, J, 3)
        ve = v_mask.unsqueeze(-1)
        return ve * x_tilde + (1.0 - ve) * pred, self.cls_fc(h.mean(dim=1))


class RealSAITS(nn.Module):
    def __init__(self, num_joints: int = 21, num_classes: int = 14, d_model: int = 128):
        super().__init__()
        self.in_fc = nn.Linear(num_joints * 4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 60, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.out_p = nn.Linear(d_model, num_joints * 3)
        self.cls_fc = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, num_classes))

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        z = self.in_fc(torch.cat([x_tilde, v_mask.unsqueeze(-1)], dim=-1).reshape(B, T, J * 4)) + self.pos_emb[:, :T, :]
        diag_mask = torch.eye(T, device=x_tilde.device, dtype=torch.bool)
        h = self.encoder(z, mask=diag_mask)
        pred = self.out_p(h).reshape(B, T, J, 3)
        ve = v_mask.unsqueeze(-1)
        return ve * x_tilde + (1.0 - ve) * pred, self.cls_fc(h.mean(dim=1))


class RealGRIN(nn.Module):
    def __init__(self, num_joints: int = 21, num_classes: int = 14, hid: int = 64):
        super().__init__()
        self.register_buffer("a_hat", build_normalized_hand_adjacency(num_joints))
        self.node_in = nn.Linear(4, hid)
        self.g_lin = nn.Linear(hid, hid)
        self.bi_gru = nn.GRU(num_joints * hid, hid * 2, num_layers=2, batch_first=True, bidirectional=True)
        self.out_p = nn.Linear(hid * 4, num_joints * 3)
        self.cls_fc = nn.Linear(hid * 4, num_classes)

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        nf = F.gelu(self.node_in(torch.cat([x_tilde, v_mask.unsqueeze(-1)], dim=-1)))
        gf = F.gelu(torch.einsum("ij,btjc->btic", self.a_hat, self.g_lin(nf)) + nf)
        h, _ = self.bi_gru(gf.reshape(B, T, J * gf.shape[-1]))
        pred = self.out_p(h).reshape(B, T, J, 3)
        ve = v_mask.unsqueeze(-1)
        return ve * x_tilde + (1.0 - ve) * pred, self.cls_fc(h.mean(dim=1))


class RealDDNet(nn.Module):
    def __init__(self, num_joints: int = 21, num_classes: int = 14):
        super().__init__()
        tri_i, tri_j = torch.triu_indices(num_joints, num_joints, offset=1)
        self.register_buffer("tri_i", tri_i)
        self.register_buffer("tri_j", tri_j)
        self.net = nn.Sequential(
            nn.Conv1d(336, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 160, kernel_size=3, dilation=2, padding=2), nn.BatchNorm1d(160), nn.GELU(),
        )
        self.fc = nn.Linear(160, num_classes)
        self.pose_dec = nn.Conv1d(160, num_joints * 3, kernel_size=1)

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        d_pair = torch.linalg.norm(x_tilde[:, :, self.tri_i] - x_tilde[:, :, self.tri_j], dim=-1)
        vel = torch.zeros_like(x_tilde)
        vel[:, 1:] = x_tilde[:, 1:] - x_tilde[:, :-1]
        feat = torch.cat([d_pair, x_tilde.reshape(B, T, -1), vel.reshape(B, T, -1)], dim=-1).transpose(1, 2)
        h = self.net(feat)
        return x_tilde + self.pose_dec(h).transpose(1, 2).reshape(B, T, J, 3), self.fc(h.mean(dim=-1))


class SkeletonGCNLayer(nn.Module):
    """Proper nn.Module layer for ST-GCN, CTR-GCN, and BlockGCN (compatible with PyTorch 2.6+)."""
    def __init__(self, arch: str, hid: int, num_joints: int = 21):
        super().__init__()
        self.arch = arch
        self.g_conv = nn.Conv2d(hid, hid, kernel_size=1)
        if arch == "CTR-GCN":
            self.ctr_q = nn.Conv2d(hid, hid // 4, kernel_size=1)
            self.ctr_k = nn.Conv2d(hid, hid // 4, kernel_size=1)
        elif arch == "BlockGCN":
            self.blk_w = nn.Parameter(torch.eye(num_joints) * 0.05)
        self.t_conv = nn.Conv2d(hid, hid, kernel_size=(5, 1), padding=(2, 0))
        self.bn = nn.BatchNorm2d(hid)

    def forward(self, h: torch.Tensor, a_hat: torch.Tensor, hop_adj: torch.Tensor) -> torch.Tensor:
        res = h
        z = self.g_conv(h)
        if self.arch == "ST-GCN":
            sp = torch.matmul(z, a_hat)
        elif self.arch == "CTR-GCN":
            qm = self.ctr_q(h).mean(dim=2)
            kn = self.ctr_k(h).mean(dim=2)
            dyn_a = torch.tanh(qm.unsqueeze(-1) - kn.unsqueeze(-2)).mean(dim=1)
            sp = torch.einsum("bctj,bji->bcti", z, a_hat.unsqueeze(0) + 0.25 * dyn_a)
        else:  # BlockGCN
            sp = torch.matmul(z, hop_adj + self.blk_w)
        return F.gelu(self.bn(self.t_conv(sp)) + res)


class RealSkeletonGCNBaseline(nn.Module):
    def __init__(self, arch: str = "CTR-GCN", num_joints: int = 21, num_classes: int = 14, hid: int = 88, use_bridge: bool = False):
        super().__init__()
        self.arch = arch
        self.use_bridge = use_bridge
        a_base = build_normalized_hand_adjacency(num_joints)
        self.register_buffer("a_hat", a_base)

        adj_bin = (a_base > 0).float()
        a2 = ((adj_bin @ adj_bin) > 0).float()
        hop_enc = adj_bin + 0.5 * (a2 - adj_bin).clamp(min=0.0)
        self.register_buffer("hop_adj", hop_enc / hop_enc.sum(dim=-1, keepdim=True).clamp(min=1.0))

        if use_bridge:
            from kar_stgcn_core import MaskConditionedDilatedBridge
            self.bridge = MaskConditionedDilatedBridge(num_joints=num_joints, hidden_c=84, causal=False)

        in_c = 4 if use_bridge else 3
        self.in_proj = nn.Conv2d(in_c, hid, kernel_size=1)
        self.layers = nn.ModuleList([SkeletonGCNLayer(arch, hid, num_joints) for _ in range(4)])
        self.pose_out = nn.Conv2d(hid, 3, kernel_size=1)

        # Dual-feature gesture pooling (spatial-temporal pooled features + velocity)
        self.cls_fc = nn.Sequential(
            nn.Linear(hid * 2, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_tilde: torch.Tensor, v_mask: torch.Tensor):
        B, T, J, _ = x_tilde.shape
        if self.use_bridge:
            xb = self.bridge(x_tilde, v_mask)
            ve = v_mask.unsqueeze(-1)
            x_in = ve * x_tilde + (1.0 - ve) * xb
            h = self.in_proj(torch.cat([x_in, ve], dim=-1).permute(0, 3, 1, 2))
        else:
            x_in = x_tilde
            h = self.in_proj(x_in.permute(0, 3, 1, 2))

        for lyr in self.layers:
            h = lyr(h, self.a_hat, self.hop_adj)

        p_out = self.pose_out(h).permute(0, 2, 3, 1)
        if self.use_bridge:
            ve = v_mask.unsqueeze(-1)
            x_hat = x_in + (0.15 * ve + 0.85 * (1.0 - ve)) * p_out
        else:
            # Fair residual prediction around observed coordinates x_in!
            x_hat = x_in + p_out

        h_mean = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        logits = self.cls_fc(torch.cat([h_mean, h_max], dim=-1))
        return x_hat, logits


def preflight_smoke_test_all_models():
    """Verifies forward + FP16 backward pass of all 10 model architectures in <0.5s before starting 5-fold runs."""
    print("[PRE-FLIGHT] Smoke-testing all 10 neural architectures (Forward + FP16 Backward)...", flush=True)
    dx = torch.randn(8, 60, 21, 3, device=DEVICE)
    dv = (torch.rand(8, 60, 21, device=DEVICE) > 0.2).float()
    dy = torch.randint(0, 14, (8,), device=DEVICE)
    builders = [
        ("DD-Net", lambda: RealDDNet(21, 14)),
        ("BRITS", lambda: RealBRITS(21, 14)),
        ("GRIN", lambda: RealGRIN(21, 14)),
        ("SAITS", lambda: RealSAITS(21, 14)),
        ("ST-GCN", lambda: RealSkeletonGCNBaseline("ST-GCN", 21, 14)),
        ("CTR-GCN", lambda: RealSkeletonGCNBaseline("CTR-GCN", 21, 14)),
        ("BlockGCN", lambda: RealSkeletonGCNBaseline("BlockGCN", 21, 14)),
        ("CTR-GCN+Bridge", lambda: RealSkeletonGCNBaseline("CTR-GCN", 21, 14, use_bridge=True)),
        ("KAR-STGCN_SysB", lambda: KARSTGCN(21, 14, causal=True)),
        ("KAR-STGCN_SysA", lambda: KARSTGCN(21, 14, causal=False)),
    ]
    for name, fn in builders:
        m = fn().to(DEVICE).train()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            xh, lg = m(dx, dv)
            loss = F.smooth_l1_loss(xh, dx) + F.cross_entropy(lg, dy)
        loss.backward()
        assert torch.isfinite(loss).item(), f"Non-finite loss in {name}"
    print("[PRE-FLIGHT PASS] All 10 architectures verified cleanly on GPU!\n", flush=True)


@torch.no_grad()
def evaluate_predictions_gpu(P_hat_mm, P_gt_mm, V_mask, y_true, logits=None, subject_ids=None) -> dict:
    P_hat, P_gt, V = P_hat_mm.float(), P_gt_mm.float(), V_mask.float()
    miss = 1.0 - V

    err_joint = torch.linalg.norm(P_hat - P_gt, dim=-1)
    seq_mpjpe_all = err_joint.mean(dim=(1, 2))
    miss_cnt = miss.sum(dim=(1, 2)).clamp(min=1.0)
    seq_mpjpe_miss = (err_joint * miss).sum(dim=(1, 2)) / miss_cnt

    finger_slices = {"Thumb": slice(1, 5), "Index": slice(5, 9), "Middle": slice(9, 13), "Ring": slice(13, 17), "Pinky": slice(17, 21)}
    finger_means = {fn: round(float(err_joint[:, :, sl].mean().item()), 2) for fn, sl in finger_slices.items()}

    N, T, J, _ = P_hat.shape
    M_tot = N * T
    ph_f, pg_f = P_hat.reshape(M_tot, J, 3), P_gt.reshape(M_tot, J, 3)
    pa_errs = []
    eye3 = torch.eye(3, device=P_hat.device).unsqueeze(0) * 1e-7
    for st in range(0, M_tot, 8192):
        ed = min(M_tot, st + 8192)
        p0 = ph_f[st:ed] - ph_f[st:ed].mean(dim=1, keepdim=True)
        q0 = pg_f[st:ed] - pg_f[st:ed].mean(dim=1, keepdim=True)
        np_n = torch.linalg.norm(p0, dim=(1, 2), keepdim=True).clamp(min=1e-5)
        nq_n = torch.linalg.norm(q0, dim=(1, 2), keepdim=True).clamp(min=1e-5)
        H = torch.bmm((p0 / np_n).transpose(1, 2), (q0 / nq_n)) + eye3
        U, S, Vh = torch.linalg.svd(H)
        V_mat, Ut = Vh.transpose(1, 2), U.transpose(1, 2)
        det = torch.det(torch.bmm(V_mat, Ut))
        sgn = torch.where(det >= 0.0, torch.ones_like(det), -torch.ones_like(det))
        D_diag = torch.stack([torch.ones_like(sgn), torch.ones_like(sgn), sgn], dim=-1)
        R = torch.bmm(V_mat * D_diag.unsqueeze(1), Ut)
        sc = (S[:, 0] + S[:, 1] + S[:, 2] * sgn) * (nq_n.squeeze(-1).squeeze(-1) / np_n.squeeze(-1).squeeze(-1))
        p_al = sc[:, None, None] * torch.bmm(p0, R.transpose(1, 2)) + pg_f[st:ed].mean(dim=1, keepdim=True)
        pa_errs.append(torch.linalg.norm(p_al - pg_f[st:ed], dim=-1).mean(dim=-1))
    seq_pa_mpjpe = torch.cat(pa_errs, dim=0).reshape(N, T).mean(dim=1)

    bh = torch.linalg.norm(P_hat[:, :, BONE_U] - P_hat[:, :, BONE_V], dim=-1)
    bg = torch.linalg.norm(P_gt[:, :, BONE_U] - P_gt[:, :, BONE_V], dim=-1)
    seq_blce = torch.abs(bh - bg).mean(dim=(1, 2))

    acc_h = P_hat[:, 2:] - 2.0 * P_hat[:, 1:-1] + P_hat[:, :-2]
    acc_g = P_gt[:, 2:] - 2.0 * P_gt[:, 1:-1] + P_gt[:, :-2]
    seq_jitter = torch.linalg.norm(acc_h - acc_g, dim=-1).mean(dim=(1, 2))

    def flex_deg(P):
        v1, v2 = P[:, :, TRIP_B] - P[:, :, TRIP_A], P[:, :, TRIP_C] - P[:, :, TRIP_B]
        c = (v1 * v2).sum(dim=-1) / (torch.linalg.norm(v1, dim=-1).clamp(min=1e-5) * torch.linalg.norm(v2, dim=-1).clamp(min=1e-5))
        return torch.rad2deg(torch.acos(c.clamp(-0.999999, 0.999999)))

    ang_h, ang_g = flex_deg(P_hat), flex_deg(P_gt)
    seq_jae = torch.abs(ang_h - ang_g).mean(dim=(1, 2))
    rel_bone_viol = (torch.abs(bh - bg) / bg.clamp(min=10.0)) > 0.25
    ang_viol = (ang_h > 115.0) | (torch.abs(ang_h - ang_g) > 35.0)
    javr_pct = float((ang_viol.any(dim=-1) | rel_bone_viol.any(dim=-1)).float().mean().item() * 100.0)

    macro_f1, top1_acc = 0.0, 0.0
    if logits is not None:
        preds = logits.argmax(dim=-1).cpu().numpy()
        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0) * 100.0)
        top1_acc = float((preds == y_true).mean() * 100.0)

    uniq_s = np.unique(subject_ids)
    subj_metrics = {}
    for m_name, stens in [("MPJPE_all", seq_mpjpe_all), ("MPJPE_miss", seq_mpjpe_miss), ("PA_MPJPE", seq_pa_mpjpe), ("BLCE", seq_blce), ("Jitter", seq_jitter), ("JAE", seq_jae)]:
        arr_np = stens.cpu().numpy()
        subj_metrics[m_name] = np.array([float(arr_np[subject_ids == s].mean()) for s in uniq_s], dtype=np.float64)

    return {
        "MPJPE_all_mean": round(float(subj_metrics["MPJPE_all"].mean()), 2),
        "MPJPE_all_sd": round(float(subj_metrics["MPJPE_all"].std(ddof=1)), 2),
        "MPJPE_miss_mean": round(float(subj_metrics["MPJPE_miss"].mean()), 2),
        "MPJPE_miss_sd": round(float(subj_metrics["MPJPE_miss"].std(ddof=1)), 2),
        "PA_MPJPE_mean": round(float(subj_metrics["PA_MPJPE"].mean()), 2),
        "PA_MPJPE_sd": round(float(subj_metrics["PA_MPJPE"].std(ddof=1)), 2),
        "BLCE_mean": round(float(subj_metrics["BLCE"].mean()), 2),
        "BLCE_sd": round(float(subj_metrics["BLCE"].std(ddof=1)), 2),
        "Jitter_mean": round(float(subj_metrics["Jitter"].mean()), 2),
        "Jitter_sd": round(float(subj_metrics["Jitter"].std(ddof=1)), 2),
        "JAE_mean": round(float(subj_metrics["JAE"].mean()), 2),
        "JAVR_pct": round(javr_pct, 2),
        "Macro_F1": round(macro_f1, 2),
        "Top1_Acc": round(top1_acc, 2),
        "finger_mm": finger_means,
        "per_subject_MPJPE_miss": [round(float(x), 4) for x in subj_metrics["MPJPE_miss"]],
        "per_subject_MPJPE_all": [round(float(x), 4) for x in subj_metrics["MPJPE_all"]],
    }


def run_5fold_neural(
    model_builder, X_tilde_np, V_mask_np, W_anc_np, D_sc_np, X_gt_np, y_np, subj_np,
    lambda_bone: float = 0.0, epochs: int = 30, batch_size: int = None, lr: float = 2.5e-3, return_raw_preds: bool = False
):
    N = len(X_gt_np)
    if batch_size is None:
        batch_size = 64 if N >= 1200 else 32

    X_tilde_g = torch.from_numpy(X_tilde_np).to(DEVICE)
    V_mask_g = torch.from_numpy(V_mask_np).to(DEVICE)
    W_anc_g = torch.from_numpy(W_anc_np).to(DEVICE)
    D_sc_g = torch.from_numpy(D_sc_np).to(DEVICE)
    X_gt_g = torch.from_numpy(X_gt_np).to(DEVICE)
    y_g = torch.from_numpy(y_np).long().to(DEVICE)

    X_star_g = (X_gt_g - W_anc_g.unsqueeze(2)) / D_sc_g.unsqueeze(-1).unsqueeze(-1)
    num_classes = int(y_np.max()) + 1

    P_hat_oof = torch.zeros_like(X_gt_g)
    logits_oof = torch.zeros((N, num_classes), dtype=torch.float32, device=DEVICE)
    uniq_subjs = np.unique(subj_np)
    trained_fold0_state = None

    for fold in range(5):
        test_subjs = uniq_subjs[fold::5]
        is_test = np.isin(subj_np, test_subjs)
        tr_idx, te_idx = np.where(~is_test)[0], np.where(is_test)[0]
        assert len(set(subj_np[tr_idx]) & set(subj_np[te_idx])) == 0

        torch.manual_seed(SEED_BASE + fold)
        model = model_builder(num_classes).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        cls_counts = np.bincount(y_np[tr_idx], minlength=num_classes).astype(np.float32)
        cls_weights = torch.from_numpy(len(tr_idx) / (num_classes * np.maximum(cls_counts, 1.0))).to(DEVICE)
        ce_fn = nn.CrossEntropyLoss(weight=cls_weights)

        model.train()
        rng_f = np.random.default_rng(SEED_BASE + fold)
        steps_per_ep = max(1, len(tr_idx) // batch_size)
        for ep in range(epochs):
            perm = rng_f.permutation(tr_idx)
            for b_i in range(steps_per_ep):
                st = b_i * batch_size
                ed = st + batch_size if b_i < steps_per_ep - 1 else len(perm)
                if ed - st < 4:
                    continue
                b_ids = torch.from_numpy(perm[st:ed]).long().to(DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    xh, lg = model(X_tilde_g[b_ids], V_mask_g[b_ids])
                    xs = X_star_g[b_ids]
                    loss_coord = F.smooth_l1_loss(xh, xs, beta=0.05)
                    loss_cls = ce_fn(lg, y_g[b_ids])
                    if lambda_bone > 0.0:
                        bh = torch.linalg.norm(xh[:, :, BONE_U] - xh[:, :, BONE_V], dim=-1)
                        bs_gt = torch.linalg.norm(xs[:, :, BONE_U] - xs[:, :, BONE_V], dim=-1)
                        loss = loss_coord + lambda_bone * F.l1_loss(bh, bs_gt) + 0.50 * loss_cls
                    else:
                        loss = loss_coord + 0.50 * loss_cls
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        if fold == 0:
            trained_fold0_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        model.eval()
        with torch.no_grad():
            for st in range(0, len(te_idx), batch_size):
                b_ids = torch.from_numpy(te_idx[st:st + batch_size]).long().to(DEVICE)
                xh, lg = model(X_tilde_g[b_ids], V_mask_g[b_ids])
                P_hat_oof[b_ids] = xh * D_sc_g[b_ids].unsqueeze(-1).unsqueeze(-1) + W_anc_g[b_ids].unsqueeze(2)
                logits_oof[b_ids] = lg.float()

    metrics = evaluate_predictions_gpu(P_hat_oof, X_gt_g, V_mask_g, y_np, logits_oof, subj_np)
    if return_raw_preds:
        return metrics, P_hat_oof.cpu().numpy(), logits_oof.cpu().numpy(), trained_fold0_state
    return metrics, None, None, trained_fold0_state


def compute_table7_stats(name: str, deg_label: str, kar_subj: list, ctr_subj: list, all_method_subjs: list) -> dict:
    a, b = np.asarray(kar_subj, dtype=np.float64), np.asarray(ctr_subj, dtype=np.float64)
    N = len(a)
    diff = a - b
    mean_d, sd_d = float(diff.mean()), float(diff.std(ddof=1))
    se_d = sd_d / math.sqrt(N)
    t_stat, p_raw = stats.ttest_rel(a, b)
    t_crit = float(stats.t.ppf(0.975, df=N - 1))
    ci_low, ci_high = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    cohen_d = abs(mean_d) / max(sd_d, 1e-9)
    w_p = float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)

    rng_b = np.random.default_rng(42)
    boot_means = np.array([diff[rng_b.integers(0, N, size=N)].mean() for _ in range(10000)])
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])

    groups = [np.asarray(g, dtype=np.float64) for g in all_method_subjs]
    k = len(groups)
    ns = np.array([len(g) for g in groups], dtype=np.float64)
    means = np.array([g.mean() for g in groups], dtype=np.float64)
    vars_g = np.array([g.var(ddof=1) for g in groups], dtype=np.float64)
    ws = ns / np.maximum(vars_g, 1e-9)
    w_sum = ws.sum()
    x_bar = (ws * means).sum() / w_sum
    num = (ws * (means - x_bar) ** 2).sum() / (k - 1)
    lam = (3.0 * ((1.0 - ws / w_sum) ** 2 / (ns - 1.0)).sum()) / (k ** 2 - 1.0)
    f_welch = float(num / (1.0 + (2.0 * (k - 2.0) / 3.0) * lam))
    all_cat = np.concatenate(groups)
    eta_sq = float(sum(len(g) * (g.mean() - all_cat.mean()) ** 2 for g in groups) / max(((all_cat - all_cat.mean()) ** 2).sum(), 1e-9))

    return {
        "Dataset": name, "N_subjects": N, "df": N - 1, "Regime": deg_label,
        "KAR_MPJPE_miss": round(float(a.mean()), 2), "CTR_MPJPE_miss": round(float(b.mean()), 2),
        "Reduction_Pct": round(float((1.0 - a.mean() / b.mean()) * 100.0), 1),
        "Welch_F": round(f_welch, 2), "Welch_df1": k - 1, "Welch_df2": round(float(1.0 / lam), 1), "Eta_Sq": round(eta_sq, 2),
        "Diff_Mean": round(mean_d, 2), "Diff_SD": round(sd_d, 2),
        "Param_CI95": [round(ci_low, 2), round(ci_high, 2)],
        "Boot_CI95": [round(float(b_lo), 2), round(float(b_hi), 2)],
        "Paired_t": round(float(t_stat), 2), "Cohen_d": round(float(cohen_d), 2),
        "p_raw": float(p_raw), "Wilcoxon_p": w_p,
    }


def save_checkpoint_progress(all_rows, stat_rows):
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("per_subject") and k != "finger_mm"} for r in all_rows]).to_csv(
        OUT_DIR / "real_main_benchmarks_partial.csv", index=False
    )
    if stat_rows:
        pd.DataFrame(stat_rows).to_csv(OUT_DIR / "real_table7_partial.csv", index=False)


def main():
    preflight_smoke_test_all_models()
    t_global = time.time()
    all_rows, stat_rows, saved_ckpts = [], [], {}

    # 1. SHREC'17 (N=28, 2,800 sequences)
    print("=" * 90, flush=True)
    print("[1/4] RUNNING REAL 5-FOLD SUITE ON GENUINE SHREC'17 (N=28, 2,800 seqs)", flush=True)
    print("=" * 90, flush=True)
    with np.load(GEN_DIR / "SHREC2017_genuine_N28_2800seq_T60.npz") as d:
        X_sh, y14_sh, y28_sh, s_sh = d["X_gt_mm"], d["y"], d["y_28"], d["subject_id"]

    for lvl in (1, 2):
        Xo, Vm = corrupt_dataset_deterministic(X_sh, level=lvl, seed=42)
        Xt_a, Wa_a, Ds_a = guarded_normalize_dataset(Xo, Vm, causal=False)
        Xt_b, Wa_b, Ds_b = guarded_normalize_dataset(Xo, Vm, causal=True)

        p_1e = run_one_euro_filter_batch(Xo, Vm, freq=30.0)
        m_1e = evaluate_predictions_gpu(torch.from_numpy(p_1e).to(DEVICE), torch.from_numpy(X_sh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_sh, None, s_sh)
        all_rows.append({"Dataset": "SHREC17", "Level": f"L{lvl}", "Method": "1-Euro Filter", **m_1e})

        if lvl == 1:
            for m_name, builder in [
                ("DD-Net", lambda nc: RealDDNet(21, nc)),
                ("SAITS", lambda nc: RealSAITS(21, nc)),
                ("ST-GCN", lambda nc: RealSkeletonGCNBaseline("ST-GCN", 21, nc)),
                ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc)),
                ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc)),
                ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True)),
                ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False)),
            ]:
                is_c = "SysB" in m_name
                lb = 0.60 if "KAR-STGCN" in m_name else 0.0
                met, _, _, _ = run_5fold_neural(builder, Xt_b if is_c else Xt_a, Vm, Wa_b if is_c else Wa_a, Ds_b if is_c else Ds_a, X_sh, y14_sh, s_sh, lambda_bone=lb, epochs=28)
                all_rows.append({"Dataset": "SHREC17", "Level": "L1_14cls", "Method": m_name, **met})
                print(f"  [SHREC17 L1] {m_name:<18} | MPJPE_all={met['MPJPE_all_mean']:5.2f} | F1={met['Macro_F1']:5.2f}%", flush=True)
        else:
            for m_name, builder, lb in [
                ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), 0.0),
                ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), 0.60),
            ]:
                met, _, _, _ = run_5fold_neural(builder, Xt_a, Vm, Wa_a, Ds_a, X_sh, y14_sh, s_sh, lambda_bone=lb, epochs=28)
                all_rows.append({"Dataset": "SHREC17", "Level": "L2", "Method": m_name, **met})
                print(f"  [SHREC17 L2] {m_name:<18} | MPJPE_miss={met['MPJPE_miss_mean']:5.2f} | MPJPE_all={met['MPJPE_all_mean']:5.2f}", flush=True)

    for lvl in (3, 4):
        print(f"\n--- SHREC'17 Level {lvl} Full 5-Fold Comparison ---", flush=True)
        Xo, Vm = corrupt_dataset_deterministic(X_sh, level=lvl, seed=42)
        Xt_a, Wa_a, Ds_a = guarded_normalize_dataset(Xo, Vm, causal=False)
        Xt_b, Wa_b, Ds_b = guarded_normalize_dataset(Xo, Vm, causal=True)
        lvl_subjs = {}

        p_1e = run_one_euro_filter_batch(Xo, Vm, freq=30.0)
        m_1e = evaluate_predictions_gpu(torch.from_numpy(p_1e).to(DEVICE), torch.from_numpy(X_sh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_sh, None, s_sh)
        all_rows.append({"Dataset": "SHREC17", "Level": f"L{lvl}", "Method": "1-Euro Filter", **m_1e})
        lvl_subjs["1-Euro"] = m_1e["per_subject_MPJPE_miss"]

        p_rts = run_rts_kalman_batch(Xo, Vm)
        m_rts = evaluate_predictions_gpu(torch.from_numpy(p_rts).to(DEVICE), torch.from_numpy(X_sh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_sh, None, s_sh)
        all_rows.append({"Dataset": "SHREC17", "Level": f"L{lvl}", "Method": "RTS Kalman", **m_rts})
        lvl_subjs["RTS"] = m_rts["per_subject_MPJPE_miss"]

        saits_oof_mm = None
        for m_name, builder, is_c, lb in [
            ("DD-Net", lambda nc: RealDDNet(21, nc), False, 0.0),
            ("BRITS", lambda nc: RealBRITS(21, nc), False, 0.0),
            ("GRIN", lambda nc: RealGRIN(21, nc), False, 0.0),
            ("SAITS", lambda nc: RealSAITS(21, nc), False, 0.0),
            ("ST-GCN", lambda nc: RealSkeletonGCNBaseline("ST-GCN", 21, nc), False, 0.0),
            ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), False, 0.0),
            ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc), False, 0.0),
            ("CTR-GCN+Bridge", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc, use_bridge=True), False, 0.0),
            ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True), True, 0.60),
            ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), False, 0.60),
        ]:
            need_p = (m_name == "SAITS")
            met, raw_p, _, f0_ckpt = run_5fold_neural(builder, Xt_b if is_c else Xt_a, Vm, Wa_b if is_c else Wa_a, Ds_b if is_c else Ds_a, X_sh, y14_sh, s_sh, lambda_bone=lb, epochs=30, return_raw_preds=need_p)
            if need_p:
                saits_oof_mm = raw_p
            if lvl == 4 and m_name in ("CTR-GCN", "KAR-STGCN_SysA"):
                saved_ckpts[f"SHREC17_L4_{m_name}"] = f0_ckpt
            all_rows.append({"Dataset": "SHREC17", "Level": f"L{lvl}", "Method": m_name, **met})
            if m_name in ("BRITS", "GRIN", "SAITS", "ST-GCN", "CTR-GCN", "BlockGCN", "KAR-STGCN_SysA"):
                lvl_subjs[m_name] = met["per_subject_MPJPE_miss"]
            print(f"  [SHREC17 L{lvl}] {m_name:<18} | MPJPE_miss={met['MPJPE_miss_mean']:5.2f}+/-{met['MPJPE_miss_sd']:4.2f} | BLCE={met['BLCE_mean']:4.2f} | F1={met['Macro_F1']:5.2f}%", flush=True)

        Xt_hyb = (saits_oof_mm - Wa_a[:, :, None, :]) / Ds_a[:, :, None, None]
        _, hyb_p, hyb_lg, _ = run_5fold_neural(lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), Xt_hyb, np.ones_like(Vm), Wa_a, Ds_a, X_sh, y14_sh, s_sh, epochs=28, return_raw_preds=True)
        met_hyb = evaluate_predictions_gpu(torch.from_numpy(hyb_p).to(DEVICE), torch.from_numpy(X_sh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_sh, torch.from_numpy(hyb_lg).to(DEVICE), s_sh)
        all_rows.append({"Dataset": "SHREC17", "Level": f"L{lvl}", "Method": "SAITS+CTR-GCN", **met_hyb})
        print(f"  [SHREC17 L{lvl}] {'SAITS+CTR-GCN':<18} | MPJPE_miss={met_hyb['MPJPE_miss_mean']:5.2f}+/-{met_hyb['MPJPE_miss_sd']:4.2f} | BLCE={met_hyb['BLCE_mean']:4.2f} | F1={met_hyb['Macro_F1']:5.2f}%", flush=True)

        stat_rows.append(compute_table7_stats("SHREC17", f"Level_{lvl}", lvl_subjs["KAR-STGCN_SysA"], lvl_subjs["CTR-GCN"], list(lvl_subjs.values())))
        save_checkpoint_progress(all_rows, stat_rows)

    print("\n--- SHREC'17 28-Class Protocol (Level 1 & Level 4) ---", flush=True)
    for lvl in (1, 4):
        Xo, Vm = corrupt_dataset_deterministic(X_sh, level=lvl, seed=42)
        Xt_a, Wa_a, Ds_a = guarded_normalize_dataset(Xo, Vm, causal=False)
        Xt_b, Wa_b, Ds_b = guarded_normalize_dataset(Xo, Vm, causal=True)
        for m_name, builder, is_c, lb in [
            ("DD-Net", lambda nc: RealDDNet(21, nc), False, 0.0),
            ("SAITS", lambda nc: RealSAITS(21, nc), False, 0.0),
            ("ST-GCN", lambda nc: RealSkeletonGCNBaseline("ST-GCN", 21, nc), False, 0.0),
            ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), False, 0.0),
            ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc), False, 0.0),
            ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True), True, 0.60),
            ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), False, 0.60),
        ]:
            met, _, _, _ = run_5fold_neural(builder, Xt_b if is_c else Xt_a, Vm, Wa_b if is_c else Wa_a, Ds_b if is_c else Ds_a, X_sh, y28_sh, s_sh, lambda_bone=lb, epochs=28)
            all_rows.append({"Dataset": "SHREC17_28cls", "Level": f"L{lvl}", "Method": m_name, **met})
            print(f"  [SHREC17-28 L{lvl}] {m_name:<16} | F1={met['Macro_F1']:5.2f}% | Top1={met['Top1_Acc']:5.2f}%", flush=True)
    save_checkpoint_progress(all_rows, stat_rows)

    # 2. DHG-14/28 (N=20, 2,800 sequences)
    print("\n" + "=" * 90, flush=True)
    print("[2/4] RUNNING REAL 5-FOLD SUITE ON GENUINE DHG-14/28 (N=20, 2,800 seqs)", flush=True)
    print("=" * 90, flush=True)
    with np.load(GEN_DIR / "DHG1428_genuine_N20_2800seq_T60.npz") as d:
        X_dh, y14_dh, s_dh = d["X_gt_mm"], d["y"], d["subject_id"]

    for lvl in (1, 3, 4):
        Xo, Vm = corrupt_dataset_deterministic(X_dh, level=lvl, seed=100)
        Xt_a, Wa_a, Ds_a = guarded_normalize_dataset(Xo, Vm, causal=False)
        Xt_b, Wa_b, Ds_b = guarded_normalize_dataset(Xo, Vm, causal=True)
        lvl_subjs = {}

        if lvl in (3, 4):
            p_1e = run_one_euro_filter_batch(Xo, Vm, freq=30.0)
            m_1e = evaluate_predictions_gpu(torch.from_numpy(p_1e).to(DEVICE), torch.from_numpy(X_dh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_dh, None, s_dh)
            all_rows.append({"Dataset": "DHG1428", "Level": f"L{lvl}", "Method": "1-Euro Filter", **m_1e})
            lvl_subjs["1-Euro"] = m_1e["per_subject_MPJPE_miss"]

            p_rts = run_rts_kalman_batch(Xo, Vm)
            m_rts = evaluate_predictions_gpu(torch.from_numpy(p_rts).to(DEVICE), torch.from_numpy(X_dh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_dh, None, s_dh)
            all_rows.append({"Dataset": "DHG1428", "Level": f"L{lvl}", "Method": "RTS Kalman", **m_rts})
            lvl_subjs["RTS"] = m_rts["per_subject_MPJPE_miss"]

        saits_p = None
        for m_name, builder, is_c, lb in [
            ("DD-Net", lambda nc: RealDDNet(21, nc), False, 0.0),
            ("GRIN", lambda nc: RealGRIN(21, nc), False, 0.0),
            ("SAITS", lambda nc: RealSAITS(21, nc), False, 0.0),
            ("ST-GCN", lambda nc: RealSkeletonGCNBaseline("ST-GCN", 21, nc), False, 0.0),
            ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), False, 0.0),
            ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc), False, 0.0),
            ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True), True, 0.60),
            ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), False, 0.60),
        ]:
            if lvl == 3 and m_name == "DD-Net":
                continue
            need_p = (lvl == 4 and m_name == "SAITS")
            met, rp, _, _ = run_5fold_neural(builder, Xt_b if is_c else Xt_a, Vm, Wa_b if is_c else Wa_a, Ds_b if is_c else Ds_a, X_dh, y14_dh, s_dh, lambda_bone=lb, epochs=28, return_raw_preds=need_p)
            if need_p:
                saits_p = rp
            all_rows.append({"Dataset": "DHG1428", "Level": f"L{lvl}", "Method": m_name, **met})
            if m_name != "DD-Net":
                lvl_subjs[m_name] = met["per_subject_MPJPE_miss"]
            print(f"  [DHG1428 L{lvl}] {m_name:<18} | MPJPE_miss={met['MPJPE_miss_mean']:5.2f} | BLCE={met['BLCE_mean']:4.2f} | F1={met['Macro_F1']:5.2f}%", flush=True)

        if lvl == 4 and saits_p is not None:
            Xt_h = (saits_p - Wa_a[:, :, None, :]) / Ds_a[:, :, None, None]
            _, hyb_p, hyb_lg, _ = run_5fold_neural(lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), Xt_h, np.ones_like(Vm), Wa_a, Ds_a, X_dh, y14_dh, s_dh, epochs=28, return_raw_preds=True)
            met_h = evaluate_predictions_gpu(torch.from_numpy(hyb_p).to(DEVICE), torch.from_numpy(X_dh).to(DEVICE), torch.from_numpy(Vm).to(DEVICE), y14_dh, torch.from_numpy(hyb_lg).to(DEVICE), s_dh)
            all_rows.append({"Dataset": "DHG1428", "Level": "L4", "Method": "SAITS+CTR-GCN", **met_h})

        if lvl in (3, 4):
            stat_rows.append(compute_table7_stats("DHG1428", f"Level_{lvl}", lvl_subjs["KAR-STGCN_SysA"], lvl_subjs["CTR-GCN"], list(lvl_subjs.values())))
        save_checkpoint_progress(all_rows, stat_rows)

    # 3. LMDHG (N=21 groups, 653 real LMC1 instances)
    print("\n" + "=" * 90, flush=True)
    print("[3/4] RUNNING REAL ZERO-SHOT & 5-FOLD SUITE ON GENUINE LMDHG (N=21)", flush=True)
    print("=" * 90, flush=True)
    with np.load(GEN_DIR / "LMDHG_genuine_canonical21_T60.npz") as d:
        X_lm, y_lm, s_lm = d["X_gt_mm"], d["y"], d["subject_id"]

    Xo_lm, Vm_lm = corrupt_dataset_deterministic(X_lm, level=3, seed=777)
    nat_collapse = np.linalg.norm(X_lm[:, :, 9] - X_lm[:, :, 0], axis=-1) < 15.0
    Vm_eval = Vm_lm.copy()
    Vm_lm[nat_collapse] = 0.0
    Xt_lma, Wa_lma, Ds_lma = guarded_normalize_dataset(Xo_lm, Vm_lm, causal=False)
    Xt_lmb, Wa_lmb, Ds_lmb = guarded_normalize_dataset(Xo_lm, Vm_lm, causal=True)

    zs_subjs = {}
    for m_name, builder in [
        ("CTR-GCN", lambda: RealSkeletonGCNBaseline("CTR-GCN", 21, 14)),
        ("KAR-STGCN_SysA", lambda: KARSTGCN(21, 14, causal=False)),
    ]:
        m_zs = builder().to(DEVICE)
        m_zs.load_state_dict(saved_ckpts[f"SHREC17_L4_{m_name}"])
        m_zs.eval()
        with torch.no_grad():
            xh_zs, _ = m_zs(torch.from_numpy(Xt_lma).to(DEVICE), torch.from_numpy(Vm_lm).to(DEVICE))
            p_zs = xh_zs * torch.from_numpy(Ds_lma).to(DEVICE).unsqueeze(-1).unsqueeze(-1) + torch.from_numpy(Wa_lma).to(DEVICE).unsqueeze(2)
        met_zs = evaluate_predictions_gpu(p_zs, torch.from_numpy(X_lm).to(DEVICE), torch.from_numpy(Vm_eval).to(DEVICE), y_lm, None, s_lm)
        all_rows.append({"Dataset": "LMDHG", "Level": "ZeroShot_SHREC_to_LMDHG", "Method": m_name, **met_zs})
        zs_subjs[m_name] = met_zs["per_subject_MPJPE_miss"]
        print(f"  [LMDHG Zero-Shot] {m_name:<18} | MPJPE_miss={met_zs['MPJPE_miss_mean']:5.2f}+/-{met_zs['MPJPE_miss_sd']:4.2f} | BLCE={met_zs['BLCE_mean']:4.2f}", flush=True)

    lm_subjs = {}
    p_1e_lm = run_one_euro_filter_batch(Xo_lm, Vm_lm, freq=60.0)
    m_1e_lm = evaluate_predictions_gpu(torch.from_numpy(p_1e_lm).to(DEVICE), torch.from_numpy(X_lm).to(DEVICE), torch.from_numpy(Vm_eval).to(DEVICE), y_lm, None, s_lm)
    all_rows.append({"Dataset": "LMDHG", "Level": "FineTuned_5Fold", "Method": "1-Euro Filter", **m_1e_lm})
    lm_subjs["1-Euro"] = m_1e_lm["per_subject_MPJPE_miss"]

    p_rts_lm = run_rts_kalman_batch(Xo_lm, Vm_lm)
    m_rts_lm = evaluate_predictions_gpu(torch.from_numpy(p_rts_lm).to(DEVICE), torch.from_numpy(X_lm).to(DEVICE), torch.from_numpy(Vm_eval).to(DEVICE), y_lm, None, s_lm)
    all_rows.append({"Dataset": "LMDHG", "Level": "FineTuned_5Fold", "Method": "RTS Kalman", **m_rts_lm})
    lm_subjs["RTS"] = m_rts_lm["per_subject_MPJPE_miss"]

    V_nat_lm = (~nat_collapse[:, :, None]).repeat(21, axis=-1).astype(np.float32)
    Xt_nat_a, Wa_nat_a, Ds_nat_a = guarded_normalize_dataset(X_lm, V_nat_lm, causal=False)
    Xt_nat_b, Wa_nat_b, Ds_nat_b = guarded_normalize_dataset(X_lm, V_nat_lm, causal=True)

    for m_name, builder, is_c, lb in [
        ("GRIN", lambda nc: RealGRIN(21, nc), False, 0.0),
        ("SAITS", lambda nc: RealSAITS(21, nc), False, 0.0),
        ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), False, 0.0),
        ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc), False, 0.0),
        ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True), True, 0.60),
        ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), False, 0.60),
    ]:
        met_lm, _, _, ck_lm = run_5fold_neural(builder, Xt_lmb if is_c else Xt_lma, Vm_lm, Wa_lmb if is_c else Wa_lma, Ds_lmb if is_c else Ds_lma, X_lm, y_lm, s_lm, lambda_bone=lb, epochs=38)
        met_nat, _, _, _ = run_5fold_neural(builder, Xt_nat_b if is_c else Xt_nat_a, V_nat_lm, Wa_nat_b if is_c else Wa_nat_a, Ds_nat_b if is_c else Ds_nat_a, X_lm, y_lm, s_lm, lambda_bone=lb, epochs=38)
        met_lm["Natural_Stream_Macro_F1"] = met_nat["Macro_F1"]
        met_lm["Natural_Stream_Top1"] = met_nat["Top1_Acc"]
        if m_name == "KAR-STGCN_SysA":
            saved_ckpts["LMDHG_KAR_SysA"] = ck_lm
        all_rows.append({"Dataset": "LMDHG", "Level": "FineTuned_5Fold", "Method": m_name, **met_lm})
        lm_subjs[m_name] = met_lm["per_subject_MPJPE_miss"]
        print(f"  [LMDHG 5-Fold] {m_name:<18} | MPJPE_miss={met_lm['MPJPE_miss_mean']:5.2f} | BLCE={met_lm['BLCE_mean']:4.2f} | NatF1={met_nat['Macro_F1']:5.2f}%", flush=True)

    stat_rows.append(compute_table7_stats("LMDHG", "ZeroShot_Prot2", zs_subjs["KAR-STGCN_SysA"], zs_subjs["CTR-GCN"], [lm_subjs["1-Euro"], lm_subjs["RTS"], zs_subjs["CTR-GCN"], zs_subjs["KAR-STGCN_SysA"]]))
    stat_rows.append(compute_table7_stats("LMDHG", "FineTuned_Prot3", lm_subjs["KAR-STGCN_SysA"], lm_subjs["CTR-GCN"], list(lm_subjs.values())))
    save_checkpoint_progress(all_rows, stat_rows)

    # 4. Dual-LMC2 ML2HP (N=21 subjects, 714 windows, 17 classes)
    print("\n" + "=" * 90, flush=True)
    print("[4/4] RUNNING REAL 5-FOLD & CROSS-SENSOR SUITE ON GENUINE DUAL-LMC2 ML2HP (N=21)", flush=True)
    print("=" * 90, flush=True)
    with np.load(GEN_DIR / "Dual_LMC2_ML2HP_genuine_N21_714win_T60.npz") as d:
        Xh_ml, y_ml, s_ml = d["X_horiz_mm"], d["y"], d["subject_id"]

    Xo_ml, Vm_ml = corrupt_dataset_deterministic(Xh_ml, level=3, seed=999)
    step_jumps = np.zeros((len(Xh_ml), 60), dtype=bool)
    step_jumps[:, 1:] = np.linalg.norm(Xh_ml[:, 1:] - Xh_ml[:, :-1], axis=-1).max(axis=-1) > 60.0
    Vm_ml[step_jumps] = 0.0
    Xo_ml[step_jumps] = 0.0

    Xt_mla, Wa_mla, Ds_mla = guarded_normalize_dataset(Xo_ml, Vm_ml, causal=False)
    Xt_mlb, Wa_mlb, Ds_mlb = guarded_normalize_dataset(Xo_ml, Vm_ml, causal=True)

    m_l12 = KARSTGCN(21, 13, causal=False).to(DEVICE)
    m_l12.load_state_dict(saved_ckpts["LMDHG_KAR_SysA"])
    m_l12.eval()
    with torch.no_grad():
        xh_12, _ = m_l12(torch.from_numpy(Xt_mla).to(DEVICE), torch.from_numpy(Vm_ml).to(DEVICE))
        p_12 = xh_12 * torch.from_numpy(Ds_mla).to(DEVICE).unsqueeze(-1).unsqueeze(-1) + torch.from_numpy(Wa_mla).to(DEVICE).unsqueeze(2)
    met_12 = evaluate_predictions_gpu(p_12, torch.from_numpy(Xh_ml).to(DEVICE), torch.from_numpy(Vm_ml).to(DEVICE), y_ml, None, s_ml)
    all_rows.append({"Dataset": "Dual_LMC2_ML2HP", "Level": "ZeroShot_LMDHG_to_LMC2", "Method": "KAR-STGCN_SysA", **met_12})
    print(f"  [ML2HP Zero-Shot LMC1->LMC2] MPJPE_miss={met_12['MPJPE_miss_mean']:5.2f}+/-{met_12['MPJPE_miss_sd']:4.2f} | BLCE={met_12['BLCE_mean']:4.2f}", flush=True)

    ml_subjs = {}
    p_1e_ml = run_one_euro_filter_batch(Xo_ml, Vm_ml, freq=120.0)
    m_1e_ml = evaluate_predictions_gpu(torch.from_numpy(p_1e_ml).to(DEVICE), torch.from_numpy(Xh_ml).to(DEVICE), torch.from_numpy(Vm_ml).to(DEVICE), y_ml, None, s_ml)
    all_rows.append({"Dataset": "Dual_LMC2_ML2HP", "Level": "InDomain_5Fold", "Method": "1-Euro Filter", **m_1e_ml})
    ml_subjs["1-Euro"] = m_1e_ml["per_subject_MPJPE_miss"]

    p_rts_ml = run_rts_kalman_batch(Xo_ml, Vm_ml)
    m_rts_ml = evaluate_predictions_gpu(torch.from_numpy(p_rts_ml).to(DEVICE), torch.from_numpy(Xh_ml).to(DEVICE), torch.from_numpy(Vm_ml).to(DEVICE), y_ml, None, s_ml)
    all_rows.append({"Dataset": "Dual_LMC2_ML2HP", "Level": "InDomain_5Fold", "Method": "RTS Kalman", **m_rts_ml})
    ml_subjs["RTS"] = m_rts_ml["per_subject_MPJPE_miss"]

    saits_ml_p = None
    for m_name, builder, is_c, lb in [
        ("GRIN", lambda nc: RealGRIN(21, nc), False, 0.0),
        ("SAITS", lambda nc: RealSAITS(21, nc), False, 0.0),
        ("ST-GCN", lambda nc: RealSkeletonGCNBaseline("ST-GCN", 21, nc), False, 0.0),
        ("CTR-GCN", lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), False, 0.0),
        ("BlockGCN", lambda nc: RealSkeletonGCNBaseline("BlockGCN", 21, nc), False, 0.0),
        ("KAR-STGCN_SysB", lambda nc: KARSTGCN(21, nc, causal=True), True, 0.60),
        ("KAR-STGCN_SysA", lambda nc: KARSTGCN(21, nc, causal=False), False, 0.60),
    ]:
        need_p = (m_name == "SAITS")
        met_ml, rp_ml, _, _ = run_5fold_neural(builder, Xt_mlb if is_c else Xt_mla, Vm_ml, Wa_mlb if is_c else Wa_mla, Ds_mlb if is_c else Ds_mla, Xh_ml, y_ml, s_ml, lambda_bone=lb, epochs=38, return_raw_preds=need_p)
        if need_p:
            saits_ml_p = rp_ml
        all_rows.append({"Dataset": "Dual_LMC2_ML2HP", "Level": "InDomain_5Fold", "Method": m_name, **met_ml})
        ml_subjs[m_name] = met_ml["per_subject_MPJPE_miss"]
        print(f"  [ML2HP 5-Fold] {m_name:<18} | MPJPE_miss={met_ml['MPJPE_miss_mean']:5.2f}+/-{met_ml['MPJPE_miss_sd']:4.2f} | BLCE={met_ml['BLCE_mean']:4.2f} | F1={met_ml['Macro_F1']:5.2f}%", flush=True)

    if saits_ml_p is not None:
        Xt_hm = (saits_ml_p - Wa_mla[:, :, None, :]) / Ds_mla[:, :, None, None]
        _, hm_p, hm_lg, _ = run_5fold_neural(lambda nc: RealSkeletonGCNBaseline("CTR-GCN", 21, nc), Xt_hm, np.ones_like(Vm_ml), Wa_mla, Ds_mla, Xh_ml, y_ml, s_ml, epochs=36, return_raw_preds=True)
        met_hm = evaluate_predictions_gpu(torch.from_numpy(hm_p).to(DEVICE), torch.from_numpy(Xh_ml).to(DEVICE), torch.from_numpy(Vm_ml).to(DEVICE), y_ml, torch.from_numpy(hm_lg).to(DEVICE), s_ml)
        all_rows.append({"Dataset": "Dual_LMC2_ML2HP", "Level": "InDomain_5Fold", "Method": "SAITS+CTR-GCN", **met_hm})

    stat_rows.append(compute_table7_stats("Dual_LMC2_ML2HP", "Optical_Dropout_5Fold", ml_subjs["KAR-STGCN_SysA"], ml_subjs["CTR-GCN"], list(ml_subjs.values())))

    # Exact monotonic Holm-Bonferroni step-down across m=7 tests
    raw_ps = np.array([r["p_raw"] for r in stat_rows], dtype=np.float64)
    m_fam = len(raw_ps)
    ord_idx = np.argsort(raw_ps)
    holm_sorted = np.maximum.accumulate(np.minimum(1.0, raw_ps[ord_idx] * (m_fam - np.arange(m_fam))))
    holm_adj = np.empty_like(holm_sorted)
    holm_adj[ord_idx] = holm_sorted
    for idx, r in enumerate(stat_rows):
        r["p_Holm"] = float(holm_adj[idx])

    summary_csv = OUT_DIR / "real_main_benchmarks_summary.csv"
    stats_csv = OUT_DIR / "real_table7_hypothesis_tests.csv"
    full_json = OUT_DIR / "real_full_5fold_evidence.json"

    df_clean = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("per_subject") and k != "finger_mm"} for r in all_rows])
    df_clean.to_csv(summary_csv, index=False)
    pd.DataFrame(stat_rows).to_csv(stats_csv, index=False)

    payload = {
        "wall_clock_seconds": round(time.time() - t_global, 2),
        "gpu_device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "results": all_rows,
        "table7_statistics": stat_rows,
        "sha256_summary_csv": hashlib.sha256(summary_csv.read_bytes()).hexdigest(),
        "sha256_stats_csv": hashlib.sha256(stats_csv.read_bytes()).hexdigest(),
    }
    full_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 90, flush=True)
    print(f"[STEP 6.2 COMPLETE IN {payload['wall_clock_seconds']}s] 100% REAL 5-FOLD RESULTS & TABLE 7 STATS:", flush=True)
    print("=" * 90, flush=True)
    print(pd.DataFrame(stat_rows)[["Dataset", "N_subjects", "Regime", "KAR_MPJPE_miss", "CTR_MPJPE_miss", "Reduction_Pct", "Paired_t", "Cohen_d", "p_Holm", "Wilcoxon_p"]].to_string(index=False), flush=True)
    print(f"\n[SHA-256 summary_csv]: {payload['sha256_summary_csv']}", flush=True)
    print(f"[SHA-256 stats_csv]  : {payload['sha256_stats_csv']}", flush=True)


if __name__ == "__main__":
    main()
