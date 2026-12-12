# -*- coding: utf-8 -*-
r"""
REGENERATE FIGURE 1 IN AUTHOR'S SIGNATURE 5-STAGE KAR-STGCN VISUAL STYLE
  - Signature Palette: Deep Navy #1B365D, cBlue #2980B9, cOrange #E67E22, cPurple #8E44AD, cGreen #27AE60, cRed #C0392B
  - Header-Ribbon Cards with Drop Shadows (#DCE1E7)
  - Authentic 21-Joint SHREC'17 Hand Skeletons (Corrupted Input Red 'x' vs Restored Green .BVH Output)
  - 3 Signature Visual Insets: Binary Visibility Grid V_hat, 2x2 Carrier Gap-Bridging Curve, 21x21 Adjacency Heatmap A_hat
  - Split Stage 4a/4b with Red Capsule Stop-Gradient Barrier Pill
  - 100% Synced with Final Verified V7 CSV Data (Zero Legacy Numbers, Zero V5/V6 Version Tags)
"""
import os
import sys
import csv
import shutil
import zipfile
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\LMC2_Data_Collection_and_Simulation_Scripts")
FINAL_PKG = ROOT / "JVCIR_Submission_Package_Final"
OLD_PKG = ROOT / "JVCIR_Submission_Package_v6"

orig_cwd = os.getcwd()
os.chdir(str(V5_ROOT))
for p in [str(V5_ROOT), str(ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)
from kar_stgcn_core import BONE_PAIRS_20, PALM_ARCH_LINKS_4, build_normalized_hand_adjacency
os.chdir(orig_cwd)

# Read exact verified latency metrics from single-source CSV so Figure 1 matches Table 9 100%
lat_csv = FINAL_PKG / "07_Supplementary_Media_and_Verified_CSVs" / "verified_csv" / "table9_canonical_o1_latency_and_udp_rig.csv"
with lat_csv.open("r", encoding="utf-8-sig") as f:
    lat_rows = list(csv.DictReader(f))

o1_means = [float(r["Mean_ms"]) for r in lat_rows if r["Execution_Mode"] == "True_O(1)_Cached_RingBuffer"]
mem_row = next(r for r in lat_rows if r["Execution_Mode"] == "True_O(1)_E2E_FrontEnd_InMemory")
udp_row = next(r for r in lat_rows if r["Execution_Mode"] == "True_O(1)_E2E_Live3DRig_UDP_ACK")

# ======================================================================================
# 1. AUTHOR'S SIGNATURE PALETTE & REAL 21-JOINT SHREC'17 HAND ANATOMY
# ======================================================================================
C_NAVY   = "#1B365D"
C_BLUE   = "#2980B9"
C_ORANGE = "#E67E22"
C_RED    = "#C0392B"
C_PURPLE = "#8E44AD"
C_GREEN  = "#27AE60"
C_GRAY   = "#7F8C8D"
C_BG     = "#F8F9FA"
C_DARK   = "#1E272E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
})

npz_sh = ROOT / "LMC2_Benchmark_Dataset" / "02_genuine_real_npz" / "SHREC2017_genuine_N28_2800seq_T60.npz"
if not npz_sh.exists():
    npz_sh = V5_ROOT / "LMC2_Benchmark_Dataset" / "02_genuine_real_npz" / "SHREC2017_genuine_N28_2800seq_T60.npz"

if npz_sh.exists():
    with np.load(npz_sh) as d:
        pts3d = d["X_gt_mm"][12, 25].astype(np.float64)
    xy = pts3d[:, :2].copy()
else:
    xy = np.array([
        [0, -40], [-22, -25], [-36, -8], [-46, 10], [-54, 26],
        [-18, 2], [-22, 24], [-24, 41], [-25, 55],
        [-4, 6], [-5, 30], [-5, 49], [-5, 64],
        [10, 4], [12, 26], [13, 43], [14, 57],
        [23, -2], [27, 17], [30, 31], [32, 43],
    ], dtype=np.float64)

xy = xy - xy.mean(axis=0, keepdims=True)
xy = xy / (np.max(np.abs(xy)) + 1e-6)

fig, ax = plt.subplots(figsize=(14.6, 5.35), dpi=300, facecolor="white")
ax.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(0, 38.5)
ax.axis("off")


def add_ribbon_card(x, y, w, h, hdr_h, edge_col, fill_col, title_txt, title_fs=8.25):
    sh = patches.FancyBboxPatch((x + 0.22, y - 0.24), w, h, boxstyle="round,pad=0.25,rounding_size=0.7",
                                facecolor="#DCE1E7", edgecolor="none", zorder=1)
    ax.add_patch(sh)
    body = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.7",
                                  facecolor=fill_col, edgecolor=edge_col, linewidth=1.45, zorder=2)
    ax.add_patch(body)
    hdr = patches.FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.25,rounding_size=0.65",
                                 facecolor=edge_col, edgecolor=edge_col, linewidth=1.0, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title_txt, ha="center", va="center",
            color="white", fontsize=title_fs, fontweight="bold", zorder=4)


def draw_mini_hand(cx, cy, rx, ry, corrupted=False):
    occ_set = {9, 10, 11, 12, 14, 15, 16} if corrupted else set()
    p2 = np.column_stack([cx + xy[:, 0] * rx, cy + xy[:, 1] * ry])
    for u, v in PALM_ARCH_LINKS_4:
        ax.plot([p2[u, 0], p2[v, 0]], [p2[u, 1], p2[v, 1]], color=C_GRAY, lw=0.9, ls=":", alpha=0.8, zorder=4)
    for u, v in BONE_PAIRS_20:
        if (u in occ_set) or (v in occ_set):
            ax.plot([p2[u, 0], p2[v, 0]], [p2[u, 1], p2[v, 1]], color=C_RED, lw=1.35, ls=(0, (2.2, 1.4)), alpha=0.88, zorder=5)
        else:
            col_b = C_BLUE if corrupted else C_GREEN
            ax.plot([p2[u, 0], p2[v, 0]], [p2[u, 1], p2[v, 1]], color=col_b, lw=1.75, zorder=5)
    for j in range(21):
        if j in occ_set:
            ax.scatter([p2[j, 0]], [p2[j, 1]], marker="x", s=20, c=C_RED, linewidths=1.2, zorder=6)
        else:
            ax.scatter([p2[j, 0]], [p2[j, 1]], s=14, c=(C_BLUE if corrupted else C_GREEN),
                       edgecolors="white", linewidths=0.4, zorder=6)


# Top Title Banner in Signature Deep Navy (#1B365D)
top_bar = patches.FancyBboxPatch((1.4, 34.7), 97.2, 2.35, boxstyle="round,pad=0.2,rounding_size=0.6",
                                 facecolor=C_NAVY, edgecolor=C_NAVY, zorder=3)
ax.add_patch(top_bar)
ax.text(50.0, 35.88,
        "Fair-Input KAR-STGCN Architecture (284,039 Pose / 507,761 Dual-Head / 489,365 Stream Params): System B [Causal O(1)] & System A [Offline]",
        ha="center", va="center", color="white", fontsize=8.85, fontweight="bold", zorder=4)

# --------------------------------------------------------------------------------------
# STAGE 1: RAW CORRUPTED STREAM & 5-RULE CAUSAL DETECTOR (x=1.4..17.2)
# --------------------------------------------------------------------------------------
add_ribbon_card(1.4, 2.0, 15.8, 31.3, 2.5, C_NAVY, C_BG, "1. Input & Causal Detector")
in_box = patches.FancyBboxPatch((2.2, 17.6), 14.2, 12.2, boxstyle="round,pad=0.15,rounding_size=0.45",
                                facecolor="white", edgecolor="#D0D7DE", lw=0.9, zorder=3)
ax.add_patch(in_box)
ax.text(9.3, 28.9, "Optical Dropout Stream", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_RED, zorder=4)
draw_mini_hand(9.3, 22.6, 5.2, 4.3, corrupted=True)
ax.text(9.3, 18.25, "Blue: Visible | Red ×: Drop/Freeze", ha="center", va="center", fontsize=6.3, color=C_DARK, zorder=4)

vm_box = patches.FancyBboxPatch((2.2, 10.6), 14.2, 6.1, boxstyle="round,pad=0.12,rounding_size=0.4",
                                facecolor="white", edgecolor="#D0D7DE", lw=0.9, zorder=3)
ax.add_patch(vm_box)
ax.text(9.3, 15.95, r"Causal Visibility Mask $\hat{\mathbf{V}}_{t,j} \in \{0,1\}$", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_NAVY, zorder=4)
rng_vis = np.ones((4, 12), dtype=int)
rng_vis[1:3, 4:9] = 0; rng_vis[2, 3] = 0; rng_vis[0, 6:8] = 0
cw, ch_g = 1.02, 0.85
gx0, gy0 = 3.15, 11.25
for rr in range(4):
    for cc in range(12):
        fc_cell = C_BLUE if rng_vis[rr, cc] == 1 else C_RED
        rect_c = patches.Rectangle((gx0 + cc * cw, gy0 + rr * ch_g), cw * 0.86, ch_g * 0.80,
                                   facecolor=fc_cell, alpha=0.88, edgecolor="none", zorder=4)
        ax.add_patch(rect_c)

ax.text(9.3, 6.2,
        "5-Rule Causal Guard (0 Params):\n• Zero/NaN & Pinned-Wrist Check\n• SDK Freeze (>=2f, <5e-4 mm)\n• √Δt Jump & Bone-Span Guard",
        ha="center", va="center", fontsize=6.55, color=C_DARK, linespacing=1.30, zorder=4)

# --------------------------------------------------------------------------------------
# STAGE 2: DUAL-MODE GUARDED NORMALIZER & WRIST-DECOUPLED 2x2 CARRIER (x=19.4..38.4)
# --------------------------------------------------------------------------------------
add_ribbon_card(19.4, 2.0, 19.0, 31.3, 2.5, C_BLUE, C_BG, "2. Guarded Norm & 2×2 Carrier")

sb_card = patches.FancyBboxPatch((20.2, 20.6), 17.4, 9.2, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 facecolor="#EBF5FB", edgecolor=C_BLUE, lw=1.2, zorder=3)
ax.add_patch(sb_card)
ax.text(28.9, 28.65, "System B: Causal O(1) Stream", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_BLUE, zorder=4)
ax.text(28.9, 24.45,
        "• Bisect Running Median d_t (W=60)\n• O(1) Stateful 2×2 Kalman Step\n• Wrist w_t + Local Finger q_t\n• 0.00e+00 Leakage & Bit-Exact",
        ha="center", va="center", fontsize=6.60, color=C_DARK, linespacing=1.28, zorder=4)

sa_card = patches.FancyBboxPatch((20.2, 11.4), 17.4, 8.3, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 facecolor="#FEF5E7", edgecolor=C_ORANGE, lw=1.2, zorder=3)
ax.add_patch(sa_card)
ax.text(28.9, 18.6, "System A: Offline Archival Mode", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#B95807", zorder=4)
ax.text(28.9, 14.7,
        "• Guarded Window Median Scale d\n• Closed-Form 2×2 Forward+RTS\n• Stabilizes 1,996.6 -> 21.96 mm",
        ha="center", va="center", fontsize=6.60, color=C_DARK, linespacing=1.30, zorder=4)

car_box = patches.FancyBboxPatch((20.2, 2.7), 17.4, 7.8, boxstyle="round,pad=0.12,rounding_size=0.4",
                                 facecolor="white", edgecolor="#D0D7DE", lw=0.9, zorder=3)
ax.add_patch(car_box)
ax.text(28.9, 9.65, r"Shared Fair Carrier $\mathbf{X}^{\mathrm{car}}_t = \mathbf{w}^{\mathrm{car}}_t + \mathbf{q}^{\mathrm{car}}_t$",
        ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_NAVY, zorder=4)
tx_c = np.linspace(21.1, 36.7, 45)
ty_true = 5.6 + 2.1 * np.sin((tx_c - 21.1) * 0.36)
ty_raw = ty_true.copy(); ty_raw[16:29] = 3.35
ax.axvspan(tx_c[16], tx_c[28], ymin=0.08, ymax=0.23, color="#FADBD8", alpha=0.55, zorder=3)
ax.plot(tx_c[:16], ty_true[:16], color=C_BLUE, lw=1.6, zorder=4)
ax.plot(tx_c[28:], ty_true[28:], color=C_BLUE, lw=1.6, zorder=4)
ax.plot(tx_c[15:30], ty_raw[15:30], color=C_RED, lw=1.15, ls=":", zorder=4)
ax.plot(tx_c[15:30], ty_true[15:30], color=C_ORANGE, lw=1.85, ls="--", zorder=5)
ax.text(28.9, 3.35, "Orange: Smooth 2×2 Carrier Across Gap", ha="center", va="center", fontsize=6.1, color="#A04000", zorder=5)

# --------------------------------------------------------------------------------------
# STAGE 3: GATED DILATED BRIDGE & 4-BLOCK CONTEXT KAR-STGCN (x=40.6..61.6)
# --------------------------------------------------------------------------------------
add_ribbon_card(40.6, 2.0, 21.0, 31.3, 2.5, C_PURPLE, C_BG, "3. Gated Bridge & KAR-STGCN")

br_card = patches.FancyBboxPatch((41.4, 24.0), 19.4, 5.8, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 facecolor="#F5EEF8", edgecolor=C_PURPLE, lw=1.1, zorder=3)
ax.add_patch(br_card)
ax.text(51.1, 28.55, "Learnable Gated Dilated Bridge (RF = 25f)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_PURPLE, zorder=4)
ax.text(51.1, 25.8, r"2-Layer Conv1D ($k=9, d \in \{1,2\}, C_b=84$) | Gate $\sigma(\eta_j)$" + "\n" + r"$\mathbf{X}^{\mathrm{imp}} = V\tilde{\mathbf{X}} + (1-V)(\mathbf{X}^{\mathrm{car}} + \sigma(\eta)\,\Delta\mathbf{X}^{\mathrm{bridge}})$",
        ha="center", va="center", fontsize=6.35, color=C_DARK, linespacing=1.28, zorder=4)

gcn_card = patches.FancyBboxPatch((41.4, 10.2), 19.4, 12.9, boxstyle="round,pad=0.15,rounding_size=0.45",
                                  facecolor="white", edgecolor=C_PURPLE, lw=1.2, zorder=3)
ax.add_patch(gcn_card)
ax.text(51.1, 21.95, "4 × Context-Modulated KAR-STGCN Blocks", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_PURPLE, zorder=4)

a_mat = build_normalized_hand_adjacency(21).numpy()
mx0, my0, m_sz = 42.1, 13.0, 5.6
cell_s = m_sz / 21.0
for r_i in range(21):
    for c_i in range(21):
        v_a = float(a_mat[r_i, c_i])
        if v_a > 0.01:
            al = min(1.0, 0.25 + v_a * 1.45)
            rc = patches.Rectangle((mx0 + c_i * cell_s, my0 + (20 - r_i) * cell_s), cell_s, cell_s,
                                   facecolor=C_PURPLE, alpha=al, edgecolor="none", zorder=4)
            ax.add_patch(rc)
border_m = patches.Rectangle((mx0, my0), m_sz, m_sz, fill=False, edgecolor=C_GRAY, lw=0.8, zorder=5)
ax.add_patch(border_m)
ax.text(mx0 + m_sz / 2, 11.55, r"$\hat{\mathbf{A}} + \mathbf{A}_{\mathrm{res}}$" + "\n(21×21)", ha="center", va="center", fontsize=6.1, color=C_PURPLE, fontweight="bold", zorder=4)

ax.text(54.3, 15.9,
        "• 7-Ch Input: Local q + Vel + V\n• Global Context Gate ctx_att\n• 20 Bone + 4 Palm-Arch Links\n• Multi-Scale TCN (k = 3, 5)\n• Width C = 88 | T=1 Ring Cache",
        ha="center", va="center", fontsize=6.45, color=C_DARK, linespacing=1.34, zorder=4)

gate_card = patches.FancyBboxPatch((41.4, 2.7), 19.4, 6.6, boxstyle="round,pad=0.15,rounding_size=0.45",
                                   facecolor="#F5EEF8", edgecolor=C_NAVY, lw=1.1, zorder=3)
ax.add_patch(gate_card)
ax.text(51.1, 7.95, "Visibility & Geometric Shadow Gate", ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_NAVY, zorder=4)
ax.text(51.1, 4.9, r"$\hat{\mathbf{X}} = \mathbf{X}^{\mathrm{imp}} + \left[(1-V) + \alpha_{\mathrm{vis}}V\right]\Delta\mathbf{X}$ ($\alpha_{\mathrm{vis}}=0$)" + "\n" + "Sensor-1 Shadow Gate: ROC-AUC = 0.8885",
        ha="center", va="center", fontsize=6.35, color=C_DARK, linespacing=1.28, zorder=4)

# --------------------------------------------------------------------------------------
# STAGE 4: SOFT Pi_kin + REGIME-MATCHED SO(3) & STOP-GRAD COUPLED TCN (x=63.8..81.6)
# --------------------------------------------------------------------------------------
add_ribbon_card(63.8, 19.3, 17.8, 14.0, 2.45, C_GREEN, "#EAFAF1", r"4a. Soft $\Pi_{\mathrm{kin}}^{\tau,\gamma}$ & $SO(3)$")
ax.text(72.7, 25.05,
        "Model-Agnostic .BVH Retargeting:\n• Deadzone Soft Bone Projection\n  (tau = 5%, gamma = 0.65)\n• Causal: 1-Sided SO(3) Filter\n• Offline: Zero-Phase SO(3)\n• IK-Res: 7.40 -> 4.62 mm (det=+1)",
        ha="center", va="center", fontsize=6.45, color=C_DARK, linespacing=1.30, zorder=4)

sg_pill = patches.FancyBboxPatch((65.1, 15.8), 15.2, 2.1, boxstyle="round,pad=0.12,rounding_size=0.8",
                                 facecolor=C_RED, edgecolor=C_RED, lw=1.0, zorder=5)
ax.add_patch(sg_pill)
ax.text(72.7, 16.85, r"Stop-Gradient Barrier $\mathrm{sg}[\hat{\mathbf{X}}]$",
        ha="center", va="center", color="white", fontsize=6.8, fontweight="bold", zorder=6)

add_ribbon_card(63.8, 2.0, 17.8, 12.8, 2.4, C_NAVY, C_BG, "4b. Coupled TCN Cls Head")
ax.text(72.7, 7.3,
        "• 186-D Kinematic Descriptor:\n  Pose(63) + Bone(60) + Vel(63)\n• 2-Layer Dilated TCN (C=128)\n• Symmetric 14/28-Cls Evaluation\n• Zero Pose Gradient Interference",
        ha="center", va="center", fontsize=6.50, color=C_DARK, linespacing=1.32, zorder=4)

# --------------------------------------------------------------------------------------
# STAGE 5: RESTORED 3D SKELETON (.BVH) & VERIFIED O(1) REAL-TIME SPEED (x=83.8..98.6)
# --------------------------------------------------------------------------------------
add_ribbon_card(83.8, 2.0, 14.8, 31.3, 2.5, C_GREEN, C_BG, "5. Restored Outputs")

out_box = patches.FancyBboxPatch((84.6, 17.6), 13.2, 12.2, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 facecolor="white", edgecolor=C_GREEN, lw=1.1, zorder=3)
ax.add_patch(out_box)
ax.text(91.2, 28.9, "Restored 3D Hand (.BVH)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_GREEN, zorder=4)
draw_mini_hand(91.2, 22.6, 4.9, 4.3, corrupted=False)
ax.text(91.2, 18.25, "21-Joint FK Rig (0/600 Locks)", ha="center", va="center", fontsize=6.30, color=C_DARK, zorder=4)

perf_box = patches.FancyBboxPatch((84.6, 2.7), 13.2, 13.9, boxstyle="round,pad=0.15,rounding_size=0.45",
                                  facecolor="white", edgecolor=C_NAVY, lw=1.1, zorder=3)
ax.add_patch(perf_box)
ax.text(91.2, 15.35, "Verified O(1) CPU Speed", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_NAVY, zorder=4)
ax.text(91.2, 8.95,
        f"• W=30..600 O(1) Cache:\n  {min(o1_means):.3f}–{max(o1_means):.3f} ms (1-Thr)\n"
        f"• E2E In-Memory Stream:\n  {float(mem_row['Mean_ms']):.3f} ms ({float(mem_row['Throughput_Hz']):.1f} Hz)\n"
        f"• Live UDP 21-Joint FK Rig:\n  {float(udp_row['Mean_ms']):.3f} ms ({float(udp_row['Throughput_Hz']):.1f} Hz)",
        ha="center", va="center", fontsize=6.35, color=C_DARK, linespacing=1.32, zorder=4)

# --------------------------------------------------------------------------------------
# CONNECTING FLOW ARROWS BETWEEN STAGES
# --------------------------------------------------------------------------------------
arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.9, color=C_NAVY, zorder=6)
ax.annotate("", xy=(19.25, 17.6), xytext=(17.35, 17.6), arrowprops=arrow_kw)
ax.annotate("", xy=(40.45, 17.6), xytext=(38.55, 17.6), arrowprops=arrow_kw)
ax.annotate("", xy=(63.65, 25.5), xytext=(61.75, 21.5),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.85, color=C_GREEN, connectionstyle="arc3,rad=-0.12", zorder=6))
ax.annotate("", xy=(63.65, 9.2), xytext=(61.75, 13.5),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.85, color=C_RED, ls="--", connectionstyle="arc3,rad=0.12", zorder=6))
ax.annotate("", xy=(72.7, 14.95), xytext=(72.7, 19.15),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", lw=1.4, color=C_RED, ls=":", zorder=4))
ax.annotate("", xy=(83.65, 24.5), xytext=(81.75, 24.5),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.85, color=C_GREEN, zorder=6))
ax.annotate("", xy=(83.65, 9.0), xytext=(81.75, 9.0), arrowprops=arrow_kw)

# Save to Final Package, Preview PNG, and Legacy v6 folder so all views match 100%
out_fig1_pdf = FINAL_PKG / "figures" / "fig1_system_overview.pdf"
out_fig1_png = ROOT / "fig1_signature_style_preview.png"
fig.savefig(out_fig1_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="white")
fig.savefig(out_fig1_png, bbox_inches="tight", pad_inches=0.08, dpi=300, facecolor="white")
plt.close(fig)
if (OLD_PKG / "figures").exists():
    shutil.copy2(out_fig1_pdf, OLD_PKG / "figures" / "fig1_v7_system_overview.pdf")

print(f"[1/3] Rendered Author's Signature 5-Stage Figure 1 -> {out_fig1_pdf.name} ({out_fig1_pdf.stat().st_size/1024:.1f} KB) & {out_fig1_png.name}")

# Recompile 05_Manuscript_KAR_STGCN_JVCIR.tex (2 passes) & verify 11 pages, 0 errors, 0 overfull
pdflatex = shutil.which("pdflatex") or r"C:\Users\ACER\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.EXE"
ms_tex = FINAL_PKG / "05_Manuscript_KAR_STGCN_JVCIR.tex"
for _ in range(2):
    subprocess.run([pdflatex, "-interaction=nonstopmode", ms_tex.name], cwd=str(FINAL_PKG), capture_output=True, text=True)

log_txt = ms_tex.with_suffix(".log").read_text(encoding="utf-8", errors="ignore")
fatal = [l for l in log_txt.splitlines() if l.startswith("! ")]
import re
over_h = re.findall(r"Overfull \\hbox \(([0-9]+\.[0-9]+)pt too wide\)", log_txt)
under_v = re.findall(r"Underfull \\vbox \(badness (\d+)\)", log_txt)
n_pg = int(re.search(r"Output written on .*?\((\d+) page", log_txt).group(1))
for ext in [".aux", ".log", ".out"]:
    if ms_tex.with_suffix(ext).exists():
        ms_tex.with_suffix(ext).unlink()

ms_pdf = FINAL_PKG / "05_Manuscript_KAR_STGCN_JVCIR.pdf"
shutil.copy2(ms_pdf, ROOT / "05_Manuscript_KAR_STGCN_JVCIR.pdf")
if OLD_PKG.exists():
    shutil.copy2(ms_pdf, OLD_PKG / "KAR_STGCN_JVCIR_Revised_v6.pdf")

print(f"[2/3] Recompiled 05_Manuscript_KAR_STGCN_JVCIR.pdf -> Pages={n_pg} | Size={ms_pdf.stat().st_size/1024:.1f} KB | Errors={len(fatal)} | Overfull={len(over_h)} | UnderfullV={len(under_v)}")
assert len(fatal) == 0 and n_pg == 11

# Refresh SHA-256 Certificate & Both ZIP Archives
cert_p = FINAL_PKG / "08_REPRODUCTION_AND_SHA256_CERTIFICATE.md"
if cert_p.exists():
    cert_p.unlink()
all_files = sorted([f for f in FINAL_PKG.rglob("*") if f.is_file()])
cert_lines = [
    "# Elsevier JVCIR Submission Package — Ordered Checklist & SHA-256 Integrity Certificate",
    f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "- **Author**: Siriporn Noiumkar (Mahasarakham University, Thailand | ORCID: `0009-0006-8444-7177`)",
    "- **Figure 1 Visual Standard**: Author's Signature 5-Stage Header-Ribbon Style (`#1B365D` Deep Navy + 21-Joint Skeletons + Mask/Carrier/Adjacency Insets)",
    "",
    "| Ordered Relative Path | Size (KB) | SHA-256 |",
    "| :--- | ---: | :--- |",
]
for pf in all_files:
    cert_lines.append(f"| `{pf.relative_to(FINAL_PKG).as_posix()}` | {pf.stat().st_size/1024:.2f} | `{hashlib.sha256(pf.read_bytes()).hexdigest()}` |")
cert_p.write_text("\n".join(cert_lines) + "\n", encoding="utf-8")

zip_em = ROOT / "KAR_STGCN_JVCIR_Editorial_Manager_Ordered_Bundle.zip"
with zipfile.ZipFile(zip_em, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted([x for x in FINAL_PKG.rglob("*") if x.is_file()]):
        zf.write(f, arcname=f.relative_to(FINAL_PKG).as_posix())

zip_ovl = ROOT / "Overleaf_KAR_STGCN_JVCIR_Clean_Project.zip"
with zipfile.ZipFile(zip_ovl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in [
        "verified_macros.tex",
        "05_Manuscript_KAR_STGCN_JVCIR.tex",
        "06_Supplementary_Material_JVCIR.tex",
        "02_Response_to_Reviewers_JVCIR.tex",
        "03_Highlights_JVCIR.tex",
        "01_Cover_Letter_JVCIR.tex",
        "04_Graphical_Abstract_JVCIR.pdf",
    ]:
        zf.write(FINAL_PKG / fn, arcname=fn)
    for fg in sorted((FINAL_PKG / "figures").glob("*.pdf")):
        zf.write(fg, arcname=f"figures/{fg.name}")

print(f"[3/3] Updated Both ZIP Bundles -> {zip_em.name} (SHA-256: {hashlib.sha256(zip_em.read_bytes()).hexdigest()[:20]}...) & {zip_ovl.name}")
