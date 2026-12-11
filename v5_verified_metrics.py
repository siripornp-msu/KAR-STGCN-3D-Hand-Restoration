#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verified Metrology, Statistical TOST, SO(3) BVH Retargeting, Capsule Self-Penetration,
and Oracle-Free Geometric-Shadow Selective Gating Module (KAR-STGCN JVCIR v5).
Every equation is analytically specified and audited against numerical edge cases.
"""
import math
import numpy as np
from scipy import stats

# Canonical 21-joint hand kinematic tree: 20 bones (parent, child)
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (0, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]

# Non-adjacent bone pairs for capsule self-penetration (exclude bones sharing a joint
# and palm metacarpal fan bones radiating from wrist joint 0 that naturally touch at palm base)
PALM_BONE_INDICES = {0, 4, 8, 12, 16}
NON_ADJACENT_BONE_PAIRS = []
for a in range(len(HAND_BONES)):
    pa, ca = HAND_BONES[a]
    for b in range(a + 1, len(HAND_BONES)):
        pb, cb = HAND_BONES[b]
        if len({pa, ca} & {pb, cb}) > 0:
            continue
        if a in PALM_BONE_INDICES and b in PALM_BONE_INDICES:
            continue
        NON_ADJACENT_BONE_PAIRS.append((a, b))

# Anatomical phalanx capsule radii (mm): proximal/metacarpal=6.0, intermediate=5.2, distal=4.5
CAPSULE_RADII_MM = np.array([
    5.5, 5.2, 4.8, 4.5,
    6.0, 5.5, 5.0, 4.5,
    6.0, 5.6, 5.1, 4.5,
    5.8, 5.3, 4.9, 4.4,
    5.5, 5.0, 4.6, 4.2,
], dtype=np.float64)


def so3_log_vec(R: np.ndarray) -> np.ndarray:
    """
    Exact SO(3) Logarithm Map: R (..., 3, 3) -> rotation vector omega (..., 3) in radians.
    Handles both theta -> 0 (Taylor expansion) and theta -> pi (symmetric outer-product axis).
    """
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    out = np.zeros((Rf.shape[0], 3), dtype=np.float64)

    tr = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    cos_theta = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    # Skew-symmetric vee vector: [R32 - R23, R13 - R31, R21 - R12] / 2
    vee = 0.5 * np.stack([
        Rf[:, 2, 1] - Rf[:, 1, 2],
        Rf[:, 0, 2] - Rf[:, 2, 0],
        Rf[:, 1, 0] - Rf[:, 0, 1],
    ], axis=-1)

    small = theta < 1e-7
    near_pi = theta > (math.pi - 1e-4)
    regular = (~small) & (~near_pi)

    # Case 1: theta -> 0: omega = (1 + theta^2 / 6) * vee
    if np.any(small):
        t_s = theta[small][:, None]
        out[small] = (1.0 + (t_s * t_s) / 6.0) * vee[small]

    # Case 2: regular 0 < theta < pi: omega = (theta / sin(theta)) * vee
    if np.any(regular):
        t_r = theta[regular][:, None]
        out[regular] = (t_r / np.sin(t_r)) * vee[regular]

    # Case 3: theta -> pi: extract unit axis from (R + I) / 2 = u u^T
    if np.any(near_pi):
        idxs = np.where(near_pi)[0]
        for i in idxs:
            B = 0.5 * (Rf[i] + np.eye(3))
            diag = np.clip(np.diag(B), 0.0, None)
            k = int(np.argmax(diag))
            col = B[:, k]
            norm_c = np.linalg.norm(col)
            if norm_c > 1e-12:
                axis = col / norm_c
            else:
                axis = np.array([1.0, 0.0, 0.0])
            # Disambiguate sign with vee if non-zero
            if np.dot(axis, vee[i]) < 0.0:
                axis = -axis
            out[i] = theta[i] * axis

    return out.reshape(orig_shape + (3,))


def retarget_to_bvh_fk_and_rotations(P_seq: np.ndarray, rest_lengths: np.ndarray = None):
    """
    Analytical single-child kinematic chain BVH retargeting & Forward Kinematics (FK).
    Given 3D joint positions P_seq (T, 21, 3) in mm:
      1. Fixed BVH hierarchy offsets L_rig (20,) are fixed from rest_lengths (or sequence median).
      2. Each bone's local 3D world orientation matrix R_{t,b} in SO(3) aligns canonical rest
         direction e_b with target unit vector u_{t,b} via minimal geodesic rotation (Rodrigues),
         with antiparallel (u . e = -1) guard.
      3. Forward kinematics reconstructs exact BVH world joint coordinates P_fk (T, 21, 3)
         whose bone lengths are strictly constant (0.000 mm flicker by BVH definition!).
    Returns:
      P_fk (T, 21, 3), R_local (T, 20, 3, 3), L_rig (20,)
    """
    P = np.asarray(P_seq, dtype=np.float64)
    T = P.shape[0]
    assert P.shape[1:] == (21, 3), f"Expected (T, 21, 3), got {P.shape}"

    # Compute observed bone lengths
    obs_vecs = np.stack([P[:, c, :] - P[:, p, :] for (p, c) in HAND_BONES], axis=1)  # (T, 20, 3)
    obs_lens = np.linalg.norm(obs_vecs, axis=-1)  # (T, 20)

    if rest_lengths is None:
        L_rig = np.median(obs_lens, axis=0)
        L_rig = np.where(L_rig > 1e-6, L_rig, 1.0)
    else:
        L_rig = np.asarray(rest_lengths, dtype=np.float64)

    # Canonical rest unit directions from frame-median vectors
    med_vecs = np.median(obs_vecs, axis=0)  # (20, 3)
    med_norms = np.linalg.norm(med_vecs, axis=-1, keepdims=True)
    e_rest = np.where(med_norms > 1e-8, med_vecs / np.maximum(med_norms, 1e-8), np.array([0.0, 1.0, 0.0]))

    # Compute world rotation R_world[t, b] mapping e_rest[b] -> unit(obs_vecs[t, b])
    R_world = np.zeros((T, 20, 3, 3), dtype=np.float64)
    for b in range(20):
        e0 = e_rest[b]
        for t in range(T):
            v = obs_vecs[t, b]
            vn = np.linalg.norm(v)
            if vn < 1e-8:
                u = e0 if t == 0 else (R_world[t - 1, b] @ e0)
            else:
                u = v / vn
            c = float(np.clip(np.dot(e0, u), -1.0, 1.0))
            if c > 1.0 - 1e-10:
                R_world[t, b] = np.eye(3)
            elif c < -1.0 + 1e-8:
                # Antiparallel 180-deg guard: choose orthogonal axis deterministically
                ortho = np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                ax = np.cross(e0, ortho)
                ax /= np.linalg.norm(ax)
                R_world[t, b] = -np.eye(3) + 2.0 * np.outer(ax, ax)
            else:
                vx = np.cross(e0, u)
                s = np.linalg.norm(vx)
                K = np.array([
                    [0.0, -vx[2], vx[1]],
                    [vx[2], 0.0, -vx[0]],
                    [-vx[1], vx[0], 0.0],
                ], dtype=np.float64)
                R_world[t, b] = np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))

    # Convert to parent-relative local BVH joint rotations & run exact Forward Kinematics
    parent_bone_of_joint = {c: idx for idx, (p, c) in enumerate(HAND_BONES)}
    R_local = np.zeros_like(R_world)
    P_fk = np.zeros_like(P)
    P_fk[:, 0, :] = P[:, 0, :]  # Root (wrist) translation channel in BVH

    for b, (p, c) in enumerate(HAND_BONES):
        if p == 0:
            R_local[:, b] = R_world[:, b]
        else:
            pb = parent_bone_of_joint[p]
            R_local[:, b] = np.einsum("tji,tjk->tik", R_world[:, pb], R_world[:, b])
        # Exact FK position with fixed BVH offset L_rig[b] * e_rest[b]
        offset_vec = L_rig[b] * e_rest[b]
        P_fk[:, c, :] = P_fk[:, p, :] + np.einsum("tij,j->ti", R_world[:, b], offset_vec)

    return P_fk, R_local, L_rig


def segment_to_segment_distance_batch(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Exact vectorized shortest Euclidean distance between 3D line segments [p1, q1] and [p2, q2].
    Handles degenerate zero-length segments and collinear/parallel segments without division by zero.
    Shapes: p1, q1, p2, q2 of shape (..., 3) -> returns distances (...)
    """
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b

    s = np.where(denom > 1e-10, np.clip((b * f - c * e) / np.where(denom > 1e-10, denom, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.where(e > 1e-10, e, 1.0)

    t_lt0 = t < 0.0
    t_gt1 = t > 1.0
    t = np.clip(t, 0.0, 1.0)

    s_when_t0 = np.where(a > 1e-10, np.clip(-c / np.where(a > 1e-10, a, 1.0), 0.0, 1.0), 0.0)
    s_when_t1 = np.where(a > 1e-10, np.clip((b - c) / np.where(a > 1e-10, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t_lt0, s_when_t0, np.where(t_gt1, s_when_t1, s))
    # Zero-out t if segment 2 is degenerate
    t = np.where(e <= 1e-10, 0.0, t)
    s = np.where(a <= 1e-10, 0.0, s)

    closest1 = p1 + s[..., None] * d1
    closest2 = p2 + t[..., None] * d2
    return np.linalg.norm(closest1 - closest2, axis=-1)


def compute_true_bvh_metrics(P_pred: np.ndarray, rest_lengths: np.ndarray = None, fps: float = 60.0) -> dict:
    """
    Computes mathematically valid BVH retargeted metrics on (N, T, 21, 3) or (T, 21, 3):
      - PreRetarget_BL_Flicker_mm: frame-to-frame bone-length change BEFORE BVH retargeting
      - BVH_PostRetarget_BL_Flicker_mm: verified ~0.000 mm after BVH FK (sanity check)
      - IK_Fit_Residual_mm: ||FK(theta_t, L_rig) - P_pred||_2 averaged across all joints/frames
      - Angular_Accel_Jitter_deg_s2: SO(3) geodesic angular acceleration ||omega_t - omega_{t+1}|| * fps^2
      - Rot_Pop_P99_deg: 99th percentile single-frame local joint rotation step (deg/frame)
      - Capsule_SelfPen_pct: % of non-adjacent phalanx capsule pairs penetrating (d_seg < r_a + r_b)
    """
    arr = np.asarray(P_pred, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[None, ...]
    N, T, _, _ = arr.shape

    pre_flick, post_flick, ik_res, ang_jit, all_steps, self_pen = [], [], [], [], [], []

    for n in range(N):
        seq = arr[n]
        # Pre-retarget 3D bone lengths
        bvecs_pre = np.stack([seq[:, c] - seq[:, p] for (p, c) in HAND_BONES], axis=1)
        bl_pre = np.linalg.norm(bvecs_pre, axis=-1)
        pre_flick.append(float(np.mean(np.abs(np.diff(bl_pre, axis=0)))))

        rl = None if rest_lengths is None else (rest_lengths[n] if np.ndim(rest_lengths) == 2 else rest_lengths)
        P_fk, R_loc, _ = retarget_to_bvh_fk_and_rotations(seq, rl)

        bvecs_post = np.stack([P_fk[:, c] - P_fk[:, p] for (p, c) in HAND_BONES], axis=1)
        bl_post = np.linalg.norm(bvecs_post, axis=-1)
        post_flick.append(float(np.mean(np.abs(np.diff(bl_post, axis=0)))))

        # 1. IK Retargeting Residual (mm)
        ik_res.append(float(np.mean(np.linalg.norm(P_fk - seq, axis=-1))))

        # 2. Geodesic SO(3) angular velocity & acceleration on local BVH rotations
        # dR_t = R_{t-1}^T R_t -> shape (T-1, 20, 3, 3)
        dR = np.einsum("tbji,tbjk->tbik", R_loc[:-1], R_loc[1:])
        omega_rad = so3_log_vec(dR)  # (T-1, 20, 3)
        step_deg = np.linalg.norm(omega_rad, axis=-1) * (180.0 / math.pi)
        all_steps.append(step_deg.ravel())

        if T >= 3:
            d_omega_deg = np.linalg.norm(omega_rad[1:] - omega_rad[:-1], axis=-1) * (180.0 / math.pi)
            ang_jit.append(float(np.mean(d_omega_deg) * (fps * fps)))
        else:
            ang_jit.append(0.0)

        # 3. Capsule Self-Penetration on retargeted BVH FK skeleton
        idx_a = [pair[0] for pair in NON_ADJACENT_BONE_PAIRS]
        idx_b = [pair[1] for pair in NON_ADJACENT_BONE_PAIRS]
        pa0 = np.stack([P_fk[:, HAND_BONES[i][0]] for i in idx_a], axis=1)
        pa1 = np.stack([P_fk[:, HAND_BONES[i][1]] for i in idx_a], axis=1)
        pb0 = np.stack([P_fk[:, HAND_BONES[i][0]] for i in idx_b], axis=1)
        pb1 = np.stack([P_fk[:, HAND_BONES[i][1]] for i in idx_b], axis=1)
        dists = segment_to_segment_distance_batch(pa0, pa1, pb0, pb1)  # (T, P)
        rad_sum = (CAPSULE_RADII_MM[idx_a] + CAPSULE_RADII_MM[idx_b])[None, :]
        self_pen.append(float(np.mean(dists < rad_sum) * 100.0))

    cat_steps = np.concatenate(all_steps) if all_steps else np.zeros(1)
    return {
        "PreRetarget_BL_Flicker_mm": float(np.mean(pre_flick)),
        "BVH_PostRetarget_BL_Flicker_mm": float(np.mean(post_flick)),
        "IK_Fit_Residual_mm": float(np.mean(ik_res)),
        "Angular_Accel_Jitter_deg_s2": float(np.mean(ang_jit)),
        "Rot_Pop_P99_deg": float(np.percentile(cat_steps, 99.0)),
        "Capsule_SelfPen_pct": float(np.mean(self_pen)),
    }


def classify_paired_tost_and_superiority(
    kar_subj: np.ndarray,
    base_subj: np.ndarray,
    delta_margin: float,
    p_holm: float = None,
) -> dict:
    """
    Rigorous Subject-Level Paired Statistics + Schuirmann's Two One-Sided Tests (TOST).
    Delta_i = KAR_i - Base_i (negative => KAR has lower error).
    Strict CI-respecting decision rules (eliminates Reviewer Critique #3):
      - Equivalent within +-delta: 90% CI strictly inside (-delta, +delta) [p_TOST < 0.05]
      - Practically Superior (|Delta| > delta): ENTIRE 95% CI < -delta (ci95_hi < -delta) & p_eff < 0.05
      - Practically Inferior (|Delta| > delta): ENTIRE 95% CI > +delta (ci95_lo > +delta) & p_eff < 0.05
      - Stat. Better / Worse (Margin-Inconclusive): 95% CI excludes 0 (p_eff < 0.05) but straddles +-delta
      - Inconclusive / Indistinguishable: otherwise
    """
    x = np.asarray(kar_subj, dtype=np.float64)
    y = np.asarray(base_subj, dtype=np.float64)
    assert x.shape == y.shape and x.ndim == 1 and len(x) >= 3
    n = len(x)
    diff = x - y
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n) if sd_d > 0 else 0.0
    df = n - 1

    if se_d == 0.0:
        ci95_lo = ci95_hi = ci90_lo = ci90_hi = mean_d
        p_t = 1.0 if mean_d == 0.0 else 0.0
        p_tost = 0.0 if abs(mean_d) < delta_margin else 1.0
        p_wilcox = p_t
    else:
        t95 = float(stats.t.ppf(0.975, df))
        t90 = float(stats.t.ppf(0.95, df))
        ci95_lo, ci95_hi = mean_d - t95 * se_d, mean_d + t95 * se_d
        ci90_lo, ci90_hi = mean_d - t90 * se_d, mean_d + t90 * se_d
        _, p_t = stats.ttest_rel(x, y)
        p_t = float(p_t)
        # Schuirmann's TOST: H01: mu <= -delta, H02: mu >= +delta
        t_lo = (mean_d - (-delta_margin)) / se_d
        t_hi = (delta_margin - mean_d) / se_d
        p1 = float(1.0 - stats.t.cdf(t_lo, df))
        p2 = float(1.0 - stats.t.cdf(t_hi, df))
        p_tost = max(p1, p2)
        try:
            _, p_wilcox = stats.wilcoxon(diff)
            p_wilcox = float(p_wilcox)
        except ValueError:
            p_wilcox = 1.0

    p_eff = p_t if p_holm is None else p_holm

    if p_tost < 0.05 and ci90_lo > -delta_margin and ci90_hi < delta_margin:
        verdict = f"Equivalent within +/-{delta_margin:.2f} mm"
    elif p_eff < 0.05 and ci95_hi < -delta_margin:
        verdict = f"KAR Superior (95% CI < -{delta_margin:.2f} mm)"
    elif p_eff < 0.05 and ci95_lo > delta_margin:
        verdict = f"Baseline Superior (95% CI > +{delta_margin:.2f} mm)"
    elif p_eff < 0.05 and mean_d < 0.0:
        verdict = f"KAR Stat. Better (Margin-Inconclusive)"
    elif p_eff < 0.05 and mean_d > 0.0:
        verdict = f"Baseline Stat. Better (Margin-Inconclusive)"
    else:
        verdict = "No Stat. Diff. (Inconclusive)"

    return {
        "N": n,
        "KAR_Mean": float(np.mean(x)),
        "KAR_SD": float(np.std(x, ddof=1)),
        "Base_Mean": float(np.mean(y)),
        "Base_SD": float(np.std(y, ddof=1)),
        "Delta_Mean": mean_d,
        "Delta_SD": sd_d,
        "CI95_Lo": ci95_lo,
        "CI95_Hi": ci95_hi,
        "CI90_Lo": ci90_lo,
        "CI90_Hi": ci90_hi,
        "p_paired_t": p_t,
        "p_wilcoxon": p_wilcox,
        "p_TOST": p_tost,
        "Margin_mm": delta_margin,
        "Verdict": verdict,
    }


def compute_oracle_free_shadow_gate(
    P_horiz: np.ndarray,
    sensor_ray_dir: np.ndarray = np.array([0.0, -1.0, 0.0]),
    bone_tol: float = 0.14,
    shadow_depth_mm: float = 12.0,
) -> np.ndarray:
    """
    STRICTLY ORACLE-FREE Geometric-Shadow & Bone-Distortion Selective Gate g_{t,j} in {0, 1}.
    Uses ONLY horizontal-sensor observations P_horiz (T, 21, 3) (ZERO vertical reference access!).
    A distal/intermediate joint j is gated for neural correction iff:
      (a) It lies behind the palm plane along sensor_ray_dir by > shadow_depth_mm while flexed, OR
      (b) Its incident bone length deviates from the sequence median by > bone_tol, OR
      (c) Its instantaneous frame-to-frame jump exceeds 45 mm (tracking snap).
    Wrist (0) and palm-base MCP joints (1, 5, 9, 13, 17) are anchored unless bone/jump anomaly occurs.
    """
    P = np.asarray(P_horiz, dtype=np.float64)
    T = P.shape[0]
    ray = np.asarray(sensor_ray_dir, dtype=np.float64)
    ray = ray / np.maximum(np.linalg.norm(ray), 1e-12)

    gate = np.zeros((T, 21), dtype=np.float64)

    # 1. Bone-length anomaly from P_horiz alone
    bvecs = np.stack([P[:, c] - P[:, p] for (p, c) in HAND_BONES], axis=1)  # (T, 20, 3)
    blens = np.linalg.norm(bvecs, axis=-1)  # (T, 20)
    bmed = np.maximum(np.median(blens, axis=0, keepdims=True), 1.0)
    b_err = np.abs(blens - bmed) / bmed  # (T, 20)
    for b, (p, c) in enumerate(HAND_BONES):
        gate[:, c] = np.maximum(gate[:, c], (b_err[:, b] > bone_tol).astype(np.float64))

    # 2. Temporal velocity snap (> 45 mm/frame) from P_horiz alone
    if T >= 2:
        jmp = np.linalg.norm(np.diff(P, axis=0), axis=-1)  # (T-1, 21)
        snap = jmp > 45.0
        gate[1:, :] = np.maximum(gate[1:, :], snap.astype(np.float64))

    # 3. Palm-plane self-shadowing along horizontal optical axis
    palm_center = 0.25 * (P[:, 0] + P[:, 5] + P[:, 9] + P[:, 17])  # (T, 3)
    v1 = P[:, 5] - P[:, 0]
    v2 = P[:, 17] - P[:, 0]
    n_palm = np.cross(v1, v2)
    n_norm = np.linalg.norm(n_palm, axis=-1, keepdims=True)
    n_palm = np.where(n_norm > 1e-8, n_palm / np.maximum(n_norm, 1e-8), ray[None, :])

    # Distal & intermediate phalanges {3,4, 7,8, 11,12, 15,16, 19,20}
    distal_joints = [3, 4, 7, 8, 11, 12, 15, 16, 19, 20]
    mcp_map = {3: 2, 4: 2, 7: 5, 8: 5, 11: 9, 12: 9, 15: 13, 16: 13, 19: 17, 20: 17}
    for j in distal_joints:
        rel = P[:, j] - palm_center
        depth_along_ray = np.sum(rel * ray[None, :], axis=-1)
        # Flexed proximity toward palm center (< 65 mm) while behind palm center along ray
        dist_to_palm = np.linalg.norm(rel, axis=-1)
        dist_to_mcp = np.linalg.norm(P[:, j] - P[:, mcp_map[j]], axis=-1)
        in_shadow = (depth_along_ray > shadow_depth_mm) & ((dist_to_palm < 68.0) | (dist_to_mcp < 38.0))
        gate[:, j] = np.maximum(gate[:, j], in_shadow.astype(np.float64))

    return gate
