#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KAR-STGCN v2.1 — 8-Test Edge-Case, Ring-Buffer Equivalence & Strict Causality Suite
"""

import unittest
import numpy as np
import torch
from kar_stgcn_core import (
    CausalVisibilityDetector,
    VisibilityGuardedNormalizer,
    CausalRingBufferStreamer,
    KARSTGCN,
    so3_kabsch_align,
    compute_biomechanical_angles_and_bvh,
)


def holm_bonferroni_stepdown(raw_p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(raw_p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    scaled = np.minimum(1.0, sorted_p * (m - np.arange(m)))
    monotonic = np.maximum.accumulate(scaled)
    adjusted = np.empty_like(monotonic)
    adjusted[order] = monotonic
    return adjusted


class TestKARSTGCNEdgeCasesAndCausality(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        self.detector = CausalVisibilityDetector()
        self.normalizer = VisibilityGuardedNormalizer(window_size=120)
        self.model_sys_b = KARSTGCN(num_joints=21, num_classes=14, causal=True).eval()

    def _sample_stream(self, T: int = 60) -> np.ndarray:
        seq = np.random.uniform(-35.0, 35.0, size=(T, 21, 3)).astype(np.float32)
        seq[:, 0, :] = np.array([0.0, 0.0, 240.0], dtype=np.float32)
        seq[:, 9, :] = seq[:, 0, :] + np.array([0.0, 82.0, 0.0], dtype=np.float32)
        seq[18:30, :, :] = 0.0
        return seq

    def test_01_nan_and_inf_packet_guard(self):
        seq = self._sample_stream()
        seq[5, 4, :] = np.nan
        seq[12, 0, :] = np.inf
        seq[13, 9, :] = -np.inf
        v_hat, p_clean = self.detector(seq)
        self.assertEqual(v_hat[5, 4], 0.0)
        self.assertEqual(v_hat[12, 0], 0.0)
        self.assertEqual(v_hat[13, 9], 0.0)
        p_tilde, _, _ = self.normalizer.normalize_system_b_causal(p_clean, v_hat)
        with torch.no_grad():
            x_hat, logits = self.model_sys_b(torch.from_numpy(p_tilde[None]), torch.from_numpy(v_hat[None]))
        self.assertTrue(torch.isfinite(x_hat).all().item())
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_02_recovery_frame_not_falsely_dropped(self):
        seq = self._sample_stream()
        v_hat, _ = self.detector(seq)
        self.assertEqual(v_hat[29, 0], 0.0)
        self.assertEqual(v_hat[30, 0], 1.0)

    def test_03_all_zero_startup_singularity_guard(self):
        seq_zeros = np.zeros((60, 21, 3), dtype=np.float32)
        v_hat, p_clean = self.detector(seq_zeros)
        p_tilde, _, d_sc = self.normalizer.normalize_system_b_causal(p_clean, v_hat)
        self.assertTrue(np.all(d_sc == 80.0))
        self.assertTrue(np.isfinite(p_tilde).all())

    def test_04_end_to_end_system_b_zero_lookahead(self):
        seq_a = self._sample_stream()
        v_a, cl_a = self.detector(seq_a)
        nt_a, wr_a, ds_a = self.normalizer.normalize_system_b_causal(cl_a, v_a)
        with torch.no_grad():
            xh_a, _ = self.model_sys_b(torch.from_numpy(nt_a[None]), torch.from_numpy(v_a[None]))
            mm_a = self.normalizer.denormalize(xh_a, torch.from_numpy(wr_a[None]), torch.from_numpy(ds_a[None]))

        for t_cut in [0, 8, 22, 30, 47]:
            seq_b = seq_a.copy()
            seq_b[t_cut + 1:] = np.random.uniform(-99999.0, 99999.0, size=seq_b[t_cut + 1:].shape).astype(np.float32)
            v_b, cl_b = self.detector(seq_b)
            nt_b, wr_b, ds_b = self.normalizer.normalize_system_b_causal(cl_b, v_b)
            with torch.no_grad():
                xh_b, _ = self.model_sys_b(torch.from_numpy(nt_b[None]), torch.from_numpy(v_b[None]))
                mm_b = self.normalizer.denormalize(xh_b, torch.from_numpy(wr_b[None]), torch.from_numpy(ds_b[None]))
            diff = torch.max(torch.abs(mm_a[:, :t_cut + 1] - mm_b[:, :t_cut + 1])).item()
            self.assertEqual(diff, 0.0, f"Future leakage detected at t_cut={t_cut}: {diff}")

    def test_05_so3_kabsch_reflection_guard(self):
        src = np.random.randn(21, 3)
        dst = src.copy()
        dst[:, 2] *= -1.0
        _, R, _ = so3_kabsch_align(src, dst)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)

    def test_06_bvh_collinear_arccos_stability(self):
        pos = np.zeros((10, 21, 3), dtype=np.float32)
        for j in range(1, 21):
            pos[:, j, 1] = float(j * 10.0)
        pos[3, :, :] = 0.0
        res = compute_biomechanical_angles_and_bvh(pos)
        self.assertTrue(np.isfinite(res["angles_deg"]).all())

    def test_07_holm_bonferroni_monotonicity(self):
        p_raw = np.array([1e-12, 2e-12, 3e-12, 4e-12, 5e-12, 0.0003653, 0.0003994])
        p_holm = holm_bonferroni_stepdown(p_raw)
        self.assertAlmostEqual(p_holm[5], 0.0007306, places=6)
        self.assertAlmostEqual(p_holm[6], 0.0007306, places=6)

    def test_08_o1_ring_buffer_equivalence(self):
        """Edge Case 8: O(1) CausalRingBufferStreamer matches full batch prefix to <1e-5 mm."""
        seq = self._sample_stream(T=60)
        v_batch, cl_batch = self.detector(seq)
        nt_batch, wr_batch, ds_batch = self.normalizer.normalize_system_b_causal(cl_batch, v_batch)

        streamer = CausalRingBufferStreamer(fifo_len=60, median_window=120)
        for t in range(60):
            buf_x, buf_v, wr_t, ds_t = streamer.push_frame(seq[t])

        self.assertLess(float(np.max(np.abs(buf_x[0] - nt_batch))), 1e-6)
        self.assertEqual(float(np.max(np.abs(buf_v[0] - v_batch))), 0.0)
        with torch.no_grad():
            xh_b, _ = self.model_sys_b(torch.from_numpy(nt_batch[None]), torch.from_numpy(v_batch[None]))
            xh_s, _ = self.model_sys_b(torch.from_numpy(buf_x), torch.from_numpy(buf_v))
        self.assertLess(torch.max(torch.abs(xh_b[0, -1] - xh_s[0, -1])).item(), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
