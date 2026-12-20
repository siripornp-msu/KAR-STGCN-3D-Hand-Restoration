# Fair-Input 3D Hand Trajectory Restoration (KAR-STGCN)

- **Permanent Zenodo Archive (DOI):** [10.5281/zenodo.25130494](https://doi.org/10.5281/zenodo.25130494)
- **GitHub Repository:** [https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration](https://github.com/siripornp-msu/KAR-STGCN-3D-Hand-Restoration)
- **Author:** Siriporn Noiumkar (Department of New Media, Faculty of Informatics, Mahasarakham University, Thailand | Email: `siriporn.p@msu.ac.th` | ORCID: `0009-0006-8444-7177`)
- **Release Date:** December 20, 2026

Official PyTorch & TorchScript source code, `CausalRingBufferStreamer` true O(1) streaming engine, 3D `.bvh` skeletal character animations, and SHA-256 verified CSV experimental logs accompanying the manuscript:

> **Fair-Input 3D Hand Trajectory Restoration: Parameter-Free State-Space Stabilization, O(1) Causal Streaming, and Regime-Matched SO(3) Character Retargeting**

## Repository Structure

- `kar_stgcn_core.py`, `kar_stgcn_models.py`, `kar_stgcn_metrics.py`, `kar_stgcn_v6_kinematics_and_stats.py` — Core model architectures, 3D/4D kinematic projection, parameter-free state-space carrier stabilization, and evaluation metrics.
- `kar_stgcn_v7_canonical_o1_stream.pt` — Exported TorchScript causal O(1) ring-buffer streaming engine.
- `causality_test.py` — Standalone zero-lookahead causality and edge-case verification suite (8 unit tests).
- `reproducibility_audit/` — Automated SHA-256 integrity manifests (`SHA256SUMS.txt`, `sha256_manifest.json`) and verification scripts.

## Quick Integrity & Causality Verification

    pip install -r requirements.txt
    python causality_test.py
    python reproducibility_audit/verify_manifest_consistency.py
