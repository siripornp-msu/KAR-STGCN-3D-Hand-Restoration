# KAR-STGCN & KAR-Bench Studio (v2.1.0)

**Kinematic-Aware Spatio-Temporal Graph Convolutional Network with Visibility-Guarded L2 Bone Normalization for 3D Hand Skeletal Restoration and Gesture Recognition under Optical Tracking Dropouts**

- **Author:** Siriporn Noiumkar (Department of Creative Media, Faculty of Informatics, Mahasarakham University, Thailand | ORCID: `0009-0006-8444-7177`)
- **Target Venue:** *Journal of Visual Communication and Image Representation* (Elsevier)

## Clean Repository Structure
```text
KAR-STGCN-3D-Hand-Restoration/
|-- kar_stgcn_core.py               # Guarded L2 Normalizer (Sys.A/B), KAR-STGCN (0.422M), O(1) Streamer & .BVH Exporter
|-- kar_stgcn_system_b_real.pt      # Serialized TorchScript C++ weights (1.694 MB)
|-- causality_test.py               # 8-test suite proving 0.000000 mm future-frame leakage
|-- verify_tables_v21.py            # 27-point automated audit syncing CSV/JSON logs with manuscript tables
|-- REPRODUCTION_CERTIFICATE.md     # Hardware specs (NVIDIA RTX 2050) & SHA-256 checksums
|-- JVCI_Final_Figures/             # Publication vector figures (PDF/PNG) & real exported 3D rig (.bvh)
|-- manuscript/                     # JVCI LaTeX source, compiled PDF, and Highlights
|-- results_real_execution_v21/     # 5-fold subject-independent CSVs & master JSON bundle
+-- scripts/                        # Public dataset builders, 5-fold GPU trainers, and latency profiler
```

## Key Empirical Results (100% Real Execution)
| Benchmark (N Subjects) | Modality | KAR-STGCN MPJPE_miss | CTR-GCN MPJPE_miss | Reduction | p_Holm |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SHREC'17** (N=28, L3) | Depth (30 fps) | **20.67 mm** | 60.77 mm | **-66.0%** | 1.24e-18 |
| **SHREC'17** (N=28, L4) | Depth (30 fps) | **22.01 mm** | 61.09 mm | **-64.0%** | 2.72e-19 |
| **DHG-14/28** (N=20, L4) | Depth (30 fps) | **15.74 mm** | 50.28 mm | **-68.7%** | 2.15e-13 |
| **LMDHG** (N=21, 5-Fold) | LMC1 IR (60 fps) | **27.92 mm** | 73.37 mm | **-61.9%** | 1.53e-14 |
| **Dual-LMC2 ML2HP** (N=21) | Dual-LMC2 (120 Hz) | **25.71 mm** | 97.91 mm | **-73.7%** | 4.57e-12 |

- **Streaming Latency (NVIDIA GeForce RTX 2050, 4 GB VRAM, 1,000 trials):** `1.34 ms` GPU forward | `1.61 ms` O(1) causal streaming | `1.67 ms` online `.bvh` retargeting (< 8.33 ms at 120 Hz).

## Quick Verification (< 5 Seconds)
```bash
pip install -r requirements.txt
python causality_test.py
python verify_tables_v21.py
```
