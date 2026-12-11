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
## Quick 1-Click Verification (Runs in < 5 Seconds)

```bash
pip install -r requirements.txt
python causality_test.py
python verify_v5_tables.py
```

## Repository Layout

```text
KAR-STGCN-3D-Hand-Restoration/
|-- kar_stgcn_core.py                           # Guarded normalizer, 21-joint graph & SO(3) helpers
|-- kar_stgcn_v4_refactored.py                  # KAR-STGCN (489,365 params), O(1) cache & Fair Baselines
|-- kar_stgcn_v5_o1_stream.pt                   # TorchScript C++ O(1) streaming engine (~2.0 MB)
|-- v5_verified_metrics.py                      # Analytical SO(3) .bvh FK/IK metrology & TOST
|-- kar_bench_studio.py                         # KAR-Bench Studio 3D .bvh retargeting toolbox
|-- causality_test.py                           # Zero-lookahead causality & edge-case test suite
|-- verify_v5_tables.py                         # Standalone parameter, O(1), .bvh & CSV-to-LaTeX verifier
|-- lmc2_automated_downloader.py                # Public dataset fetcher (SHREC17, DHG, LMDHG, ML2HP)
|-- lmc2_data_collection_pipeline.py            # Dual-LMC2 stream acquisition & sync pipeline
|-- lmc2_real_dataset_parsers.py                # Canonical 21-joint parsers across 4 benchmarks
|-- lmc2_pytorch_dataset_and_metrics.py         # PyTorch Dataset wrappers & biomechanical metrics
|-- step5_4_2_extract_all_21_ml2hp.py           # Dual-LMC2 ML2HP N=21 skeleton extractor
|-- step6_2_run_real_5fold_benchmarks.py        # Deterministic L1-L4 dropout simulator & RTS runners
|-- step_r3_natural_dropout_and_ood.py          # Fast guarded normalization & GPU 2x2 carrier
|-- step_v2_fair_benchmarks_5seed_subject_cv.py # Symmetric 5-seed training loop & GPU Pi_kin
|-- JVCIR_Submission_Package_v5/                # Complete JVCIR v5 PDF/TeX, response, .bvh & CSVs
|-- manuscript/                                 # Compiled v5 manuscript, highlights & response PDF
|-- scripts_v5/                                 # End-to-end Step 1-7 reproduction & audit scripts
`-- REPRODUCTION_CERTIFICATE.md                 # Hardware specs & SHA-256 verification hashes
```
