# KAR-STGCN v2.1.0  100% Real-Execution Reproduction Certificate

- **Hardware:** `NVIDIA GeForce RTX 2050` (PyTorch `2.6.0+cu124`, CUDA `12.4`)
- **Model Complexity:** `422,072` parameters | `0.451 GFLOPs` | `1.727 MB` TorchScript | `22.43 MB` VRAM
- **Three-Tier Latency (1,000 trials):** Tier-1 Fwd `1.342 ms` | Tier-2 Causal Stream `1.613 ms` | Tier-3 `.bvh` `1.663 ms`

## Verified SHA-256 Checksums (All 11 Empirical CSV Logs)
| File | SHA-256 |
| :--- | :--- |
| `dataset_manifest.csv` | `0824b1d10e46730ed5fe91427f56fba9c7c0206842775cf9d7a6643c00ff52cd` |
| `deployment_benchmark.csv` | `4933d3ed9d9f18160c17a4a5935235006144e09707e3091ea9777c61035aa5b4` |
| `per_subject_oof_metrics.csv` | `ffe479cbd3acde2d7926f6251e150e9374db531063dc8d612f49db0a84fb54f5` |
| `real_main_benchmarks_summary.csv` | `fafada59dc1fba158e12700008c0eddd58a3376c4c7193315d7d2fa90acdb7c1` |
| `real_table5_normalization.csv` | `10e786328a411b28bee6d8b65abac76c1f6aef27e6baf203b38fe14b19c26ead` |
| `real_table6_ablations.csv` | `93f1fd30d7dac93cebdd5033d4f197b21bec21bcb1c3812aa2a7b35db3386259` |
| `real_table6_burst_sweep.csv` | `43e53d2ef0d9a3a75b1ddf9b51d3181f45048f19290e5622298dbeaa5b00bd1d` |
| `real_table7_hypothesis_tests.csv` | `5dbc0c936e73cfbe3daa3e78e2085d439f344934b60cf5eee7298e4c65f535a7` |
| `real_table8_fingerwise.csv` | `a21b7fa8bc41f2d641b351a5921a2ed8c4e973e8242dd08447e136eb8aaa5c7c` |
| `reference_quality_report.csv` | `271f484c51bf602348d244f0e6a05381e9c5ba2a0f6ba064e3f6d90c4f0b97d3` |
| `subject_split_manifest.csv` | `1e84fed8c6bedb2c34357c9a8629cb9a4d5d6fe6603dc2903fac528e9c0d9704` |
