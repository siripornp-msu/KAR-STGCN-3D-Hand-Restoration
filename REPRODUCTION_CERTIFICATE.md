# KAR-STGCN v2.1.0 Reproduction Certificate

Hardware: NVIDIA GeForce RTX 2050

## Benchmarks
```json
{
  "SHREC17": {
    "shape": [
      2800,
      60,
      21,
      3
    ],
    "subjects": 28,
    "classes": "14 / 28",
    "palm_mean_mm": 103.71,
    "palm_sd_mm": 20.79,
    "sha256": "218bae29ac09b6d259b77f1003feee65de11009a5b58f329d99d27bd6f4d814c"
  },
  "DHG1428": {
    "shape": [
      2800,
      60,
      21,
      3
    ],
    "subjects": 20,
    "classes": "14 / 28",
    "palm_mean_mm": 104.2,
    "palm_sd_mm": 21.82,
    "sha256": "070e6922630783f80918641359ae30edffe2aafbcee969741de3f1391c0d1858"
  },
  "LMDHG": {
    "shape": [
      653,
      60,
      21,
      3
    ],
    "subjects_or_groups": 21,
    "recordings": 50,
    "classes": "13 / 15",
    "palm_mean_mm": 71.14,
    "palm_sd_mm": 14.65,
    "sha256": "f0f388b45fd1a80bbfa9964bd1b665b96b873fdcd79403c65e3c3bb7e4b326df"
  },
  "Dual_LMC2_ML2HP": {
    "shape": [
      714,
      60,
      21,
      3
    ],
    "subjects": 21,
    "classes": 17,
    "palm_mean_mm": 86.53,
    "palm_sd_mm": 6.36,
    "palm_arch_kabsch_residual_mm": 2.87,
    "palm_arch_kabsch_sd_mm": 0.42,
    "palm_arch_kabsch_median_mm": 2.8,
    "cross_view_alljoint_diff_mm": 20.95,
    "sha256": "ee3a2a073ba02a0f2492c0509359ce0cef8e01ea9481ad9aa6a526db3eadb101"
  }
}
```

## Output Checksums
```json
{
  "real_main_benchmarks_summary.csv": "fafada59dc1fba158e12700008c0eddd58a3376c4c7193315d7d2fa90acdb7c1",
  "real_table5_normalization.csv": "10e786328a411b28bee6d8b65abac76c1f6aef27e6baf203b38fe14b19c26ead",
  "real_table6_ablations.csv": "93f1fd30d7dac93cebdd5033d4f197b21bec21bcb1c3812aa2a7b35db3386259",
  "real_table6_burst_sweep.csv": "43e53d2ef0d9a3a75b1ddf9b51d3181f45048f19290e5622298dbeaa5b00bd1d",
  "real_table7_hypothesis_tests.csv": "5dbc0c936e73cfbe3daa3e78e2085d439f344934b60cf5eee7298e4c65f535a7",
  "real_table8_fingerwise.csv": "a21b7fa8bc41f2d641b351a5921a2ed8c4e973e8242dd08447e136eb8aaa5c7c"
}
```
