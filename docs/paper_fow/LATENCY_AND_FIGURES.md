# CPU Inference Latency, Complexity & Publication Figures Summary

## 1. Frozen-Model CPU Inference Benchmark

- **Hardware / Runtime**: `AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD`, `32` logical CPUs, PyTorch CPU `2.15.0+cpu` (`torch.get_num_threads() = 16`), CatBoost `1.2.10` (`thread_count = 2`).
- **Benchmark Protocol**: Single-seed (`seed = 0`) deployed serving on frozen `de_mirage` fold (`fold = 4`, real `2026` test windows after zeroing raw `XYZ` cols `8:11`). Online latency uses `batch_size = 1` (`50` warmup + `300` timed calls, including batch/feature extraction overhead); batch throughput passes `1024` windows (`batch_size = 256` for neural, `1024` for CatBoost). *Note: 3-seed probability ensembles scale linearly (`3x` sequential or parallel across seeds).*

| Horizon | Model | Complexity (Deploy / Seed) | Archive (KB) | Online `bs=1` Median / P95 (ms) | Batch `ms/win` | Throughput (`win/s`) |
|---|---|---|---:|---|---:|---:|
| `40s` | `m1` | `437,004` params (`2 x 218,502`) | `2042.3` | `2.61 / 3.45` | `0.237` | `4222.8` |
| `40s` | `m2` | `662,724` params (`2 x 331,362`) | `2942.7` | `5.04 / 6.63` | `0.962` | `1039.3` |
| `40s` | `m3_nodist` | `331,842` params (`1` net) | `1622.7` | `2.60 / 3.54` | `0.463` | `2160.5` |
| `40s` | `m3_aux_only` | `337,047` params (`1` net) | `1644.4` | `2.67 / 3.51` | `0.512` | `1951.3` |
| `40s` | `m3` | `337,027` params (`1` net) | `1644.4` | `2.72 / 3.83` | `0.498` | `2006.6` |
| `40s` | `tok_u3d` | `240` trees (`4` heads, `212` dims) | `264.7` | `2.46 / 2.63` | `0.015` | `69175.6` |
| `40s` | `tok_u3d_plus` | `240` trees (`4` heads, `373` dims) | `286.9` | `3.25 / 3.38` | `0.018` | `56816.3` |
| `55s` | `m2` | `662,724` params (`2 x 331,362`) | `2888.6` | `5.51 / 7.38` | `1.056` | `947.2` |
| `55s` | `m3_aux_only` | `337,047` params (`1` net) | `1590.2` | `3.00 / 4.17` | `0.492` | `2030.4` |
| `55s` | `m3` | `337,027` params (`1` net) | `1590.2` | `2.88 / 3.85` | `0.523` | `1912.6` |
| `55s` | `tok_u3d` | `240` trees (`4` heads, `212` dims) | `263.6` | `2.50 / 2.72` | `0.016` | `62877.6` |
| `55s` | `tok_u3d_plus` | `240` trees (`4` heads, `405` dims) | `290.9` | `3.34 / 3.48` | `0.020` | `49782.9` |

## 2. Publication Figures

- Generated programmatically by [make_figures.py](file:///e:/CS2-coach-agent/scripts/paper_fow/make_figures.py) directly from frozen dev/confirmation CSVs and `2026` prediction parquets (zero manual transcription):
  1. **Fig 2 (`2025` Dev vs `2026` Confirm Paired Contrasts)**: [fig2_forest_2025_vs_2026.pdf](file:///e:/CS2-coach-agent/docs/paper_fow/figures/fig2_forest_2025_vs_2026.pdf) / [fig2_forest_2025_vs_2026.png](file:///e:/CS2-coach-agent/docs/paper_fow/figures/fig2_forest_2025_vs_2026.png)
  2. **Fig 3 (`2026` Classwise Calibration & Per-Map Belief CE)**: [fig3_calibration_and_permap_2026.pdf](file:///e:/CS2-coach-agent/docs/paper_fow/figures/fig3_calibration_and_permap_2026.pdf) / [fig3_calibration_and_permap_2026.png](file:///e:/CS2-coach-agent/docs/paper_fow/figures/fig3_calibration_and_permap_2026.png)
