# KITTI odometry: full-dataset engine parity

PyTorch reference vs the ggml engine on the **complete official KITTI odometry
benchmark** (11 sequences, 23,201 input frames, 3,287 committed keyframes),
not a diagnostic subset. Both engines consume the same frozen plan
(`benchmark/prepare.py`, official split, `cover_resize` to 512x288,
bit-identical float32 blobs) and the same Uniform320 keyframe policy
(prefix 8, then every `ceil(N/320)`-th frame); every raw frame is fed to the
stream (`full_stream`), only keyframes are committed.

- Reference: `benchmark/run.py` + `methods/lingbot_map2.py`, upstream
  checkpoint under bf16 autocast, RTX 4090.
- ggml: `benchmark/run_ggml.py` + `methods/lingbot_map2_ggml.py`,
  `lingbot-map2-base-streaming-bf16.gguf` on `CUDA0`, bf16 K/V pool,
  TF32 off.
- Scoring: `benchmark/evaluate.py`, Sim(3)-aligned ATE / RPE per sequence
  (sequence mean) and camera-pair-weighted **micro** AUC over 37,421,945
  pairs. KITTI odometry has pose GT only; no depth metric.

Raw scores: `outputs/benchmark/kitti/scores/` (PyTorch) and
`scores_ggml_bf16/` (ggml), `report.json` + one JSON per scene. The per-scene
JSON provenance still records the pre-rename `...-mirror.gguf` path and
`weight_type: mirror`: the run happened before the 2026-11-30 rename and the
tensor bytes are identical to `...-bf16.gguf` (only the metadata string
differs); the records are kept as-run, not rewritten.

## Overall

| Metric | PyTorch | ggml bf16 CUDA0 | delta |
| --- | --- | --- | --- |
| ATE mean (m) | 18.699 | 18.641 | -0.31% |
| RPE translation (m) | 0.770 | 0.736 | -4.4% |
| RPE rotation (deg) | 0.183 | 0.184 | +0.5% |
| AUC@3 (%) | 8.28 | 8.15 | -0.13 pp |
| AUC@5 (%) | 17.73 | 17.63 | -0.10 pp |
| AUC@15 (%) | 54.62 | 54.86 | +0.23 pp |
| AUC@30 (%) | 74.68 | 74.88 | +0.19 pp |

## Per scene

| Scene | Frames | ATE PT (m) | ATE ggml (m) | RPE_t PT | RPE_t ggml | RPE_r PT (deg) | RPE_r ggml | AUC@30 PT | AUC@30 ggml |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00 | 4541 | 38.375 | 37.190 | 1.189 | 1.185 | 0.372 | 0.369 | 67.06 | 67.69 |
| 01 | 1101 | 64.543 | 64.727 | 2.338 | 2.253 | 0.111 | 0.107 | 82.01 | 82.03 |
| 02 | 4661 | 37.644 | 37.748 | 1.109 | 1.065 | 0.340 | 0.344 | 71.89 | 72.13 |
| 03 | 801 | 2.389 | 2.501 | 0.361 | 0.333 | 0.115 | 0.112 | 90.66 | 90.67 |
| 04 | 271 | 0.423 | 0.407 | 0.177 | 0.131 | 0.067 | 0.065 | 96.79 | 96.81 |
| 05 | 2761 | 18.046 | 17.998 | 0.595 | 0.568 | 0.178 | 0.176 | 73.36 | 73.28 |
| 06 | 1101 | 2.481 | 2.466 | 0.442 | 0.430 | 0.132 | 0.159 | 88.30 | 88.39 |
| 07 | 1101 | 2.013 | 2.090 | 0.278 | 0.266 | 0.137 | 0.134 | 91.02 | 90.98 |
| 08 | 4071 | 15.016 | 15.325 | 0.572 | 0.536 | 0.217 | 0.217 | 82.81 | 82.60 |
| 09 | 1591 | 14.968 | 14.911 | 0.892 | 0.859 | 0.187 | 0.184 | 81.93 | 82.00 |
| 10 | 1201 | 9.795 | 9.691 | 0.514 | 0.471 | 0.158 | 0.157 | 87.07 | 87.24 |

## How to read this

The engines share weights and graph, not kernels: the numerical contract is
statistical (see `parity_weights.md` for the 16-frame gate and its
`--self-noise` band). Per frame the two engines sit ~1 mm apart in position,
~0.03 deg in rotation and ~1.5% in streaming depth — the same magnitude as
the Python engine's own kernel-numerics noise. Over thousands of frames that
noise compounds into trajectory differences of a few percent: the largest
ATE delta here is scene 00 (-3.1%), and near-tied scenes such as 00/02 can
swap order within that band (PT ranks 02 < 00, ggml ranks 00 < 02). No scene
shows a systematic regression; the aggregate AUC differences are under
0.25 percentage points on 37.4 M camera pairs.

Do not gate on a single scene's ATE digit. Gate on the 16-frame
`compare_parity.py --self-noise` budgets first; this table is the
end-to-end confirmation that the gate's noise band is what actually ships.

## Reproduce

```bash
python benchmark/prepare.py --config benchmark/configs/kitti.yaml --check-only
python benchmark/prepare.py --config benchmark/configs/kitti.yaml
python benchmark/run.py --plan outputs/benchmark/kitti/plan/plan.json \
        --checkpoint checkpoints/base-streaming/model_weights.pt \
        --checkpoint-config configs/base-streaming.json \
        --output outputs/benchmark/kitti/predictions
python benchmark/run_ggml.py --plan outputs/benchmark/kitti/plan/plan.json \
        --gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf \
        --backend CUDA0 --output outputs/benchmark/kitti/predictions_ggml_bf16
python benchmark/evaluate.py --plan outputs/benchmark/kitti/plan/plan.json \
        --predictions outputs/benchmark/kitti/predictions \
        --output outputs/benchmark/kitti/scores
python benchmark/evaluate.py --plan outputs/benchmark/kitti/plan/plan.json \
        --predictions outputs/benchmark/kitti/predictions_ggml_bf16 \
        --output outputs/benchmark/kitti/scores_ggml_bf16
```

The two engines run serially on one GPU (a concurrent PyTorch reference can
OOM, and host/GPU load moves the ggml step time). Prediction directories are
immutable; a failed attempt is archived under `failed_attempts/`, never
reused. See `benchmark/README.md` for the dataset layout and the frozen
frame counts.