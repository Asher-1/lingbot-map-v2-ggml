# Parity per weight format: GGML vs Python engine

Command: `python cpp_ggml/scripts/compare_parity.py <courthouse> --gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-<type>.gguf --frames 16 --self-noise`.
16 frames of the official `courthouse` sequence at 512x288, CUDA0, cuBLAS build (ggml v1.1.1), bf16 K/V pool, both engines on the same packed input.
`ggml vs python` compares the two engines on the same frames; `python vs python` is the Python engine's own kernel-numerics noise (same weights, perturbed numerics) and is the floor any engine parity sits on.
Measured on the engine build of 2026-11-30 (evening, the CUDA-graphs engine: a step-invariant streaming cgraph — K/V pages and the camera bank land through `ggml_set_rows`, the pool/camera attention reads a bucket-aligned extent cut by persistent F16 masks, the fill-up special move is one gather/scatter over the fused `[64, kv_total, heads*layers]` pool — plus the F32-accumulating CUDA attention kernel, the per-step camera bank mask and the MUL_MAT + broadcast-bias cublasLt epilogue fusion of `cpp_ggml/third_party/patches/ggml-cuda-mul-mat-bias-fusion.patch`, N-guarded to 64..2048, and the element-wise ADD/MUL chain fusion of `ggml-cuda-binbcast-chain-fusion.patch`, bit-exact F32, see `cpp_ggml/README.md`), ggml v1.1.1, CUDA 13.0, RTX 4090. Every format except `q4_k` was re-gated on that build; bf16 and q8_0-f16h were re-gated again after the chain fusion and keep the same digits (the fusion is bit-identical to the unfused sequence). The prefix rows are digit-identical to the pre-graphs build (the prefix batch never enters the replayed graph); the streaming rows move (bf16 stream rot RMSE 2.80e-02 -> 7.13e-02, depth REL 1.51e-02 -> 1.98e-02) because the replayed step runs a different kernel sequence than the per-slot view write of the old engine — still inside every budget, at about twice the pre-graphs rotation distance and the same order as the CUDA-to-Vulkan distance. `q4_k` keeps its earlier rows; its GGUF is not kept on disk.
Groups: `prefix` = the 8-frame initialization batch, `stream` = the 8 committed streaming frames, `all` = both. Depth REL is relative to the scene depth mean; conf MAD is the mean absolute difference of the depth confidence.

## `bf16`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00047 | 0.00064 | 0.02420 | 0.03960 | 0.00152 | 0.00632 | 0.00627 | 0.08260 |
| stream | 0.00184 | 0.00265 | 0.07130 | 0.11190 | 0.00110 | 0.01979 | 0.01920 | 0.47425 |
| all | 0.00134 | 0.00265 | 0.05330 | 0.11190 | 0.00152 | 0.01305 | 0.01273 | 0.27842 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `f16`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00046 | 0.00090 | 0.02620 | 0.05600 | 0.00175 | 0.00631 | 0.00614 | 0.08608 |
| stream | 0.00160 | 0.00218 | 0.06780 | 0.10470 | 0.00118 | 0.01896 | 0.01833 | 0.48562 |
| all | 0.00118 | 0.00218 | 0.05140 | 0.10470 | 0.00175 | 0.01263 | 0.01224 | 0.28585 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `f32`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00047 | 0.00076 | 0.02620 | 0.04850 | 0.00144 | 0.00581 | 0.00566 | 0.08038 |
| stream | 0.00178 | 0.00256 | 0.07660 | 0.11190 | 0.00124 | 0.02025 | 0.01944 | 0.47841 |
| all | 0.00130 | 0.00256 | 0.05720 | 0.11190 | 0.00144 | 0.01303 | 0.01255 | 0.27940 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `q8_0`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00060 | 0.00110 | 0.02800 | 0.04850 | 0.00221 | 0.00714 | 0.00696 | 0.10203 |
| stream | 0.00149 | 0.00209 | 0.08280 | 0.13120 | 0.00143 | 0.01938 | 0.01856 | 0.51128 |
| all | 0.00113 | 0.00209 | 0.06180 | 0.13120 | 0.00221 | 0.01326 | 0.01276 | 0.30666 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `q6_k`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00080 | 0.00140 | 0.04640 | 0.06850 | 0.00269 | 0.00775 | 0.00736 | 0.14788 |
| stream | 0.00281 | 0.00396 | 0.11580 | 0.16790 | 0.00236 | 0.02107 | 0.02025 | 0.54813 |
| all | 0.00206 | 0.00396 | 0.08820 | 0.16790 | 0.00269 | 0.01441 | 0.01380 | 0.34800 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `q8_0-f16h`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00043 | 0.00080 | 0.02620 | 0.03960 | 0.00204 | 0.00673 | 0.00652 | 0.09698 |
| stream | 0.00191 | 0.00286 | 0.06490 | 0.10840 | 0.00187 | 0.01998 | 0.01956 | 0.50161 |
| all | 0.00139 | 0.00286 | 0.04950 | 0.10840 | 0.00204 | 0.01335 | 0.01304 | 0.29930 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08097 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07143 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`


## `q4_k`

**PARITY FAIL**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00749 | 0.01500 | 0.14330 | 0.19780 | 0.00573 | 0.04570 | 0.03914 | 0.76007 |
| stream | 0.02755 | 0.03688 | 0.36720 | 0.50280 | 0.00415 | 0.05320 | 0.05067 | 0.69700 |
| all | 0.02019 | 0.03688 | 0.27870 | 0.50280 | 0.00573 | 0.04945 | 0.04491 | 0.72854 |

python vs python (kernel-numerics noise)

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00041 | 0.00072 | 0.02620 | 0.03960 | 0.00207 | 0.00538 | 0.00523 | 0.08079 |
| stream | 0.00063 | 0.00112 | 0.03280 | 0.05600 | 0.00156 | 0.01163 | 0.01142 | 0.06189 |
| all | 0.00053 | 0.00112 | 0.02970 | 0.05600 | 0.00207 | 0.00850 | 0.00832 | 0.07134 |

`budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`

