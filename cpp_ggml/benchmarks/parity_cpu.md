# Parity of the CPU backend (ggml-cpu): GGML vs Python engine

Command: `cpp_ggml/build-cpu/lingbot-map2-cli MODEL.gguf images.bin CPU 288 512 out.bin 16 stream --threads 24`,
the stream frames are then compared with the `compare_parity.py --save` reference of the same format.
Same protocol as `parity_weights.md` (16 frames of `courthouse` at 512x288, bf16 K/V pool), engine build of 2026-11-28 (per-step camera bank mask).
Budgets are the ones of the CUDA gate (`prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01033, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02325, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01033, all.depth_rel<=0.02`).

## `bf16`

ggml (CPU backend) vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00037 | 0.00069 | 0.0262 | 0.0396 | 0.00138 | 0.00616 | 0.00616 | 0.08786 |
| stream | 0.00090 | 0.00145 | 0.0297 | 0.0626 | 0.00108 | 0.01539 | 0.01476 | 0.07361 |
| all | 0.00069 | 0.00145 | 0.0280 | 0.0626 | 0.00138 | 0.01078 | 0.01046 | 0.08074 |

**PARITY PASS** (the `compare_parity.py` budgets applied to the CPU predictions)

## `q8_0`

ggml (CPU backend) vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00107 | 0.00182 | 0.0453 | 0.0685 | 0.00243 | 0.00851 | 0.00828 | 0.13481 |
| stream | 0.00225 | 0.00316 | 0.0593 | 0.0740 | 0.00198 | 0.01745 | 0.01681 | 0.12710 |
| all | 0.00176 | 0.00316 | 0.0528 | 0.0740 | 0.00243 | 0.01298 | 0.01255 | 0.13096 |

**PARITY PASS** (the `compare_parity.py` budgets applied to the CPU predictions)
