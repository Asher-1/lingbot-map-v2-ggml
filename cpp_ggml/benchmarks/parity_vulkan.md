# Parity per weight format: GGML Vulkan backend vs Python engine

Command: `python cpp_ggml/scripts/compare_parity.py <courthouse> --gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-<type>.gguf --cli cpp_ggml/build-vulkan/lingbot-map2-cli --backend Vulkan0 --frames 16 --self-noise` (`--self-noise` is required: without it the budgets fall back to their floors and the bf16 stream depth REL 0.02044 > 0.02 fails spuriously).
Same protocol as `parity_weights.md` (16 frames of the official `courthouse` sequence at 512x288, bf16 K/V pool, both engines on the same packed input), ggml v1.1.1 compiled with `GGML_VULKAN=ON`, Vulkan 1.4.350 SDK, NVIDIA driver 580.95.05, RTX 4090, engine build of 2026-11-30 (evening; the engine graph is shared with the CUDA-graphs build — fused `[64, kv_total, heads*layers]` K/V pool, per-step camera bank mask, F32-accumulating CUDA attention kernel — but the Vulkan backend keeps the per-slot view write and the visible-prefix camera view with no mask, no capture/replay; the split-K long-KV attention rule and the NORM -> MUL -> ADD fusion of `cpp_ggml/third_party/patches/` apply, see `cpp_ggml/README.md`; all six formats were run again with the later 64x64 GEMM tile of the same directory, every digit unchanged; bf16 and q8_0-f16h were re-gated again on 2026-12-01 after the element-wise ADD/MUL chain fusion (`ggml-vulkan-binbcast-chain-fusion.patch`, bit-exact F32) and keep the same digits — the fused and unfused outputs are byte-identical). The fused pool changes the strides the attention kernels read, so the streaming rows move vs the 2026-11-29 build (bf16 stream rot RMSE 2.97e-02 -> 9.17e-02) while every prefix row stays digit-identical; all budgets hold.
Every format except `q4_k` is re-measured with that build (tables as printed by the script, 5 significant digits); `q4_k` keeps its rows measured earlier the same day with the build before the two Vulkan patches and its GGUF is not kept on disk (`convert_lingbot2.py --outtype q4_k` regenerates it).
Only the ggml-vs-python table is re-measured here; the Python self-noise and the budgets are those of `parity_weights.md`.


## `bf16`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00031 | 0.00057 | 0.0198 | 0.0396 | 0.00137 | 0.00635 | 0.00633 | 0.09800 |
| stream | 0.00176 | 0.00257 | 0.0917 | 0.1342 | 0.00143 | 0.02044 | 0.01997 | 0.53601 |
| all | 0.00127 | 0.00257 | 0.0664 | 0.1342 | 0.00143 | 0.01339 | 0.01315 | 0.31700 |



## `f16`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00037 | 0.00072 | 0.0221 | 0.0485 | 0.00104 | 0.00620 | 0.00605 | 0.09002 |
| stream | 0.00180 | 0.00255 | 0.0822 | 0.1187 | 0.00120 | 0.02082 | 0.02025 | 0.53848 |
| all | 0.00130 | 0.00255 | 0.0602 | 0.1187 | 0.00120 | 0.01351 | 0.01315 | 0.31425 |



## `f32`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00036 | 0.00072 | 0.0221 | 0.0485 | 0.00131 | 0.00598 | 0.00578 | 0.08943 |
| stream | 0.00191 | 0.00272 | 0.0923 | 0.1371 | 0.00123 | 0.02070 | 0.01999 | 0.53383 |
| all | 0.00137 | 0.00272 | 0.0671 | 0.1371 | 0.00131 | 0.01334 | 0.01288 | 0.31163 |



## `q8_0`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00040 | 0.00073 | 0.0221 | 0.0396 | 0.00169 | 0.00707 | 0.00684 | 0.10052 |
| stream | 0.00193 | 0.00273 | 0.0833 | 0.1342 | 0.00146 | 0.02082 | 0.02009 | 0.55668 |
| all | 0.00139 | 0.00273 | 0.0610 | 0.1342 | 0.00169 | 0.01395 | 0.01346 | 0.32860 |



## `q6_k`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00068 | 0.00134 | 0.0420 | 0.0626 | 0.00175 | 0.00765 | 0.00723 | 0.14266 |
| stream | 0.00304 | 0.00425 | 0.1101 | 0.1679 | 0.00205 | 0.02274 | 0.02202 | 0.59704 |
| all | 0.00221 | 0.00425 | 0.0833 | 0.1679 | 0.00205 | 0.01520 | 0.01463 | 0.36985 |



## `q8_0-f16h`

**PARITY PASS**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00044 | 0.00081 | 0.0221 | 0.0396 | 0.00181 | 0.00716 | 0.00696 | 0.10071 |
| stream | 0.00182 | 0.00240 | 0.0822 | 0.1312 | 0.00141 | 0.02062 | 0.01988 | 0.55773 |
| all | 0.00132 | 0.00240 | 0.0602 | 0.1312 | 0.00141 | 0.01389 | 0.01342 | 0.32922 |



## `q4_k`

**PARITY FAIL**

ggml vs python

| group | pos RMSE | pos max | rot RMSE | rot max | fov | depth REL | depth MAD | conf MAD |
|---|---|---|---|---|---|---|---|---|
| prefix | 0.00780 | 0.01566 | 0.1487 | 0.2017 | 0.00495 | 0.04600 | 0.03920 | 0.71467 |
| stream | 0.02791 | 0.03730 | 0.3814 | 0.5005 | 0.00477 | 0.05221 | 0.04963 | 0.65958 |
| all | 0.02049 | 0.03730 | 0.2895 | 0.5005 | 0.00495 | 0.04911 | 0.04442 | 0.68713 |

Failed budgets: prefix.depth_rel=0.046 > 0.02; stream.pos_rmse=0.027906 > 0.01; stream.depth_rel=0.052212 > 0.023254; all.pos_rmse=0.020488 > 0.01; all.depth_rel=0.049106 > 0.02
