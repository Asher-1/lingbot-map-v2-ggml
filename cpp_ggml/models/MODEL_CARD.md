# LingBot-Map 2.0 GGUF Models

Repository: <https://github.com/Asher-1/lingbot-map-v2-ggml> (GGML port of
[LingBot-Map](https://github.com/Robbyant/lingbot-map) 2.0). Source: `cpp_ggml/`,
conversion: `cpp_ggml/scripts/convert_lingbot2.py`, model card: this file,
benchmarks: `cpp_ggml/benchmarks/`.

`cpp_ggml/models/gguf/` holds the converted GGUFs (git-ignored, regenerate with
`cpp_ggml/scripts/convert_lingbot2.py`), `cpp_ggml/models/pytorch/` is the
place for the upstream checkpoint (`model_weights.pt` + `config.json`, also
git-ignored). The upstream pair is `checkpoints/base-streaming/` from
`download_model.py`; the checkpoint `config.json` becomes GGUF metadata.

The weights come from the published release in either format: a local
`model_weights.pt` / `model.safetensors`, or `--hub`, which fetches
`config.json`, `SHA256SUMS` and `model.safetensors` from one Hugging Face
revision (the source `GCRStream.from_pretrained`, `demo.py` and `infer.py` load
by default). Both hold the same 1365 tensors with the same bytes -- only the
order differs, which the engine does not care about (it looks tensors up by
name) -- and `convert_lingbot2.py` records the SHA-256 of the file it converted
in `lingbot-map2.checkpoint_sha256`.

## The GGUFs at a glance

| file | weights | size | use |
|---|---|---:|---|
| `lingbot-map2-base-streaming-q8_0-f16h.gguf` | Q8_0 backbone, F16 2-D head weights, F32 rest | 1399 MiB | **recommended deployment**: smallest, fastest and as accurate as `q8_0` (`--outtype q8_0 --head-dtype f16`) |
| `lingbot-map2-base-streaming-bf16.gguf` | BF16 backbone, F32 rest | 2683 MiB | **default**: reproduces what the official PyTorch engine computes |
| `lingbot-map2-base-streaming-f16.gguf` | F16 backbone, F32 rest | 2209 MiB | F16 deployment (v1 lineage) |
| `lingbot-map2-base-streaming-f32.gguf` | the checkpoint bytes | 4413 MiB | lossless copy of the checkpoint, diagnosis; not kept on disk (regenerate with `--outtype f32` to reproduce its rows) |
| `lingbot-map2-base-streaming-q8_0.gguf` | Q8_0 backbone, F32 rest | 1875 MiB | quantized deployment with F32 heads; `q8_0-f16h` is smaller and faster at the same accuracy |
| `lingbot-map2-base-streaming-q6_k.gguf` | Q6_K backbone, F32 rest | 1666 MiB | larger and less accurate than `q8_0-f16h`: no reason to deploy it |
| `lingbot-map2-base-streaming-q4_k.gguf` | Q4_K backbone, F32 rest | 1443 MiB | fails the accuracy budget, not for deployment; the file is not kept on disk (regenerate to reproduce its rows) |

`bf16` is the BF16-backbone parity reference: the exact values the official
engine's autocast multiplies, with F32 heads, norms, biases and tokens. The
format was named `mirror` before 2026-11-30 (it mirrors the autocast values);
the file, the `--outtype` key and the GGUF `lingbot-map2.weight_type` metadata
are now `bf16`, and the older `...-mirror.gguf` files are superseded
byte-for-byte (same tensors, only the metadata string differs).

![Speed, memory and accuracy of every GGUF against the official PyTorch engine](../benchmarks/inference_speed.png)

![Accuracy per weight format on CUDA and Vulkan against the budgets and the Python self-noise](../benchmarks/accuracy_weights.png)

### Geometry variants (benchmark protocols)

`convert_lingbot2.py --width W --height H` overrides only the metadata input
geometry (positive multiples of 16); the weights are geometry-independent and
stay bit-exact against the checkpoint (gate 1: 1365 tensors each). Three
`bf16` variants cover the benchmark protocols whose input size is not
512x288 (regenerated on demand, not kept on disk since 2026-12-03):

| file | geometry | protocol |
|---|---|---|
| `lingbot-map2-base-streaming-bf16-512x384.gguf` | 512x384 | Oxford trajectory / dense, CroCoDL pose / dense |
| `lingbot-map2-base-streaming-bf16-512x320.gguf` | 512x320 | EuRoC dense |
| `lingbot-map2-base-streaming-bf16-512x272.gguf` | 512x272 | Princeton365 pose |

Each passed the 16-frame `courthouse` parity gate with `--self-noise` on CUDA0
at its own geometry (2026-11-30, `compare_parity.py --width W --height H`);
the full tables are in [`../benchmarks/parity_geometry.md`](../benchmarks/parity_geometry.md).
They are not uploaded to Hugging Face; regenerate them with the flag above
before running those protocols.

## Checkpoint dtype: the checkpoint is F32, not F16

`model_weights.pt` (sha256 `d3ae62a0…0e27`, 1365 tensors) stores **every tensor
as float32**. The Hub `model.safetensors` (sha256 `9dcd4797…2aeb`) is the same
F32 checkpoint in Safetensors form. The Python engine runs the backbone under
`torch.autocast("cuda", dtype=torch.bfloat16)` (`lingbot_map2/aggregator/stream.py`), so at inference time
Python multiplies **BF16-rounded** weights while heads, norms, biases and tokens
stay F32. That fixes the role of each GGUF weight type:

| type | what the C++ engine multiplies with | why it exists |
|---|---|---|
| `bf16` (BF16 backbone, F32 rest) | exactly the BF16 values Python autocast rounds to | the parity reference: GGML vs Python measures only engine numerics |
| `f16` | F16 backbone | same deployment class as the v1 `lingbot-map-f16.gguf` |
| `f32` | the checkpoint bytes, bit-exact | the checkpoint **is** F32, so this is the lossless copy; it is not redundant with `bf16` (BF16 ≠ F32) and is the reference for diagnosing weight-format effects |
| `q8_0` / `q6_k` / `q4_k` | quantized backbone GEMM matrices (Q8_0 / Q6_K / Q4_K), everything else F32 | memory-bound deployment |
| `q8_0` + `--head-dtype f16` | Q8_0 backbone GEMM matrices, F16 2-D camera / depth head weights, F32 rest | the same as `q8_0` with 476 MiB less and a cheaper head GEMV; the GGUF declares `lingbot-map2.head_dtype=f16` and the engine consumes the heads as stored (F16 weight x F32 activation) |

### What `bf16` is for

`bf16` (named `mirror` before 2026-11-30) is not a quantized model and not a
new precision: it is the
**bit-exact image of what the official engine computes**. `infer.py` never
multiplies the F32 checkpoint values in the backbone; `torch.autocast` rounds
every backbone GEMM operand to BF16 first (head, norm, bias and token tensors
stay F32). `bf16` stores exactly those BF16-rounded backbone values next to
the untouched F32 tensors, so when the C++ engine and PyTorch disagree on an
output the difference is the engine (kernels, masks, graph), never the
weights. That makes it:

- the **parity reference** every other format is compared against
  (`compare_parity.py` default GGUF), and therefore the **default model** of
  the engine;
- the baseline from which `q8_0` / `q6_k` / `q4_k` are quantized, so the
  quantization error is measured against what Python multiplies;
- the **accuracy ceiling** of the port: f16, f32 and the quants are judged by
  how close they stay to it and to PyTorch.

`f32` differs from it (full checkpoint precision) and so does `f16` (F16
rounding instead of BF16); neither is a replacement.

### Why there is no Q8_K

ggml v1.1.1 has **no Q8_K weight kernel on CUDA**: `ggml_cuda_should_use_mmq`
lists Q2_K…Q6_K only and neither `mmq.cu` nor `mmvf.cu` has a `GGML_TYPE_Q8_K`
case — Q8_K exists solely as the activation type of the K-quants
(`vec_dot_type`). A Q8_K weight tensor would hit a null kernel on the GPU.
The "q8" deployment format is therefore **Q8_0** (as in v1), and the K-quant
options are Q6_K and Q4_K.

## Model cards

Parity protocol: `scripts/compare_parity.py`, 16 frames of the official
`courthouse` sequence at 512x288, bf16 KV pool, on `CUDA0` (cuBLAS build,
engine of 2026-11-30 evening: step-invariant streaming graph with CUDA-graph
replay (K/V pages and the camera bank land through `ggml_set_rows`, the
attention reads a bucket-aligned extent cut by persistent F16 masks, the
fill-up special move is one gather/scatter over the fused
`[64, kv_total, heads*layers]` pool), per-step camera bank mask,
F32-accumulating CUDA attention kernel, MUL_MAT + bias cublasLt epilogue
fusion, N-guarded to 64..2048, and the element-wise ADD/MUL chain fusion,
bit-exact F32) and `Vulkan0`
(engine of 2026-11-30 evening sharing the fused-pool graph, with the Vulkan
attention split, its LayerNorm fusion, both 64x64 GEMM tiles and the
bit-exact element-wise chain fusion; it keeps the
per-slot view write and no replay; the chain fusion was re-gated on
2026-12-01 on both backends with every digit unchanged).
"stream" is the committed streaming phase; the Python-vs-Python self-noise
on the same frames is pos `6.3e-04` / rot `3.3e-02` / depth REL `1.16e-02`.
Speed and memory: `benchmarks/inference_speed.csv`, 64 frames, RTX 4090,
the 2026-11-30 evening quiet-window headline session with the CUDA-graphs
engine (CUDA0 + PyTorch eager in the same window, `torch.compile` from the
same session, Vulkan0 with the four patches of that session — the
element-wise chain fusion postdates the headline rows, its interleaved A/B
is -0.9 to -1.2 ms/step, see `benchmarks/README.md`; one contaminated Vulkan pass
was discarded, see `benchmarks/README.md`). CUDA `bf16` read 42.5 ms in
that session, at its `torch.compile` number (42.3); the CUDA0 headline rows
were re-measured on 2026-12-01 after the element-wise chain fusion (bf16
41.5 vs `torch.compile` 40.6 in the same window), the Vulkan0 rows keep the
11-30 values. The afternoon
loaded-window table is archived as `inference_speed_prev.*`
(`cpp_ggml/README.md`, "Benchmarks" and "CUDA graphs"). Raw tables:
`benchmarks/parity_weights.md` (CUDA), `benchmarks/parity_vulkan.md`
(Vulkan), `benchmarks/parity_cpu.md` (CPU backend; its 16-frame gate is the
pre-graphs build — the CUDA graphs path is never taken there, but the fused
pool is shared, so treat the CPU digits as one build older than the table).
All six formats were re-gated on the 16-frame gate with the CUDA-graphs
engine on both backends: every one PASS. The prefix rows are digit-identical
to the pre-graphs engine; the streaming rows move with the new kernel
sequence (bf16 stream rot RMSE 2.80e-02 -> 7.13e-02 CUDA / 2.97e-02 ->
9.17e-02 Vulkan, depth REL 1.51e-02 -> 1.98e-02 / 2.04e-02) while every
budget still holds with room to spare.
The `q8_0-f16h`
speed and memory cell also carries an interleaved A/B of the 2026-11-29
engine with PyTorch
in the same window (`cpp_ggml/README.md`, "F16 heads and PyTorch"); the
2026-11-30 evening headline reads 51.8 / 50.5 ms and 11294 / 9946 MB for it.

| Model | Intended use | Verified backends | Accuracy vs PyTorch (stream: pos RMSE / rot RMSE / depth REL) | ms/frame CUDA / Vulkan / PyTorch (eager, compile) | device peak MB CUDA / Vulkan |
|---|---|---|---|---|---|
| `lingbot-map2-base-streaming-bf16.gguf` | **Default**; the parity reference (BF16 autocast values) | CUDA0 (cuBLAS and MMQ builds), Vulkan0, CPU | PASS on all three: `1.84e-03` / `7.13e-02` / `1.98e-02` (CUDA), `1.76e-03` / `9.17e-02` / `2.04e-02` (Vulkan); also PASS on the 96-frame gate on CUDA (stream rot `1.44e-01`, depth REL `1.98e-02`) | 42.5 / 49.1 / 56.6, 42.3 | 11987 / 11358 |
| `lingbot-map2-base-streaming-f16.gguf` | F16 deployment (v1 lineage) | CUDA0, Vulkan0 | PASS: `1.60e-03` / `6.78e-02` / `1.90e-02` (CUDA), `1.80e-03` / `8.22e-02` / `2.08e-02` (Vulkan) | 51.6 / 50.0 | 12709 / 11833 |
| `lingbot-map2-base-streaming-f32.gguf` | Lossless reference copy of the F32 checkpoint; diagnosis of weight-format effects; not kept on disk (`--outtype f32` regenerates it) | CUDA0, Vulkan0 | `verify_gguf.py` bit-exact vs the `.pt`; PASS: `1.78e-03` / `7.66e-02` / `2.03e-02` (CUDA), `1.91e-03` / `9.23e-02` / `2.07e-02` (Vulkan) | 66.3 / 53.7 | 13767 / 13054; slowest and largest, no advantage over `bf16` |
| `lingbot-map2-base-streaming-q8_0-f16h.gguf` | **Recommended deployment**: `q8_0` with F16 heads | CUDA0 (native and multi-architecture builds), Vulkan0 | PASS on both (16 frames): `1.91e-03` / `6.49e-02` / `2.00e-02` (CUDA), `1.82e-03` / `8.22e-02` / `2.06e-02` (Vulkan); 286 frames against PyTorch: rotation RMSE 0.121-0.128 deg (CUDA), 0.128-0.158 deg (Vulkan), against 0.139-0.140 deg for `q8_0` | 51.8 / 50.5 / 56.6, 42.3 | 11294 / 9946 |
| `lingbot-map2-base-streaming-q8_0.gguf` | Quantized deployment with F32 heads; superseded by `q8_0-f16h` | CUDA0 (cuBLAS and MMQ builds), Vulkan0, CPU (16-frame gate: stream pos `2.3e-03` / depth REL `1.75e-02`, pre-graphs build) | Weight rel RMS vs BF16 values `5.5e-3`; PASS: `1.49e-03` / `8.28e-02` / `1.94e-02` (CUDA), `1.93e-03` / `8.33e-02` / `2.08e-02` (Vulkan); the `--pipe` path is bit-identical to the CLI | 55.7 / 52.8 / 56.6, 42.3 | 11621 / 10303 |
| `lingbot-map2-base-streaming-q6_k.gguf` | Not a deployment format: passes the gates, but the rotation error grows along the stream and it is larger than `q8_0-f16h` (see "286 frames" below) | CUDA0, Vulkan0 | Weight rel RMS `1.8e-2`; PASS, the weakest: `2.81e-03` / `1.16e-01` / `2.11e-02` (CUDA), `3.04e-03` / `1.10e-01` / `2.27e-02` (Vulkan), position 4.5x the self-noise | 56.3 / 54.0 | 11393 / 10091 |
| `lingbot-map2-base-streaming-q4_k.gguf` | Storage experiment only, not kept on disk (`convert_lingbot2.py --outtype q4_k` regenerates it) | **Not a deployment format** | PARITY FAIL on both backends: stream pos `2.76e-02` / `2.79e-02` (budget `1e-02`), rot `3.67e-01` / `3.81e-01` deg, depth REL `5.32e-02` / `5.22e-02` (budget `2.3e-02`) | 47.6 / 67.2 (11-28) | 9267 / 9254: smallest but wrong |

### 286 frames: the quantized formats on a long stream

286 frames of `courthouse`, every frame a keyframe, against the Python engine
on the same frames (CUDA0, engine of 2026-11-29). Cells are rotation RMSE in
degrees / position RMSE / depth REL:

| weights | frames 0-95 | 96-191 | 192-285 | final-position offset |
| --- | --- | --- | --- | ---: |
| bf16 | 0.097 / 0.0035 / 1.67 % | 0.103 / 0.0026 / 1.22 % | 0.090 / 0.0034 / 0.99 % | 0.0008 |
| q8_0 | 0.139 / 0.0086 / 1.80 % | 0.140 / 0.0058 / 1.28 % | 0.140 / 0.0048 / 1.04 % | 0.0005 |
| q6_k | 0.145 / 0.0052 / 1.93 % | 0.233 / 0.0039 / 1.53 % | 0.266 (max 0.876) / 0.0055 / 1.24 % | 0.0018 |

Vulkan0 on the same frames (engine with the Vulkan LayerNorm fusion): bf16
0.109 / 0.093 / 0.108 deg, q8_0 + F16 heads 0.158 / 0.151 / 0.128 deg, q6_k
0.140 / 0.241 / 0.242 deg, final-position offsets 0.0004-0.0018. The stream
path is 24.2 scene units long, so every offset in the last column is 0.01 %
of it or less.

`q6_k` passes every budget (rotation 0.5 deg, position 0.01, depth 2.3 %)
and its trajectory ends 0.0018 scene units from the Python one, so it is not
"broken".
It is still not a deployment format: its rotation error is the only one that
grows along the stream (0.145 -> 0.266 deg, single frames up to 0.88 deg)
while bf16 and q8_0 stay flat, the growth is in the weights and not in the
engine (same kernels against bf16: 0.108 -> 0.232 deg for q6_k, 0.088 ->
0.106 deg for q8_0), and it saves nothing that matters: 209 MiB less than
`q8_0`, but 267 MiB more than `q8_0-f16h`, which is faster and more accurate.
Its positions are closer to Python than those of `q8_0` (0.004-0.005 against
0.005-0.009); the weak metric of `q6_k` is the rotation.

### What is quantized

`convert_lingbot2.py --outtype q8_0|q6_k|q4_k` quantizes only the 2-D backbone
matrices (`aggregator.*.weight`, LayerScale `gamma` excluded), from the
BF16-rounded values so the quantization error is measured against what Python
multiplies. Heads, norms, biases, conv kernels and tokens stay F32. With
`--head-dtype f16` the 2-D weights of the two heads are rounded to F16
instead (no quantization, half the bytes of F32); everything else is
unchanged. The quantizer is ggml's own `ggml_quantize_chunk` (through
`libggml-cpu.so`, the
same reference implementation the engine dequantizes with); `verify_gguf.py`
dequantizes every tensor and checks the relative RMS above. In the engine the
global-attention `attn.qkv.weight` rows are reordered as whole quantized rows
(`permute_rows_bytes`), so no second rounding happens.

## Streaming contract

All models share the checkpoint's streaming profile from the GGUF metadata:
prefix `scale_frames=8` (one batch, always persistent), `sliding_window=64`,
`max_frames=1024` committed positions. After the prefix only keyframes commit
(`--keyframe-interval N`, default `ceil(N/320)` = Uniform320); other steps
attend and discard. The K/V pool is BF16 by default (the Python engine's
`PagedKVCache` dtype); `--kv-dtype f16|f32` is available for diagnosis only.

## Regenerate

```bash
python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf          # or --outtype f32|f16|q8_0|q6_k|q4_k
python cpp_ggml/scripts/verify_gguf.py checkpoints/base-streaming/model_weights.pt \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
# recommended deployment model: add --head-dtype f16 to a q* type
python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0-f16h.gguf --outtype q8_0 --head-dtype f16
python cpp_ggml/scripts/compare_parity.py <image folder> --gguf cpp_ggml/models/gguf/<model>.gguf --frames 16
```
