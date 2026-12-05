# LingBot-Map 2.0 GGML benchmarks

Measured results of `scripts/run_benchmarks.py` (speed + memory),
`scripts/compare_parity.py` (accuracy) and `scripts/plot_accuracy.py` (accuracy
chart). Numbers are never synthetic: a missing GGUF or build is skipped by the
scripts, and every file here was produced by them on the host named below.

The per-feature patch filenames cited below are historical: the seven feature
commits on `lingbot-v1.1.1` were squashed into one commit (2026-12-03, tree
unchanged), now exported as the single
`cpp_ggml/third_party/patches/ggml-lingbot-v1.1.1.patch`.

## Protocol

- Engine A: `lingbot-map2-bench` (C++), one GGUF per weight format, on the
  ggml `CUDA0` and `Vulkan0` backends. Engine B:
  `scripts/benchmark_pytorch.py`, the official upstream `GCRStream` under its
  own bf16 autocast (no `torch.compile`), the same code `infer.py` runs.
- Identical stream for all engines: 64 frames of the official `courthouse`
  sequence, cover-resized to 512x288, Uniform320 keyframes (prefix 8 persistent,
  then every `ceil(64/320) = 1` frame), bf16 K/V pool, **one warm-up stream and
  one measured stream**; image decoding and the input upload are excluded,
  load time is reported separately.
- Interleaved measurement: per weight format CUDA0 then Vulkan0, then PyTorch
  eager and `torch.compile`, two passes; every row keeps the lowest stream
  median of its two passes. The host drifts by +-10 % within minutes (other
  jobs, CPU frequency scaling), so one sequential pass per engine would compare
  different host states. The passes agreed within 1 ms per row.
- The headline table (`inference_speed.*`) CUDA0 and PyTorch rows were
  re-measured on 2026-12-01 (after the element-wise ADD/MUL chain fusion,
  `ggml-cuda-binbcast-chain-fusion.patch`; desktop session resident, GPU util
  ~11 %, two passes of the ggml bf16 row agreed within 0.1 ms): CUDA0 +
  PyTorch eager in the same window, `torch.compile` from the same session.
  The Vulkan0 rows and the CUDA0 `f32` row keep their 2026-11-30 values (the
  f32 GGUF is no longer kept on disk; the Vulkan element-wise chain fusion of
  2026-12-01 postdates them and reads -0.9 to -1.2 ms/step in an interleaved
  A/B, annotated under "Reading the numbers" instead of mixing windows).
  The 2026-11-30 headline (evening, quiet window,
  after the CUDA-graphs engine and the 286-frame audit) had CUDA0 + PyTorch
  eager in the same window, `torch.compile` from the same session (its
  CUDA-graph replay is insensitive to the host load), Vulkan0 with the
  attention split, the LayerNorm fusion and both 64x64
  GEMM tiles (`ggml-vulkan-mm-xs-tile.patch`, `ggml-vulkan-mmq-xs-tile.patch`).
  One earlier Vulkan pass of that session was discarded: a transient parallel
  job inflated the f16/f32 device peaks by ~4 GB and the quantized medians by
  ~8 ms; the kept pass ran on an idle GPU and reproduces the afternoon
  relative ordering. The afternoon loaded-window table (desktop GPU util
  30-36 %, every engine inflated by roughly 2-4 ms) is archived as
  `inference_speed_prev.*`.
- Host: NVIDIA RTX 4090 24 GiB (i9-14900K), CUDA 13.0, Vulkan 1.4.350 SDK on driver
  580.95.05, torch 2.13.0+cu130, ggml v1.1.1, engine build of 2026-12-01 (CUDA
  and PyTorch headline rows), 2026-11-30 (Vulkan rows and the CUDA f32 row).

```bash
python cpp_ggml/scripts/run_benchmarks.py --image_folder <courthouse folder> --frames 64 \
    --pytorch-checkpoint checkpoints/base-streaming/model_weights.pt            # CUDA0 + PyTorch
python cpp_ggml/scripts/run_benchmarks.py --build cpp_ggml/build-vulkan --backends Vulkan0 \
    --extra-csv cpp_ggml/benchmarks/inference_speed_vulkan.csv --name inference_speed  # + Vulkan0
python cpp_ggml/scripts/compare_parity.py <courthouse folder> --gguf <model>.gguf --frames 16 [--cli ... --backend Vulkan0]
python cpp_ggml/scripts/plot_accuracy.py --parity parity_weights.md --label "ggml CUDA0" \
    --parity parity_vulkan.md --label "ggml Vulkan0" --self-noise parity_weights.md
```

## Speed and memory: every GGUF on CUDA and Vulkan against the official PyTorch engine

`inference_speed.{csv,md,png}`, cuBLAS CUDA build (`LINGBOT_GGML_CUDA_FORCE_CUBLAS=ON`)
and Vulkan build (`LINGBOT_GGML_VULKAN=ON`): the 2026-12-01 CUDA / PyTorch
session and the 2026-11-30 Vulkan session described
above (Protocol). Stream latency of 64 frames (the K/V grows with every
committed frame, so the median step is longer than the early steps). Full
columns (load, p90, max, device memory after load) are in the CSV.
`bf16` is the BF16-backbone parity reference (the exact values the
official engine's autocast multiplies, F32 heads/norms/biases); the file is
`...-bf16.gguf`, see `../models/MODEL_CARD.md` "What bf16 is for".

| engine | backend | weights | KV | model MB | load ms | prefix ms/frame | stream ms/frame (median) | p90 | stream FPS | device peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| ggml | CUDA0 | bf16 | bf16 | 2683 | 1604 | 33.0 | 41.5 | 47.2 | 24.1 | 12261 |
| ggml | CUDA0 | f16 | bf16 | 2209 | 2637 | 31.6 | 48.0 | 53.9 | 20.9 | 12941 |
| ggml | CUDA0 | f32 | bf16 | 4413 | 5262 | 63.0 | 66.3 | 73.4 | 15.1 | 13767 |
| ggml | CUDA0 | q8_0 | bf16 | 1875 | 1563 | 32.1 | 51.4 | 58.0 | 19.5 | 11801 |
| ggml | CUDA0 | q6_k | bf16 | 1666 | 1476 | 32.3 | 52.2 | 57.8 | 19.1 | 11573 |
| ggml | CUDA0 | q8_0-f16h | bf16 | 1399 | 1166 | 32.0 | 49.5 | 55.8 | 20.2 | 11447 |
| pytorch | cuda | bf16-autocast | bf16 | 4413 | 6730 | 22.8 | 49.4 | 55.2 | 20.2 | 14107 |
| ggml | Vulkan0 | bf16 | bf16 | 2683 | 2097 | 27.2 | 49.1 | 55.1 | 20.4 | 11358 |
| ggml | Vulkan0 | f16 | bf16 | 2209 | 2746 | 27.1 | 50.0 | 55.0 | 20.0 | 11833 |
| ggml | Vulkan0 | f32 | bf16 | 4413 | 2944 | 27.8 | 53.7 | 59.4 | 18.6 | 13054 |
| ggml | Vulkan0 | q8_0 | bf16 | 1875 | 1594 | 28.2 | 52.8 | 56.9 | 18.9 | 10303 |
| ggml | Vulkan0 | q6_k | bf16 | 1666 | 1561 | 31.1 | 54.0 | 60.7 | 18.5 | 10091 |
| ggml | Vulkan0 | q8_0-f16h | bf16 | 1399 | 1694 | 28.0 | 50.5 | 62.3 | 19.8 | 9946 |
| pytorch | cuda | bf16-autocast+compile | bf16 | 4413 | 7675 | 49.3 | 40.6 | 46.6 | 24.6 | 12794 |

![Speed and memory: ggml CUDA0, ggml Vulkan0, official PyTorch](inference_speed.png)

Do the ggml models align with the official engine?

- **Accuracy: yes on both backends for every format except q4_k** (table and
  chart below), and on the 96-frame gate of `cpp_ggml/README.md`. The PyTorch
  engine is the reference of that comparison, so it has no accuracy row of its
  own; its place in the speed table is the performance target.
- **Speed: CUDA is 16 % faster than eager PyTorch in the same window
  (41.5 vs 49.4 ms/frame for bf16) and sits at the `torch.compile` number
  of the same window (40.6) — the step-invariant cgraph of the engine's
  "CUDA graphs" section replays the streaming step and closes the launch gap
  that used to make the latency track the host load. Vulkan with all five
  patches reads 49.1 for bf16 in its 11-30 window (the chain fusion postdates
  the row, -1.2 ms in its own A/B), also below eager.**
  The weight format is not a speed
  knob among the f16/quantized formats (within 4.7 ms on CUDA, 4.9 ms on
  Vulkan, f32 excepted); bf16's BF16 cuBLAS path is a further ~9 ms faster
  than the quantized ones on CUDA, and f32 is bandwidth-bound. Quantization
  buys memory.
- **Memory: every ggml format except f32 needs less device memory than either
  PyTorch row (q8_0-f16h 11447 vs 12794 MB peak on CUDA).**

![Accuracy per weight format, CUDA and Vulkan, against the budgets and the Python self-noise](accuracy_weights.png)

Measured on the **earlier** engine build of 2026-11-28 (before the
launch-overhead work of the current build), so its absolute numbers are not
comparable to the table above; what it shows is that the MMQ build
(`inference_speed_mmq.*`, `-DLINGBOT_GGML_CUDA_FORCE_CUBLAS=OFF`: integer
tensor-core kernels for quantized weights) only gains ~5 ms over cuBLAS:

| engine | weights | model MB | load ms | prefix ms/frame | stream ms/frame (median) | FPS | device peak MB |
|---|---|---:|---:|---:|---:|---:|---:|
| ggml | bf16 | 2683 | 3398 | 44.8 | 122.8 | 8.1 | 11149 |
| ggml | q8_0 | 1875 | 1219 | 40.2 | 122.5 | 8.2 | 10306 |
| ggml | q6_k | 1666 | 1162 | 41.7 | 124.0 | 8.1 | 10061 |
| ggml | q4_k | 1443 | 1013 | 40.7 | 122.4 | 8.2 | 9786 |

## Accuracy per weight format and backend (`parity_weights.md`, `parity_vulkan.md`)

GGML vs the Python engine on the same 16 frames (courthouse, 512x288, bf16
K/V pool, both backends on the engine build of 2026-11-30 evening — the
CUDA-graphs engine: shared graph with the fused `[64, kv_total, heads*layers]`
K/V pool and the per-step camera bank mask; CUDA0 replays the step-invariant
cgraph while Vulkan0 keeps the per-slot view write, the visible-prefix camera
view and the split-K long-KV attention rule plus its LayerNorm fusion and both
64x64 GEMM tiles; the element-wise ADD/MUL chain fusion of 2026-12-01 is
bit-exact on both backends and keeps every digit). Every format was re-gated
on that build on both backends.
The prefix rows are digit-identical to the pre-graphs build on both backends
(the prefix batch never enters the replayed graph); the streaming rows move
with the new kernel sequence (bf16 CUDA stream rot RMSE 2.80e-02 ->
7.13e-02, depth REL 1.51e-02 -> 1.98e-02; on Vulkan the fused pool changes the
strides the attention kernels read, rot 2.97e-02 -> 9.17e-02) — everything
stays inside the budgets, at about twice the pre-graphs rotation distance and
the same order as the CUDA-to-Vulkan distance.
Budgets and the Python-vs-Python self-noise are in the files. Every PASS also
holds on the prefix group; CUDA bf16 prefix is pos `4.7e-04` / rot `2.4e-02`
deg / depth REL `6.3e-03`, digit-identical to the pre-graphs build and inside
the Python self-noise on every metric.

| weights | CUDA stream pos RMSE | CUDA stream rot RMSE | CUDA stream depth REL | Vulkan stream pos RMSE | Vulkan stream rot RMSE | Vulkan stream depth REL | conf MAD (CUDA / Vulkan) | verdict (both) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| bf16 | 1.84e-03 | 7.13e-02 | 1.98e-02 | 1.76e-03 | 9.17e-02 | 2.04e-02 | 0.474 / 0.536 | PASS |
| f16 | 1.60e-03 | 6.78e-02 | 1.90e-02 | 1.80e-03 | 8.22e-02 | 2.08e-02 | 0.486 / 0.538 | PASS |
| f32 | 1.78e-03 | 7.66e-02 | 2.03e-02 | 1.91e-03 | 9.23e-02 | 2.07e-02 | 0.478 / 0.534 | PASS |
| q8_0 | 1.49e-03 | 8.28e-02 | 1.94e-02 | 1.93e-03 | 8.33e-02 | 2.08e-02 | 0.511 / 0.557 | PASS |
| q6_k | 2.81e-03 | 1.16e-01 | 2.11e-02 | 3.04e-03 | 1.10e-01 | 2.27e-02 | 0.548 / 0.597 | PASS (weakest) |
| q8_0-f16h | 1.91e-03 | 6.49e-02 | 2.00e-02 | 1.82e-03 | 8.22e-02 | 2.06e-02 | 0.502 / 0.558 | PASS |
| q4_k (11-28 Vulkan) | 2.76e-02 | 3.67e-01 | 5.32e-02 | 2.79e-02 | 3.81e-01 | 5.22e-02 | 0.697 / 0.660 | **FAIL** |
| *self-noise* | *6.3e-04* | *3.28e-02* | *1.16e-02* | | | | *0.062* | |

For bf16 both backends sit within 2.8x of the Python self-noise on every
gated metric (rotations 2.2-2.8x, depth 1.7-1.8x, conf MAD rises the most at
~8x — the confidence map is the most kernel-numerics-sensitive output and
carries no budget). The two backends pass at the same order of distance from
the reference and from each other (bf16 stream rot 7.13e-02 vs 9.17e-02,
depth 1.98e-02 vs 2.04e-02); the 96-frame gate was re-run on CUDA0 bf16
(stream rot 1.44e-01 vs the 96-frame self-noise 9.54e-02, depth REL 1.98e-02)
and passes with the same headroom (`cpp_ggml/README.md`).

## Reading the numbers

- **Memory is the quantization win**: q8_0 saves ~0.8 GB of device peak vs
  bf16 (10480 vs 11288 MB on CUDA, 10537 vs 11330 MB on Vulkan) at parity.
  f32 is the heaviest format with no accuracy gain over bf16: the bf16 K/V
  cache rounding shared by all engines, not the weight format, dominates the
  depth deviation.
- **The F32 heads cost memory and time, F16 heads fix both.** With
  `--head-dtype f16` the `q8_0` model goes from 1875 to 1399 MB and, in an
  interleaved A/B of 2026-11-29, from 43.75 to 41.87 ms/frame on CUDA and
  from 57.47 to 54.82 on Vulkan, at 9595 / 9549 MB peak (table and accuracy:
  `../README.md`, "F16 heads and PyTorch").
- **Speed is not weight-format bound.** The f16 and quantized formats land
  within 4.7 ms on CUDA and 4.9 ms on Vulkan (f32 excepted), and MMQ only
  gained ~5 ms over cuBLAS: the quantized GEMMs are not the bottleneck.
  bf16's BF16 path is the fastest CUDA format (42.5 ms).
- **The CUDA step is attention- and launch-bound.** `LINGBOT_PROFILE=1` splits
  one CUDA streaming step into 5096 graph nodes (~3200 kernels): graph build
  2.2 ms, allocation 0.4 ms, CPU enqueue 36-51 ms, GPU wait 0.2 ms. The CPU
  thread and the GPU need the same time, so the latency tracks the host load
  (43-53 ms for bf16 across sessions; 51-54 ms with a 17-core job next to
  it), while `torch.compile` replays CUDA graphs and stays at 44-49 ms. The
  GPU time itself is dominated by the attention over the growing K/V (24 x
  0.71 ms at frame 63, 124 TFLOPS, the bf16 tensor-core rate cuBLAS reaches on
  the same shapes) and the cuBLAS GEMMs (~9 ms); the per-op profiles are in
  `cpp_ggml/README.md` ("Benchmarks"). By nsys the GPU is busy 37-49 ms of a
  43-52 ms step and idles about 8 ms while the CPU enqueues: a replayed graph
  would leave about 42 ms, so the launch gap is worth 1-10 ms and the kernel
  time is the floor.
- **ggml is faster than PyTorch only on a quiet host.** Same session,
  2026-11-29, interleaved: PyTorch eager 49.5 ms/frame, `torch.compile`
  47.5-48.3, ggml CUDA0 with `q8_0` + F16 heads 41.5-41.8 on a quiet host and
  43.5-49.4 next to a running job (device peak 9439-9969 MB against
  12037-13333 for the two PyTorch rows). The ggml latency follows the host
  CPU load; the PyTorch numbers did not move.
- **The Vulkan step was dispatch-bound, and its attention was under-occupied.**
  ~2850 dispatches per step, the small ADD / MUL / NORM kernels cost 5-15 µs
  each (14 ms together at frame 11), and ggml-vulkan fused neither
  NORM+MUL+ADD nor reduced `norm.comp` through subgroups. The attention over
  the long K/V ran 160 workgroups on 128 shader cores and reached only ~62
  TFLOPS; the split-K rule of `cpp_ggml/third_party/patches/ggml-vulkan-fa-split-k.patch`
  (KV >= 4096, NVIDIA, coopmat2, at most 4 splits) raises it to 95-125 TFLOPS
  and took the stream median from 66.9 to 57.3 ms (interleaved A/B on an idle
  GPU, 10 runs per arm: median 66.5 -> 58.7, p90 79.2 -> 67.0 ms). That left
  10.7 ms to CUDA. The second patch,
  `cpp_ggml/third_party/patches/ggml-vulkan-norm-mul-add-fusion.patch`, then fuses 282 of
  the 286 LayerNorms per step into one kernel each (6.5-9 µs instead of a
  17-23 µs norm plus two 5-7 µs dispatches): 4-7 ms per step less, 70.1 ->
  63.1 ms for bf16 on a GPU shared with another job, in an interleaved A/B
  through one binary (`GGML_VK_DISABLE_NORM_MUL_ADD_FUSION=1` selects the
  unfused arm). The speed table above predates that patch. What is left of
  the gap to CUDA is mostly the Vulkan GEMMs: about 20 ms of a q8_0 step
  against about 8 ms of cuBLAS GEMMs on the CUDA step. The third patch,
  `cpp_ggml/third_party/patches/ggml-vulkan-mm-xs-tile.patch`, gives the F16/BF16 matmul
  pipelines a 64x64 tile with 256 threads (per call 39.0 -> 19.6 us for
  1024x581x1024, 79.0 -> 46.3 for 4096x581x1024; 2.6-3.5 ms off a `bf16`
  step in an interleaved A/B, `GGML_VK_DISABLE_MM_XS_TILE=1` selects the off
  arm). It does not touch the quantized matmul pipelines that `q8_0` runs
  through. The fourth patch,
  `cpp_ggml/third_party/patches/ggml-vulkan-mmq-xs-tile.patch`, gives those quantized
  pipelines (`tc_mmq` / `tc_mmq_k`) the same 64x64 tile: the 128x128 m tile
  cuts 1024x581 into 40 workgroups on 128 shader cores, the xs tile gives 160.
  Interleaved A/B through one binary (`GGML_VK_DISABLE_MMQ_XS_TILE=1` selects
  the off arm): q8_0 -3.6 ms/step (56.98 -> 53.37, 5 pairs), q6_k -3.7 ms
  (58.77 -> 55.12, 3 pairs), bf16 unchanged; the 16-frame gate of every
  quantized format passes with every digit unchanged. The headline Vulkan
  rows include it.
- **The CUDA bias adds now ride the GEMM epilogue.** Of the ~680 F32 add
  launches of a bf16 step (nsys: 12,248 over a 64-frame run, 104 ms), ~250
  are broadcast bias adds right after a cuBLAS GEMM. The fusion of
  `cpp_ggml/third_party/patches/ggml-cuda-mul-mat-bias-fusion.patch` moves them into
  `cublasLtMatmul` with `CUBLASLT_EPILOGUE_BIAS` (single-matrix F32-output
  case, plans cached per shape): add launches 38,380 -> 22,148 on the 64-frame
  run, total kernels 184,448 -> 168,792. The GPU busy time only drops
  ~0.45 ms/step (the epilogue GEMMs are slightly slower than the plain ones);
  the win is on the launch-bound CPU side: interleaved `LINGBOT_PROFILE`
  enqueue A/B on a quiet window, 4 pairs, median 45.00 -> 43.75 ms
  (-1.25 ms/step). `GGML_CUDA_DISABLE_MM_BIAS_FUSION=1` selects the off arm.
  Quantized MMQ (q8_0 / q6_k) and the F16-output path keep the separate add;
  the 16-frame gate passed on every format on that build (bf16 stream depth
  REL 0.0151 against 0.0116 self-noise). A re-verified paired A/B under desktop load
  (3 pairs) reads -0.7 to -2.9 ms on the streaming median. The fusion is
  guarded to mid-N shapes (`64 <= N <= 2048`, the streaming N = 581 here):
  the tiny-N camera-head GEMMs (N = 1, or N = frames in the prefix batch) are
  GEMV-like and the large-N one-shot backbone batch (N = 4648) keeps the
  plain GEMM. An apparent +6 ms/frame prefix penalty in block runs did not
  survive interleaved PROFILE pairs (prefix enqueue swings 195-339 ms under
  the desktop load, paired differences -5 to +140 ms) and a fusion counter
  showed zero prefix fusions under the guard: host-load drift, not a kernel
  effect. With the guard the bf16 gate read prefix pos `4.7e-04` / rot
  `2.42e-02` / depth REL `6.3e-03`, stream `6.7e-04` / `2.80e-02` /
  `1.51e-02`, all inside the self-noise band (2026-11-30 midday build; the
  current CUDA-graphs build re-passes with stream rot `7.13e-02` / depth
  `1.98e-02`, `parity_weights.md`).
- **The CUDA element-wise chains now ride one kernel.** After the bias
  epilogue, the remaining one-launch-per-op block was the LayerScale `MUL` +
  residual `ADD` of every block and the RoPE combine `MUL` + `ADD`.
  `cpp_ggml/third_party/patches/ggml-cuda-binbcast-chain-fusion.patch` fuses
  adjacent F32 `ADD -> MUL -> ADD` and `MUL -> ADD` into one
  `k_bin_bcast_chain` launch, rounding every intermediate with
  `__fadd_rn` / `__fmul_rn` (no FMA contraction): the 64-frame output is
  byte-identical to the unfused build. nsys per streaming step: 324 fusions
  (320 `MUL -> ADD` + 4 `ADD -> MUL -> ADD`; the bias epilogue already eats
  most bias adds), plain `k_bin_bcast` 863 -> 211 launches, GPU time
  -0.67 ms. Interleaved A/B (`GGML_CUDA_DISABLE_CHAIN_FUSION=1` off arm,
  5 pairs, desktop session resident): ~42.0 -> 41.47 ms stream median
  (~0.55 ms/step). The 2026-12-01 headline CUDA rows include it; bf16 and
  q8_0-f16h re-pass the 16-frame gate with unchanged digits.
- **The Vulkan element-wise chains now ride one dispatch too.**
  `cpp_ggml/third_party/patches/ggml-vulkan-binbcast-chain-fusion.patch` ports
  the same fusion to the Vulkan backend: one `bin_bcast_chain.comp` dispatch
  per `ADD -> MUL -> ADD` / `MUL -> ADD` chain, `precise` intermediates
  (SPIR-V NoContraction) instead of `__fadd_rn` / `__fmul_rn`, same bit-exact
  contract — the 16-frame output and every per-frame stream file of bf16 and
  q8_0-f16h are byte-identical to the `GGML_VK_DISABLE_BIN_BCAST_CHAIN=1` arm,
  and the Vulkan0 parity gate keeps every digit of `parity_vulkan.md`.
  `GGML_VK_PERF_LOGGER=1`: 324 fusions per streaming step (148 3-op + 176
  2-op; Vulkan has no bias epilogue, so more 3-op chains fire whole than on
  CUDA). Interleaved A/B, one binary, six paired rounds after a discarded
  warm-up (desktop session resident): bf16 stream median -1.16 ms (5/6 pairs
  negative, mean -1.33, p90 -1.43), q8_0-f16h -0.92 ms (6/6). ~1-2 % of the
  step: with the LayerNorm fusion in, the Vulkan step is GEMM-bound, not
  dispatch-bound. The headline Vulkan rows predate the patch and are kept as
  they are. The stream-K env switches (`GGML_VK_FORCE_STREAM_K` /
  `GGML_VK_DISABLE_STREAM_K`) read no measurable difference on this workload
  (three interleaved rounds each: default 49.6, force 49.5, disable 49.2 ms
  bf16 median).
- **What CUDA graphs fix now.** ggml v1.1.1 captures a graph only when the
  cgraph is reused: the cache key is `cgraph->nodes[0]` and every node's
  `data` / `nb` / `view_offs` must be identical between two consecutive calls
  (`ggml_cuda_graph_update_required`). The engine used to write the K/V page of
  frame `c` through a view at `slot(c)`, so each streaming step had a
  different view tensor and would re-capture every step. That blocker is gone:
  the engine is now step-invariant (K/V writes through `ggml_set_rows` with
  index tensors, persistent F16 masks, a fused K/V pool, persistent graph
  context per step shape) and the streaming step replays — bench stream
  median 46.5 -> 41.0 ms on a quiet host, and the latency no longer tracks
  the host load (`cpp_ggml/README.md`, "CUDA graphs"). The ceiling held: the
  GPU time of a step is about 42 ms.
- Run-to-run variation of the host is ~5-15 % on latency: the earlier
  `inference_speed_cublas.*` session measured 130 ms (ggml) and 68 ms
  (PyTorch); compare rows of one file, not across files.

## CPU backend (ggml-cpu)

Same 16 frames, `cpp_ggml/build-cpu/lingbot-map2-cli ... CPU 288 512 ... --threads
24`, engine build of 2026-11-28. The CPU flash-attention kernel needs the
per-step camera bank mask (see `cpp_ggml/README.md#backends`); with the old
single-row mask q8_0 produced NaN on this backend.

| weights | group | pos RMSE | rot RMSE | fov | depth REL | conf MAD |
|---|---|---:|---:|---:|---:|---:|
| bf16 | prefix | 3.7e-04 | 2.6e-02 | 1.4e-03 | 6.2e-03 | 0.088 |
| bf16 | stream | 9.0e-04 | 3.0e-02 | 1.1e-03 | 1.54e-02 | 0.074 |
| q8_0 | prefix | 1.1e-03 | 4.5e-02 | 2.4e-03 | 8.5e-03 | 0.135 |
| q8_0 | stream | 2.3e-03 | 5.9e-02 | 2.0e-03 | 1.75e-02 | 0.127 |

Both stay inside the CUDA budgets (`pos_rmse <= 0.01`, `rot_rmse <= 0.5`,
`fov <= 0.01`, `depth_rel <= 0.023`). Speed: ~4.5 min for the 16 frames on 24
threads (~17 s per streaming frame vs 0.057 s on Vulkan and 0.047 s on CUDA), so
the CPU backend is a debugging aid, not a deployment target.

## Files

| file | content |
|---|---|
| `inference_speed.{csv,md,png}` | **headline**: speed + memory, ggml CUDA0 + ggml Vulkan0 + PyTorch, all formats |
| `inference_speed_vulkan.{csv,md,png}` | speed + memory, Vulkan build alone (2026-11-30, with the attention split, the LayerNorm fusion and both 64x64 GEMM tiles; the element-wise chain fusion postdates them, its A/B is -0.9 to -1.2 ms/step) |
| `inference_speed_cublas.{csv,md,png}` | speed + memory, cuBLAS build, all formats + PyTorch (earlier engine build) |
| `inference_speed_mmq.{csv,md,png}` | speed + memory, MMQ build, quantized formats + bf16 (earlier engine build) |
| `accuracy_weights.png` | chart: accuracy per weight format, CUDA and Vulkan, with budgets and self-noise |
| `parity_weights.md` | accuracy per weight format, CUDA (raw `compare_parity.py` tables, self-noise, budgets; 2026-11-30 build with the bias fusion, incl. q8_0-f16h) |
| `parity_vulkan.md` | accuracy per weight format, Vulkan0 (raw tables, engine with the Vulkan LayerNorm fusion and both GEMM tiles) |
| `parity_cpu.md` | accuracy of the CPU backend, bf16 and q8_0 (raw tables) |
| `parity_geometry.md` | accuracy of the bf16 geometry variants (512x384 / 512x320 / 512x272, `convert_lingbot2.py --width/--height`), CUDA0 |
| `accuracy_kitti.md` | **end-to-end**: full KITTI odometry (11 sequences, 23,201 frames), PyTorch vs ggml bf16 CUDA0, ATE / RPE / micro AUC |
| `*.bin` | packed input blobs, regenerated by the scripts (git-ignored) |
