# LingBot-Map 2.0 C++ GGML engine

A pure C++ inference engine for the LingBot-Map 2.0 Online streaming model,
built on [ggml](https://github.com/ggml-org/ggml) v1.1.1 (pinned submodule in
`third_party/ggml`, branch `lingbot-v1.1.1` on the fork
[Asher-1/ggml](https://github.com/Asher-1/ggml)). It mirrors the Python
package `lingbot_map2` function by function and is validated against it by
`scripts/compare_parity.py`.

```
cpp_ggml/
├── CMakeLists.txt          LINGBOT_GGML_CUDA / LINGBOT_GGML_VULKAN /
│                           LINGBOT_GGML_CUDA_FORCE_CUBLAS (ON) / LINGBOT_GGML_BUILD_BENCH (ON)
├── third_party/
│   ├── ggml/               pinned submodule, branch lingbot-v1.1.1 (fork Asher-1/ggml)
│   └── patches/            ggml-lingbot-v1.1.1.patch, the squashed commit's diff (re-apply after a bump)
├── include/lingbot_map2.h  public API: model::load / online / reset, model_info, output
├── src/model.cpp           the graph: embed (DINOv3) -> 24 x (frame block, global block) -> camera head, DPT head
├── src/backend.{cpp,h}     ggml-backend init (CUDA / Vulkan / CPU), TF32 switch
├── src/gguf_loader.{cpp,h} mmap GGUF reader with metadata / tensor lookup
├── tools/lingbot-map2-cli.cpp   CLI: IMAGE_FLOAT32.bin -> LBO1 / LBP2 / LBF3, or `--pipe` frame by frame
├── tools/lingbot-map2-bench.cpp  streaming throughput + memory per weight format
├── models/
│   ├── MODEL_CARD.md      weight formats, checkpoint dtype, Q8_K note, accuracy per model
│   └── gguf/, pytorch/    GGUFs and the upstream checkpoint (git-ignored)
├── benchmarks/             measured speed / memory / accuracy: CSV, Markdown, PNG + README
└── scripts/
    ├── checkpoint_io.py     checkpoint source: local .pt / .safetensors or the Hub pair (the engine's own SHA-256 contract)
    ├── convert_lingbot2.py  checkpoint -> GGUF (bf16 / f16 / f32 / q8_0 / q6_k / q4_k)
    ├── verify_gguf.py        GGUF vs checkpoint: bit-exact for bf16 / f16 / f32, dequantized RMS for q*
    ├── pack_images.py        image folder -> float32 [F, 3, H, W] blob for the CLI
    ├── compare_parity.py      ggml vs Python engine on the same frames
    ├── run_benchmarks.py      speed + memory, every GGUF on CUDA0 / Vulkan0 vs PyTorch -> benchmarks/*.csv|md|png
    ├── plot_accuracy.py       accuracy per weight format from the parity tables -> benchmarks/accuracy_weights.png
    └── benchmark_pytorch.py   the upstream GCRStream under bf16 autocast, same stream protocol
```

`ggml_infer.py` (repository root) is the `infer.py` counterpart on this engine and
needs no PyTorch; `benchmark/run_ggml.py` plugs the engine into the official
evaluation benchmark.

## Build

Requirements: CMake >= 3.14, a C++17 compiler. CUDA 12.x at `/usr/local/cuda`
for the CUDA backend (the accuracy and speed reference), or the Vulkan SDK
for Vulkan. A fresh clone needs the submodule first
(`git submodule update --init cpp_ggml/third_party/ggml`, fetched from the
fork `Asher-1/ggml`). Either way the build is the same two commands:

```bash
export PATH=/usr/local/cuda/bin:$PATH                       # nvcc is not on PATH by default
cmake -S cpp_ggml -B cpp_ggml/build-cuda \
      -DCMAKE_BUILD_TYPE=Release -DLINGBOT_GGML_CUDA=ON
cmake --build cpp_ggml/build-cuda --parallel 8
# -> cpp_ggml/build-cuda/lingbot-map2-cli
```

Device code targets, three ways:

- no flag: native. ggml compiles for the GPU of the build host only, SASS of
  that architecture and no PTX (`cuobjdump --list-elf` / `--list-ptx` show
  `sm_89` alone for the binary built on this host), so that binary cannot run
  on any other GPU generation: not on an RTX 3090 (`sm_86`), not on a Tesla
  T4 (`sm_75`).
- `-DGGML_NATIVE=OFF`: ggml's distribution list, `50-virtual;61-virtual;
  70-virtual;75-virtual;80-virtual;86-real;89-real;90-virtual` in
  `libggml-cuda` and in the engine's own `exact_attn` kernel alike: SASS for
  `sm_86` and `sm_89`, PTX for the other six (JIT-compiled by the driver at
  load). About 25 minutes of nvcc on this host, `libggml-cuda` grows from
  354 to 736 MB, and the binary is as fast as the native one on the RTX 4090
  (bf16 43.1-43.4 vs 43.3-43.5 ms/frame, the 16-frame parity digits
  identical). This is the build for a release.
- `-DLINGBOT_GGML_CUDA_ARCHITECTURES=86-real;89-real` (CMake
  `CMAKE_CUDA_ARCHITECTURES` syntax): an explicit list for a known device set.

On a device below compute capability 8.0 `exact_attn` cannot run (it needs
`mma.m16n8k16` and `cp.async`): the wrapper prints one line on stderr and
every attention goes to ggml's flash-attention kernel, whose F16 `P * V`
accumulation drifts the pose over a long stream ("Precision contract"). No
pre-Ampere device was available while this was written: that path is compiled
and linked (`cuobjdump` shows empty placeholder kernels for the older
architectures), never executed, and whether cuBLAS runs the `bf16`
format on a Turing card is likewise untested.

`GGML_NATIVE` also governs the CPU library: native compiles `libggml-cpu`
with `-march=native` for the build host (an i9-14900K here), which is an
illegal-instruction crash on any CPU without those instructions; with
`GGML_NATIVE=OFF` it is built for the AVX2 baseline instead (SSE4.2, FMA,
F16C, BMI2), i.e. for x86-64 CPUs from Haswell (2013) on, and for nothing
older and nothing that is not x86-64.

CPU-only debugging: drop `-DLINGBOT_GGML_CUDA`, build into
`cpp_ggml/build-cpu` and pass backend `CPU` (slow: ~4.5 min for the 16-frame
parity set on 24 threads, see "Backends"). `-DLINGBOT_GGML_CUDA_FORCE_CUBLAS=OFF`
builds the integer tensor-core (MMQ) kernels for quantized weights instead of
dequantize + cuBLAS. `lingbot-map2-bench` is built with the same commands
(`-DLINGBOT_GGML_BUILD_BENCH=OFF` skips it). The ggml submodule sits on the
branch `lingbot-v1.1.1`: upstream tag v1.1.1 plus one squashed commit with
five Vulkan features
(fa split-K, NORM_MUL_ADD fusion, 64x64 mm xs tile, 64x64 mmq xs tile,
element-wise ADD/MUL chain fusion) and
two CUDA features (MUL_MAT + broadcast bias cublasLt epilogue fusion,
element-wise ADD/MUL chain fusion; see "Benchmarks").
`third_party/patches/ggml-lingbot-v1.1.1.patch` holds the exported diff of
that commit — the re-apply
source after a ggml bump. The branch is pushed to the fork
`Asher-1/ggml` and `.gitmodules` points there, so a fresh clone fetches it
with the submodule. The one kernel this
engine adds (an F32-accumulating flash attention,
`src/exact_attn.cu`, see "Precision contract") is compiled into the engine and
wraps the ggml CUDA backend from the outside.

## Convert the checkpoint

```bash
# from the published Hub release (config.json + SHA256SUMS + model.safetensors)
python cpp_ggml/scripts/convert_lingbot2.py --hub \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/verify_gguf.py --hub \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf

# or from a local checkpoint (model_weights.pt / model.safetensors)
python cpp_ggml/scripts/convert_lingbot2.py \
    checkpoints/base-streaming/model_weights.pt \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/verify_gguf.py \
    checkpoints/base-streaming/model_weights.pt \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
```

`--hub` fetches the architecture config, `SHA256SUMS` and `model.safetensors`
from one Hugging Face revision -- the pair `GCRStream.from_pretrained`,
`demo.py` and `infer.py` load by default -- and converts it directly, so no
PyTorch `.pt` download is needed. Both tools resolve and audit the checkpoint
through the Python engine's own `lingbot_map2.utils.checkpoint`
(`scripts/checkpoint_io.py`): the config is validated, the Safetensors manifest
must agree with it, and the weights must hash to the published digest;
`convert_lingbot2.py` records the hash of the file it converted in
`lingbot-map2.checkpoint_sha256`. A local checkpoint uses `--config`, else
`<checkpoint>.json`, else the `config.json` next to the weights.

Tensor names are the `state_dict` keys; the checkpoint `config.json` becomes
GGUF metadata (`lingbot-map2.graph_version = "gcr-v2"`, width / height /
scale_frames / sliding_window / camera_iterations / max_frames), so the C++
graph never hard-codes a shape and refuses a mismatching contract.

`--outtype`:

| type | backbone matmul / conv weights | heads, norms, tokens, biases |
| --- | --- | --- |
| `bf16` (default) | BF16 -- exactly what Python autocast multiplies with | F32 |
| `f16` | F16 | F32 |
| `f32` | F32 | F32 |
| `q8_0` / `q6_k` / `q4_k` | the 2-D `aggregator.*.weight` matrices in Q8_0 / Q6_K / Q4_K (quantized from the BF16 values); everything else F32 | F32 |

`--head-dtype f16` (allowed with a `q*` type only) stores the 2-D weights of
the camera and depth heads as F16 instead of F32; the file name is up to you
(`lingbot-map2-base-streaming-q8_0-f16h.gguf` below). The engine reads it from
the GGUF (`lingbot-map2.head_dtype`) and multiplies with those weights as
stored (F16 weight x F32 activation, F32 accumulation, on CUDA and Vulkan),
so the heads take half the weight memory and half the GEMV bandwidth. Without
the flag every head is F32 and a GGUF without the key behaves as before.

```bash
python cpp_ggml/scripts/convert_lingbot2.py \
    checkpoints/base-streaming/model_weights.pt --outtype q8_0 --head-dtype f16 \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0-f16h.gguf
```

`--width` / `--height` override the input geometry recorded in the metadata
(positive multiples of 16, the same contract as the Python `load_model`). The
weights are geometry-independent and the graph derives every shape from these
keys, so the other benchmark protocol geometries are conversions, not engine
changes: 512x384 (Oxford / CroCoDL), 512x320 (EuRoC), 512x272 (Princeton365).

```bash
python cpp_ggml/scripts/convert_lingbot2.py \
    checkpoints/base-streaming/model_weights.pt --width 512 --height 384 \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16-512x384.gguf
# gate 1 unchanged, then the 16-frame parity gate at that geometry:
python cpp_ggml/scripts/compare_parity.py IMAGE_FOLDER \
    --gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16-512x384.gguf \
    --width 512 --height 384 --self-noise --work /tmp/lingbot-map2-parity-512x384
```

The upstream `model_weights.pt` is entirely **F32** and the Python engine
multiplies BF16-rounded backbone weights under autocast, so `bf16` (named
`mirror` before 2026-11-30) is the
accuracy reference, `f32` the lossless copy and `f16` the v1 deployment class.
There is no `q8_k`: ggml v1.1.1 ships no CUDA weight kernel for Q8_K (it is only
the activation type of the K-quants), so the "q8" format is Q8_0. The K-quants
need a built `libggml-cpu.so` (`--libggml`, default: the first
`cpp_ggml/build*/ggml/src/`). Sizes, accuracy and speed of every format are in
[`models/MODEL_CARD.md`](models/MODEL_CARD.md) and [`benchmarks/`](benchmarks/).

`verify_gguf.py` re-reads the GGUF and compares every tensor with the
checkpoint (bit for bit for BF16 / F16 / F32 values after the same rounding,
relative RMS after dequantization for q-types), so a conversion is never
trusted without it.

## Run the CLI

```
lingbot-map2-cli MODEL.gguf IMAGE_FLOAT32.bin BACKEND H W OUT.bin FRAMES [stream-dir] [viz-dir]
lingbot-map2-cli MODEL.gguf BACKEND --pipe                  frame by frame over stdin / stdout
  --kv-dtype bf16|f16|f32     paged K/V pool storage (default bf16, the Python engine's dtype)
  --keyframe-interval N       commit only every N-th streaming frame (transient steps in between)
  --num-keyframes K           commit exactly K frames (demo.py's default keyframe policy)
  --threads N / --tf32       CPU threads / allow cuBLAS TF32 for the F32 heads
  --dump-dir DIR --dump-at N  write selected F32 intermediates of stream frame N
```

`BACKEND` is `CUDA0`, `Vulkan0` or `CPU`. `IMAGE_FLOAT32.bin` is `[FRAMES, 3,
H, W]` float32 RGB in [0, 1] at the checkpoint geometry (`pack_images.py`
applies the official `cover_resize`). The 8-frame prefix is always persistent;
afterwards `--keyframe-interval N` commits frames with `(f - 8) % N == 0`,
which is exactly the Python `uniform_keyframe_ids(prefix=8, interval=N)`
policy. `--num-keyframes K` (exclusive with `--keyframe-interval`) is the
Python `exact_keyframe_ids`: the 8-frame prefix plus K - 8 evenly spaced frames
through the final one, the default policy of `demo.py` (`K = 320`). Without
either flag every frame is persistent. Both policies were checked against the
`--pipe` mode driven frame by frame with the Python keyframe ids: bit-identical
outputs on 64 frames (CUDA0 and Vulkan0). Transient steps never touch the pool
or the camera banks (rollback semantics of `Stream.online(persistent=False)`).

Outputs (all little-endian):

| file | magic | layout |
| --- | --- | --- |
| `OUT.bin` | `LBO1` | `n_pose n_depth`, then `pose_enc [F, 9]`, `depth [F, H, W]` |
| `OUT.bin.post` | `LBP2` | `n_c2w n_k n_conf`, then `c2w [F, 4, 4]`, `intrinsics [F, (fx, fy, cx, cy)]`, `depth_conf [F, H, W]` |
| `stream-dir/frame_XXXX.bin` | `LBF3` | `index H W`, `pose_enc[9]`, `depth [H, W]`, `depth_conf [H, W]`, `c2w [4, 4]`, `intrinsics[4]` |

stdout prints `FRAME i/n` after each frame is flushed to `stream-dir` (so a
live viewer can pick it up) and a final `RESULT` line.

### Frame-by-frame pipe (`--pipe`)

`MODEL.gguf BACKEND --pipe` keeps one stream open and serves one frame per
request, the equivalent of `Stream.online`:

- stdin: `uint32 'LBIQ'` + `uint32 persistent` + `3*H*W` float32 CHW; `uint32
  'LBRS'` resets the stream (K/V pool and camera banks cleared) and is answered
  with `n = 0` like any request: the driver must consume that ack, or the next
  stream reads it as its first response and every later answer is off by one.
- stdout: one line `READY w= h= scale= window= iters= max_frames= weight= ggml=`,
  then per request `uint32 n` followed by `n` records of `uint32 frame, h, w` and
  float32 `pose_enc[9], c2w[16], intrinsics[4], depth[h*w], depth_conf[h*w]`.

`n` follows the Python state machine: `0` for the first `scale_frames - 1`
frames, `scale_frames` for the last prefix frame, `1` afterwards. Predictions
are bit-identical to the blob CLI above (verified on the q8_0 model, 286
frames of `courthouse`).

## GUI and Python bridge

`ggml_demo.py` (repository root) drives the CLI on an image folder, renders a
live viser preview while frames stream in, then hands the prediction to the
official `lingbot_map2.vis.PointCloudViewer`. It uses the official
`cover_resize`, `image_paths` and `demo.select_demo_keyframes` (the keyframe
policy of `demo.py`: the exact 320-frame budget by default, `--num-keyframes` /
`--keyframe-interval` to override) and needs no PyTorch. The CLI's float32 input
is streamed to disk frame by frame, so the Python side only keeps the uint8
display frames in memory. `--images` / `--image_folder`, `--image-list`,
`--frames`, `--max-frames`, `--camera-size` and `--predictions` follow
`demo.py`. The memory options of the new upstream `demo.py` (`--low-vram`
KV offload to host memory) have no ggml counterpart yet: the CLI keeps the
whole K/V pool on the device. The geometry comes from the GGUF metadata, the
contract the engine enforces: `--config` only cross-checks it against the
checkpoint JSON and `--width` / `--height` assert it (a different geometry is
another GGUF, see "Convert the checkpoint"). Without `--model` the bf16 GGUF is
converted from the published Hub weights on first use, the way `demo.py` /
`infer.py` fetch them by default.
`run_gui.sh --engine ggml|pytorch|auto` is the one-command entry for either
engine. See the root README.

## `infer.py` on the GGML engine (`ggml_infer.py`)

`ggml_infer.py` (repository root) is the offline counterpart of the official
`infer.py`, driving the CLI through `--pipe`:

```bash
python ggml_infer.py --images example/courthouse --output outputs/ggml_run \
    [--gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0.gguf] [--backend CUDA0]
python demo.py --predictions outputs/ggml_run            # official viewer, no model load
```

`--gguf` defaults to the bf16 conversion, which is converted from the published
Hub weights when it is missing (the `infer.py` default of loading the Hub
release); `--config` requires `--gguf` and is only recorded in the manifest.

It writes the same artefacts as `infer.py` (one NPZ per prediction group with
`poses_c2w`, `intrinsics`, `pose_enc`, `depth`, `depth_conf`, `raw_indices`,
plus `manifest.json` / `progress.json`), so `demo.py --predictions` and every
tool that reads an `infer.py` run consume it unchanged. The manifest also records
the ggml release, GGUF SHA-256, weight type, backend and K/V dtype. The same
module exposes `load_model(...)` returning a `GGMLModel` whose
`create_stream().online(frame, persistent=)` accepts a path, a uint8 HWC array
or a float32 CHW tensor and returns the prediction dict of
`decode_predictions` (`poses_c2w`, `pose_enc`, `depth`, `depth_conf` and
`intrinsics` as [N, 3, 3] matrices). Verified: 286 frames of `courthouse`,
`status: complete`, 279 NPZ chunks, `demo.load_saved_predictions` loads it.
`benchmark/run_ggml.py` shares the stream, so its `intrinsics.npy` is [N, 3, 3]
and `benchmark/evaluate.py` (which inverts it for the dense protocol) runs
unchanged. PyTorch is not required (numpy, Pillow, cv2).

## Benchmarks

`scripts/run_benchmarks.py` measures every GGUF in `models/gguf/` and the
upstream PyTorch engine on the identical stream (64 frames, 512x288, one
warm-up + one measured stream) and writes CSV, Markdown and a PNG plot to
`benchmarks/`; `compare_parity.py` supplies the accuracy per weight format.

```bash
python cpp_ggml/scripts/run_benchmarks.py --image_folder example/courthouse --frames 64 \
    --pytorch-checkpoint checkpoints/base-streaming/model_weights.pt       # CUDA0 + PyTorch
python cpp_ggml/scripts/run_benchmarks.py --build cpp_ggml/build-vulkan --backends Vulkan0 \
    --name inference_speed_vulkan --extra-csv cpp_ggml/benchmarks/inference_speed.csv  # add Vulkan
python cpp_ggml/scripts/plot_accuracy.py --parity cpp_ggml/benchmarks/parity_weights.md --label "ggml CUDA0" \
    --parity cpp_ggml/benchmarks/parity_vulkan.md --label "ggml Vulkan0" \
    --self-noise cpp_ggml/benchmarks/parity_weights.md
```

RTX 4090, headline re-measured on 2026-11-30 with the CUDA-graphs engine
(same stream, two passes, lowest stream median kept per row; Vulkan0 with the
attention split, the LayerNorm fusion and both 64x64 GEMM tiles; the q4_k
Vulkan cell is the 11-28 value, its GGUF is no longer kept). This window
carried desktop GPU load (Xorg/Chrome, util 30-36%): every engine inflated
by roughly 2-4 ms against a quiet host (the single-format quiet-host bench
below reads 41.0 for CUDA bf16) — the columns are meant to be compared
within the table, not against other sessions. Full columns in
[`benchmarks/README.md`](benchmarks/README.md):

| weights | model MB | CUDA0 ms/frame | Vulkan0 ms/frame | CUDA / Vulkan device peak MB |
| --- | ---: | ---: | ---: | --- |
| bf16 | 2683 | 43.5 | 50.8 | 12037 / 11286 |
| f16 | 2209 | 50.8 | 51.0 | 12775 / 11750 |
| f32 | 4413 | 66.2 | 56.2 | 13871 / 13146 |
| q8_0 | 1875 | 54.0 | 53.4 | 11678 / 10398 |
| q6_k | 1666 | 54.9 | 56.1 | 11450 / 10172 |
| q8_0-f16h | 1399 | 51.7 | 52.3 | 11354 / 9991 |
| q4_k | 1443 | 47.6 | 67.2 (11-28) | 9267 / 9254 (11-28, FAIL) |
| PyTorch eager | 4413 | 50.6 | -- | 13811 |
| PyTorch `torch.compile` | 4413 | 41.6 | -- | 12498 |

2026-12-01: after the element-wise ADD/MUL chain fusion (bit-exact, see
"The CUDA element-wise chain fusion" below) the CUDA0 rows were re-measured
in a desktop-session window (GPU util ~11 %): bf16 41.5, f16 48.0, q8_0 51.4,
q6_k 52.2, q8_0-f16h 49.5 ms/frame; PyTorch eager 49.4 and `torch.compile`
40.6 in the same window (`benchmarks/inference_speed.*`). The Vulkan column
and the f32 / q4_k cells keep the values of the table's window.

![speed and memory](benchmarks/inference_speed.png)

![accuracy per weight format](benchmarks/accuracy_weights.png)

The two PyTorch rows are the official upstream `GCRStream` on the same frames
(`scripts/benchmark_pytorch.py`, bf16 autocast, with and without `--compile`);
eager is also the accuracy reference, so its depth column in `benchmarks/` is
the engine itself.

Against the official engine: the CUDA backend runs the bf16 model 14 % faster
than eager PyTorch (43.5 vs 50.6 ms/frame in the same loaded window; a quiet
host reads 41.0 for the engine); against `torch.compile` (41.6) it is ~4.5 %
slower in that window and reaches the same number on a quiet host (41.0).
Every ggml format except f32 needs
less device memory than either PyTorch row (q8_0-f16h: 11354 vs 12498 MB).
The Vulkan backend with all five Vulkan fusions is at eager level (50.8 vs 50.6 ms/frame
for bf16 in the same window, down from 66.9 before
the attention split, 4-7 ms less with the LayerNorm fusion, 2.6-3.5 ms with
the BF16 GEMM tile, 3.6-3.7 ms with the quantized one for q8_0 / q6_k and
~1 ms with the element-wise chain fusion, whose paired A/B postdates the
headline rows).
The weight format is not a speed
knob on either backend (within 3.5 ms on CUDA, 6.5 ms on Vulkan; f32 is
bandwidth-bound on CUDA); quantization buys memory.

### F16 heads and PyTorch, same session (2026-11-29)

The F32 heads were 1073 MB of device memory next to the 802 MB quantized
backbone of `q8_0`, and their GEMV read that block on every step. With
`--head-dtype f16` the weights of the `q8_0` model go from 1875 to 1399 MB.
Interleaved A/B, five rounds per arm, one 64-frame stream per run, engine of
2026-11-29; the first pair on a quiet host, the second next to a running job:

| weights | CUDA0 ms/frame | Vulkan0 ms/frame | CUDA / Vulkan device peak MB |
| --- | ---: | ---: | ---: |
| q8_0, F32 heads | 43.75 | 57.47 | 9939 / 9938 |
| q8_0, F16 heads | 41.87 | 54.82 | 9595 / 9549 |
| q8_0, F32 -> F16 heads, loaded host | 52.08 -> 49.35 | 67.80 -> 64.19 | 9714 -> 9392 / 9726 -> 9329 |
| q8_0, F16 heads, multi-architecture binary | 49.27 (loaded host) | -- | 9398 |

The Vulkan column predates the LayerNorm fusion below.
-1.9 ms on CUDA, -2.65 ms on Vulkan, -345 / -389 MB. The camera-head GEMV
went from 76 x 59.9 us to 76 x 31.2 us per step (nsys). Accuracy: ggml with F16
heads against ggml with F32 heads, 286 frames of `courthouse`, rotation RMSE
0.042-0.054 deg and position RMSE 0.0011-0.0014 over the stream, depth REL
0.53-0.72 %, i.e. below the distance between the `q8_0` and `bf16` weights
on the same engine (rotation 0.074-0.106 deg); against PyTorch the F16-head
model is not further away than the F32-head one (rotation RMSE 0.121-0.128 deg
on CUDA and 0.127-0.135 deg on Vulkan, against 0.139-0.140 deg for the F32
heads). It passes the 16-frame gate on CUDA and Vulkan. The Vulkan figures of
this section are from the build without the LayerNorm fusion; with it the
F16-head model reads 0.128-0.158 deg on Vulkan over the same 286 frames
("The Vulkan LayerNorm fusion").

PyTorch and ggml interleaved on the same 64 frames, quiet host, three rounds
each (median / min / max of the three), then `torch.compile`, whose start-up
takes minutes and which therefore cannot be interleaved:

| engine | stream ms/frame | device peak MB |
| --- | --- | ---: |
| PyTorch eager | 49.5 (three times within 0.01) | 13211-13333 |
| PyTorch `torch.compile` | 47.5 / 48.3 | 12037 / 12260 |
| ggml CUDA0, q8_0 + F16 heads | 41.8 / 41.5 / 43.5 (49.3-49.4 later) | 9439-9969 |
| ggml CUDA0, q8_0 | 43.9 / 43.5 / 51.1 | 9793-10013 |
| ggml CUDA0, bf16 | 45.0 / 43.3 / 52.1 | 10672-10864 |

On a quiet host ggml with F16 heads needs about 15 % less time than eager
PyTorch and 12-13 % less than `torch.compile`, with 2.5-3.8 GB less device
memory. In the third round the host was loaded again: ggml went up to
43.5-52.1 ms while PyTorch eager stayed at 49.5 ms. The ggml step is enqueued
by the CPU thread, so it is no faster than eager on a loaded or a slow host;
that, not the GPU, is the remaining speed limit ("Not implemented").

Where the time goes (bf16; `LINGBOT_PROFILE=1`, nsys, `GGML_VK_PERF_LOGGER=1`).
The K/V grows with every committed frame (`visible_rows`), so a 64-frame stream
runs steps from 34 ms at frame 9 to 48 ms at frame 63 and `stream_median` is the
middle of that rising series.

- CUDA: 5096 graph nodes, 3221 kernels per streaming step for bf16, about
  3800 for q8_0. The CPU thread needs about as long to enqueue the step as the
  GPU to run it (`enqueue` 36-51 ms, `wait` 0.2 ms), so the latency followed
  the host load: 43-53 ms for bf16 across sessions on this host, 51-54 ms
  with a 17-core job next to it, while `torch.compile` replays CUDA graphs
  and stayed at 44-49 ms regardless. The GPU is busy 37-49 ms of a 43-52 ms
  step (nsys, rising with the K/V) and idles about 8 ms per step while the CPU
  enqueues — which is what the step-invariant cgraph of the "CUDA graphs"
  section now replays: the engine sits at the GPU floor (41.0 ms quiet-host
  bench) and no longer tracks the host load. Mean GPU time per op
  over the streaming steps of one 64-frame stream (`q8_0` + F16 heads, nsys):
  the exact attention 12.1 ms (24 launches, 28-30 %), cuBLAS GEMMs 8.0 ms,
  about 1145 tiny element-wise add / mul kernels 4.6 ms (bias adds, residual
  adds, LayerScale, RoPE), 282 fused LayerNorm kernels 2.4 ms, casts 2.7 ms,
  copies 1.6 ms, the patch conv 2.1 ms, the camera-head GEMV 2.4 ms (4.6 ms
  with F32 heads), for q8_0 its 288 dequantize kernels 1.9 ms, the frame and
  head attention 1.5 ms, concat 1.5 ms. ggml's CUDA backend already fuses each
  LayerNorm with its weight and bias into one kernel; the element-wise kernels
  are the largest block that is still one launch per operation (the bias
  fusion below takes ~250 of the add launches per step into the GEMM
  epilogue, and the element-wise chain fusion takes a further 652 launches
  into 324 `k_bin_bcast_chain` kernels, leaving 211 plain bin_bcast/step).
  GPU time at frame 63 (K = 37120 rows): the exact attention 24 x 0.71 ms (124
  TFLOPS; cuBLAS bf16 GEMM on the same shapes reaches 119), cuBLAS GEMMs ~9
  ms, the F32 camera-head GEMV 3.8 ms (DRAM-bound), ~1150 small element-wise
  kernels 3.7 ms, norms 1.9 ms,
  the patch conv 2 ms, casts and copies ~3 ms, everything else below 1.5 ms.
- Vulkan: ~2850 dispatches per step. At frame 11 (K = 5229) the GPU time is
  47 ms: bf16 GEMMs 14 ms, flash-attention 7.7 ms, 941 ADD / 754 MUL /
  286 NORM dispatches at 5-15 us each (14 ms together, before the LayerNorm
  fusion), F32 GEMV 3.9, conv 3.2,
  copies ~3; before the attention split the attention alone was 21 ms by
  frame 39 (24 x 0.86 ms, ~62 TFLOPS). Until that fusion ggml-vulkan fused
  RMS_NORM+MUL but not NORM+MUL+ADD and reduced `norm.comp` through shared
  memory; `GGML_VK_MAX_NODES_PER_SUBMIT` makes no measurable difference.
  The element-wise chain fusion takes a further 324 ADD/MUL chains per step
  into one dispatch each. The stream-K env switches
  (`GGML_VK_FORCE_STREAM_K` / `GGML_VK_DISABLE_STREAM_K`) read no measurable
  difference on this workload (three interleaved rounds each, bf16 stream
  median: default 49.6, force 49.5, disable 49.2 ms).

The Vulkan attention split. Every streaming step re-attends 581 query rows to
the whole visible K/V pool, so the launch has 10 x 16 = 160 workgroups for
128 shader cores: ggml's split-K heuristic aims at 2 workgroups per core and
rounds to 1 here, and at that occupancy the coopmat2 workgroups are latency
bound (55-90 TFLOPS/s). Splitting the K/V range 4 ways (640 workgroups, ~5
per core) brings the same op to 95-125 TFLOPS/s at every step of the stream
(24 x 1.61 -> 0.72 ms at frame 63, 0.37 -> 0.14 ms at frame 8); interleaved
A/B, 10 runs per arm: stream median 66.5 -> 58.7 ms, p90 79.2 -> 67.0, max
81.7 -> 68.2. Tile sizes (block rows 32-256), the coopmat1 path and split
factors below 3 change nothing or regress; the short per-frame attention
(581 K/V rows) loses from a split, hence the rule's K/V floor of 4096 rows.
The rule is gated to NVIDIA + coopmat2. All seven kernel changes of this
section live in one squashed commit on the submodule branch `lingbot-v1.1.1`
(developed as seven per-feature commits, squashed 2026-12-03 with the tree
unchanged). After a ggml bump, cherry-pick that commit or re-apply the single
exported diff onto the pristine tree: `git -C cpp_ggml/third_party/ggml apply
../patches/ggml-lingbot-v1.1.1.patch`. It changes the K/V summation order: the 16-frame gate
is unchanged within noise, the 96-frame digits below no longer match CUDA0
digit for digit.

The Vulkan LayerNorm fusion. Before it ggml-vulkan fused RMS_NORM+MUL but
left every LayerNorm as three dispatches: `NORM` (one 512-thread workgroup
per row, reduced through shared memory, 17-23 us), `MUL` by the weight and
`ADD` of the bias (5-7 us each), 282 times per step.
The NORM_MUL_ADD fusion adds the pattern
`NORM -> MUL -> ADD` to the backend's fusion decision and one new shader
(`norm_mul_add.comp`): one 512-thread workgroup per row with a subgroup
reduction where the device has one, and short rows packed, 8 rows of 64 per
workgroup (the old kernel ran 512 threads on a 64-element row, 7 of every 8
lanes idle). It takes F32 tensors whose rows are contiguous, one weight and
one bias element per column, aligned; anything else keeps the old path. 282
of the 286 LayerNorms of a step are fused, the other 4 are followed by a
`VIEW` before their bias add. The fused kernel runs 6.5-9 us and the step
loses 572 dispatches. Interleaved A/B, one binary, the off arm selected by
`GGML_VK_DISABLE_NORM_MUL_ADD_FUSION=1` (64 frames, stream median): on a GPU
shared with another job 71.1 -> 64.1 ms for `q8_0` with F16 heads, 70.1 ->
63.1 for `bf16` and 73.5 -> 67.3 for `q8_0` (5 rounds, -6.2 to -7.0 ms
paired); in a later session with bursts of load from another process 3-6 ms
per paired round. The gain is 4-7 ms per step and grows with the host load.
Accuracy: the 16-frame gate passes on Vulkan for every format kept on disk.
On 286 frames the fused and the unfused Vulkan run of the same weights differ
by 0.032 deg rotation RMSE and 0.40 % depth, less than the unfused Vulkan
run differs from CUDA0 (0.055 deg, 0.83 %): the model amplifies any change
of the summation order to that size. Against PyTorch the rotation RMSE of
`q8_0` + F16 heads on Vulkan went from 0.132 to 0.146 deg over the stream
(CUDA 0.126), every verdict is unchanged and the final position of each
format ends within 0.01 % of the path. The speed rows above and in
`benchmarks/` were measured without the fusion and are kept as they are: no
quiet window was free to re-measure them with it.

The Vulkan GEMM tile. With the fusion in, the BF16 weight GEMMs of a stream
step are the largest Vulkan-only cost: `GGML_VK_PERF_LOGGER=1` counts 72
calls each of 1024x581x1024, 1024x581x4096, 3072x581x1024 and
4096x581x1024 (M x N x K, N = 581 tokens), about 16 ms of the serialized
step. ggml-vulkan chooses between a 64x64 tile (s), 128x128 (m) and 128x256
(l) by two crossovers and takes m for the first three shapes and l for the
last; m gives 1024x581x1024 8 x 5 = 40 workgroups for 128 shader cores, l
gives 4096x581x1024 96. The mm xs tile adds one tile
to the coopmat2 F16/BF16 matmul pipelines: 64x64 with 256 threads and BK 64
(s is 64x64 with 128 threads), index 3 after s/m/l, returned for m > 64 and
n > 64 unless K >= 2048 and split-K already balances the m grid
(1024x581x4096 keeps m + 3-way split-K: 67.6 us against 77.6 for the new
tile). The narrow tiles stay at the end of the list and `matmul_id` keeps the
old three, so its pipeline index never meets the new tile.
`GGML_VK_DISABLE_MM_XS_TILE=1` leaves the tile out of the pipelines and the
selection falls back to s/m/l. Per call (perf logger, quiet GPU, median of
15 stream steps): 1024x581x1024 39.0 -> 19.6 us, 4096x581x1024 79.0 ->
46.3, 3072x581x1024 40.6 -> 37.4; the prefix GEMMs (N = 4648) keep m/l.
Interleaved A/B, one binary (64 frames, stream median): on a quiet GPU
52.8 -> 50.2 ms for `bf16` (+4.9 %, five paired rounds +0.5 to +4.4 ms),
54.1 -> 54.3 for `q8_0` + F16 heads and 55.9 -> 56.1 for `q8_0`, inside
noise: their weights run through the quantized matmul pipelines, which the
patch does not touch. With another job on the GPU 56.9 -> 53.4 (+6.1 %).
Accuracy: the 16-frame gate of every format on disk (bf16, f16, f32,
`q8_0` + F16 heads, `q8_0`, `q6_k`) and the 96-frame gate of `bf16` and
`q8_0` + F16 heads (keyframe intervals 1 and 3) pass, every printed digit
identical to the run before the patch (the K loop does not depend on the
tile). The quantized matmul pipelines that `q8_0` runs through get the same
tile in the next section.

The Vulkan quantized GEMM tile. `q8_0` / `q6_k` weights run through the
quantized coopmat2 pipelines (`tc_mmq` / `tc_mmq_k`), which the BF16 tile
above does not touch: their 128x128 m tile cuts 1024x581 into 40 workgroups
on 128 shader cores, the same under-occupancy the attention split fixed.
The mmq xs tile extends the 64x64 xs tile to those
pipelines (160 workgroups for the same shape). Interleaved A/B through one
binary (64 frames, stream median, `GGML_VK_DISABLE_MMQ_XS_TILE=1` selects
the off arm, `GGML_VK_DISABLE_MM_XS_TILE=1` disables both tiles): `q8_0`
56.98 -> 53.37 ms (-3.6, 5 pairs), `q6_k` 58.77 -> 55.12 (-3.7, 3 pairs),
`bf16` unchanged. The 16-frame gate of every quantized format passes with
every digit unchanged (the K loop does not depend on the tile). The headline
Vulkan rows include both tiles: 50.8 ms for `bf16`, 53.4 for `q8_0`.

The Vulkan element-wise chain fusion.
The Vulkan chain fusion ports the CUDA
chain fusion (below) to the Vulkan backend's fusion framework: the same
`ADD -> MUL -> ADD` and `MUL -> ADD` patterns on F32 broadcast operands, one
`bin_bcast_chain.comp` dispatch per chain (512 threads, one element per
thread, a spec constant selects the 3- or 4-operand form). Every intermediate
is declared `precise` (SPIR-V NoContraction, the GLSL equivalent of
`__fadd_rn` / `__fmul_rn`), so the output is **bit-identical** to the unfused
ADD / MUL sequence: on both bf16 and q8_0-f16h the 16-frame CLI output and
all per-frame stream files match the `GGML_VK_DISABLE_BIN_BCAST_CHAIN=1` arm
byte for byte, and the Vulkan0 parity gate keeps every digit of
`benchmarks/parity_vulkan.md`. The constraints mirror the CUDA ones:
contiguous F32 dst, F32 operands broadcastable to dst, aligned subbuffer
offsets, exact in-place aliasing allowed (the framework's elementwise
overlap check). `GGML_VK_PERF_LOGGER=1` counts 324 fusions per streaming
step (148 `ADD_MUL_ADD` + 176 `MUL_ADD`; the prefix batch 180 + 144) — the
same chain count as CUDA, but Vulkan has no bias epilogue, so 148 of the
3-op chains fire whole where CUDA fires only 4. Interleaved A/B, one binary,
`GGML_VK_DISABLE_BIN_BCAST_CHAIN=1` as the off arm, six paired rounds after
a discarded warm-up (desktop session resident): bf16 stream median -1.16 ms
(5/6 pairs negative, mean -1.33, p90 -1.43), q8_0-f16h -0.92 ms (6/6 pairs
negative); a first three-round pass without warm-up was drift-dominated and
is not readable. The gain is ~1-2 % of the step: with the LayerNorm fusion
in, the Vulkan step is GEMM-bound, not dispatch-bound. The headline Vulkan
rows predate the patch and are kept as they are (no quiet window, and the
f32 GGUF is no longer on disk); the paired difference is annotated here
instead of mixing windows. One shader pitfall is baked into a comment: the
`multi_add`-style 256 threads x 2 unrolled iterations dropped half of the
second-iteration writes on NVIDIA when the intermediates are `precise`
(only n/2+256 elements landed); 512 threads x 1 iteration is the fix, do
not "optimize" it back.

The CUDA bias epilogue. Of the ~680 F32 add launches of a bf16 streaming
step, ~250 are broadcast bias adds right after a cuBLAS GEMM (the linear
layers): `cublasGemmEx` has no epilogue, and ggml's fusion dispatcher only
wired `x_bias` into the GEMV kernels and required a same-shape bias.
The cublasLt bias fusion adds a cublasLt path with
`CUBLASLT_EPILOGUE_BIAS` for the single-matrix F32-output case (BF16/F32
compute, NVIDIA Ampere+): plans (descriptors + heuristic algo) are cached
per shape, the bias pointer is set per call, and the dispatcher accepts a
contiguous F32 `[m,1,1,1]` bias only when the matmul would route to cuBLAS
anyway (mmvf / mmf / mmvq / mmq shapes keep their kernels) and its N is
mid-range (`64 <= N <= 2048`, the streaming N = 581 here; the tiny-N
camera-head GEMMs and the large-N one-shot prefix batch keep the plain
GEMM). Quantized MMQ
and the F16-output path keep the separate add.
`GGML_CUDA_DISABLE_MM_BIAS_FUSION=1` is the off arm. On a 64-frame bf16
run: add launches 38380 -> 22148 (-254/step), total kernels 184448 ->
168792. The GPU busy time only drops ~0.45 ms/step (the epilogue GEMMs are
slightly slower than the plain ones); the win is on the launch-bound CPU
side: interleaved `LINGBOT_PROFILE` enqueue A/B on a quiet window, 4 pairs,
median 45.00 -> 43.75 ms (-1.25 ms/step). The 16-frame gate passed on every
format on that build (bf16 stream depth REL 0.0151 against 0.0116
self-noise; q8_0 / q6_k keep their digits — quantized MMQ does not take the
fusion); the current CUDA-graphs build re-passes every format with its own
digits in `benchmarks/parity_weights.md`. The headline CUDA `bf16` / `f32`
rows predate the
fusion; its paired difference is annotated there instead of mixing windows.

The CUDA element-wise chain fusion. After the bias epilogue, the remaining
one-launch-per-op block is the element-wise add / mul chain of every
transformer block: LayerScale `MUL` + residual `ADD`, and the RoPE combine
`MUL` + `ADD`. The CUDA chain fusion
fuses adjacent F32 `ADD -> MUL -> ADD` (bias + LayerScale + residual) and
`MUL -> ADD` into one `k_bin_bcast_chain` launch (one thread per element,
broadcast operands indexed with fastdiv). Every intermediate is rounded with
`__fadd_rn` / `__fmul_rn` — no FMA contraction — so the output is
**bit-identical** to the unfused sequence (verified on the full 64-frame
blob: fused == unfused == `GGML_CUDA_DISABLE_CHAIN_FUSION=1`, byte for byte).
The fusion memory check had to allow *exact* in-place aliasing (same data,
shape and layout) between a non-elided operand and dst: gallocr reuses the
matmul output buffer for the chain tail, and the shared
`ggml_cuda_check_fusion_memory_ranges` rejected every match until then.
Per streaming step (nsys, 64-frame bf16 run): 324 fusions (320 `MUL -> ADD`
+ 4 `ADD -> MUL -> ADD`; the bias epilogue already eats the bias add of most
3-op chains), plain `k_bin_bcast` 863 -> 211 launches, GPU time -0.67 ms.
Interleaved A/B, one binary, `GGML_CUDA_DISABLE_CHAIN_FUSION=1` as the off
arm, 5 paired rounds on a GPU shared with a desktop session: ~42.0 -> 41.47 ms
stream median (~0.55 ms/step, ~1.3 %). The 16-frame gate passes for bf16
(stream depth REL 0.0198, unchanged digits) and q8_0-f16h. The Vulkan port
of the same fusion is "The Vulkan element-wise chain fusion" above.

The engine also feeds the official benchmark
(`benchmark/run_ggml.py`, `benchmark/configs/methods/lingbot_map2_ggml.yaml`):
`prepare.py` -> `run_ggml.py` -> `evaluate.py` on every dataset.

## Precision contract

The contract with the Python engine (`demo.run_online_inference`, BF16
autocast backbone + FlashInfer paged attention, FP32 heads) is **statistical**:
the two engines share weights and graph but not kernels, so the ggml deviation
must sit inside the Python engine's own kernel-numerics noise band.

What the graph reproduces exactly:

- ImageNet normalisation, `patch_embed` conv (k16 s16), DINOv3 24 blocks with
  patch-only 2D RoPE, storage tokens, masked K bias (multiplied at load),
  LayerScale 1e-5, final LN -> patch tokens; camera / register tokens from the
  `[first-frame | stream-frame]` table (`start == 0` takes row 0).
- 24 frame blocks (2D RoPE, identity on specials) then 24 global blocks with 3D
  RoPE (fhw 20 / 22 / 22, host `double` phases) and a paged K/V pool
  `[scale pages | window pages | specials]`, F16 additive mask, `ggml_flash_attn_ext`.
- The F32 heads outside autocast: camera head (4 iterations x 4 blocks,
  AdaLN eps 1e-6, per-iteration banks over `[committed | current]` frames) and
  DPT depth head (bilinear `align_corners`, `exp` / `1 + exp`).
- `decode_predictions`: native c2w, `fx = (W / 2) / tan(fov_w / 2)`.

Numerics that differ by construction (bf16 GEMM accumulation order, ggml
flash-attention vs FlashInfer FA2, F16 mask) are the source of the deviation
measured below. `--kv-dtype` only changes the pool storage; bf16 mirrors the
Python cache.

**Attention accumulation.** The flash-attention MMA kernel of ggml-cuda
accumulates `P * V` in F16; over a long K/V this shrinks every layer's output
by 1-2 % and drifts the pose over 96 frames. On CUDA every global-block
attention therefore runs on the engine's own kernel (`src/exact_attn.cu`:
tensor-core `mma.sync...f32.f16.f16.f32`, F32 accumulators for both `Q K^T`
and `P * V`, F32 online softmax, F16 K/V, F32 or BF16 query). A backend wrapper
computes the nodes named `exact_attn` on a private stream ordered against the
ggml stream with events and forwards every other node to ggml unchanged; shapes
the kernel does not support fall back to ggml. `LINGBOT_EXACT_ATTN=0` disables
the wrapper (A/B switch). Vulkan runs `ggml_flash_attn_ext` with its F32
accumulation and asks F32 GEMM accumulation (`ggml_prec_set_acc`) because its
F16 accumulation differs from autocast; CUDA and CPU accumulate F32 by default.

## Validation

```bash
python cpp_ggml/scripts/compare_parity.py IMAGE_FOLDER --self-noise --save
```

The reference weights are the local release by default; `--hub` runs the Python
reference on the published Hub Safetensors (and converts the GGUF side when the
default one is missing), so the gate runs on a machine without the `.pt`.

Both engines consume the same float32 blob; the Python reference is
`demo.run_online_inference`. `--self-noise` re-runs the Python reference under a
benign numerics perturbation (full-precision BF16 GEMM accumulation instead of
cuBLAS' reduced-precision one) to measure the model's own sensitivity to kernel
numerics -- the Python kernels are deterministic, so running them twice is
always zero. The budgets are `factor x noise` with a floor
(`scripts/compare_parity.py::METRICS`). On Vulkan0 the gate must run with
`--self-noise`: the bf16 stream depth REL (0.02044) sits above the 0.02
floor, and only the noise-scaled budget accepts it — the historical PASS
digits of `benchmarks/parity_vulkan.md` were measured that way.

Measured on `courthouse` (16 frames, RTX 4090, bf16 GGUF, bf16 cache),
engine build of 2026-11-30 evening (the CUDA-graphs engine: step-invariant
streaming cgraph with `ggml_set_rows` writes, bucket-aligned masked attention
and the fused K/V pool gather/scatter, plus the per-step bank mask,
F32-accumulating CUDA attention, the MUL_MAT + bias cublasLt epilogue
fusion and the element-wise ADD/MUL chain fusion):

| group | pos RMSE | rot RMSE | fov | depth REL | conf MAD |
| --- | ---: | ---: | ---: | ---: | ---: |
| ggml vs python, prefix | 0.00047 | 0.024 deg | 0.0015 | 0.0063 | 0.08 |
| ggml vs python, stream | 0.00184 | 0.071 deg | 0.0011 | 0.0198 | 0.47 |
| python vs python (kernel-numerics noise), prefix | 0.00041 | 0.026 deg | 0.0021 | 0.0054 | 0.08 |
| python vs python (kernel-numerics noise), stream | 0.00063 | 0.033 deg | 0.0016 | 0.0116 | 0.06 |

The prefix row is digit-identical to the pre-graphs build; the streaming row
moves with the replayed kernel sequence (rot 0.028 -> 0.071 deg, depth
0.0151 -> 0.0198) and stays inside every budget. Every weight format was
re-gated on this build on CUDA0 and Vulkan0: `benchmarks/README.md`.

Per weight format (q8_0 / q6_k PASS, q4_k FAIL): `benchmarks/README.md`.

Positions are sub-centimetre and rotations are hundredths of a degree on the
streaming frames. The streaming depth deviation (1.6 % relative) is the
model's intrinsic sensitivity: the Python engine alone moves 1.2 % when only
its GEMM accumulation changes, and the same analysis layer by layer shows
only bf16-level noise through DINO and the frame blocks (per-tensor rel ~1e-3
to 1e-2) that the global blocks and the DPT head amplify for a few chaotic
tokens. conf MAD is the same class of noise.
The `--kv-dtype f32` pool does not change these numbers (0.0152 stream depth).

The earlier build (single-row camera bank mask, see "Backends") measured
0.20 deg prefix rotation; the per-step mask lets CUDA select its GQA-optimised
flash-attention variant for the prefix and every number now sits at the
self-noise level.

Long stream, 96 frames of `courthouse` with the same gate on the streaming
frames (`--frames 96 --keyframe-interval N`), each cell ggml / python
self-noise, CUDA0:

| interval | pos RMSE | rot RMSE | fov | depth REL | conf MAD | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.0037 / 0.0028 | 0.10 deg / 0.095 deg | 0.0027 / 0.0033 | 0.0177 / 0.0135 | 0.058 / 0.050 | PASS |
| 3 | 0.0031 / 0.0039 | 0.091 deg / 0.095 deg | 0.0037 / 0.0028 | 0.0164 / 0.0130 | 0.051 / 0.049 | PASS |

Vulkan0 passes the same gate at interval 1 / 3 with pos RMSE 0.0047 / 0.0045,
rot 0.109 / 0.102 deg, fov 0.0031 / 0.0041, depth REL 0.0179 / 0.0167, conf
MAD 0.063 / 0.055 (engine of 2026-11-29 with both Vulkan patches). Before
the attention split it printed every CUDA0 entry with the same digits; the
split K/V summation and the LayerNorm fusion move the long-stream digits
while keeping them inside the budgets.

Over 96 frames the pose drifts in both engines alike (0.1 deg, 3-4 mm), i.e.
the drift is the model's own kernel-numerics sensitivity and not an engine
error; the ggml deviation stays inside the `factor x noise` budgets above.

## Backends

| backend | status |
| --- | --- |
| `CUDA0` | the accuracy and speed reference; cuBLAS build by default, MMQ build for quantized weights; the closest backend to the official engine (43.5 ms/frame for bf16 vs 50.6 eager / 41.6 `torch.compile` in the same loaded window, 41.0 on a quiet host; `benchmarks/inference_speed.md`; the CUDA-graphs replay closes the enqueue gap) |
| `CPU` | runs every weight format and the pipe; bf16 and q8_0 pass the 16-frame gate on the Python reference (stream pos RMSE 0.0009 / 0.0023, depth REL 0.0154 / 0.0175, `benchmarks/parity_cpu.md`). Debugging only: ~4.5 min for 16 frames on 24 threads |
| `Vulkan0` | builds with `LINGBOT_GGML_VULKAN=ON`; every weight format except q4_k passes the 16-frame gate on the Python reference (`benchmarks/parity_vulkan.md`, bf16 stream pos RMSE 0.0018 / rot 0.092 deg / depth REL 0.0204, engine of 2026-11-30 sharing the fused-pool graph, with all five submodule patches — the element-wise chain fusion is bit-exact and keeps the gate digits) and the 96-frame gate passes on CUDA0; at eager level (50.8 vs 50.6 ms/frame for bf16 in the same loaded window, down from 66.9 before the patches; `benchmarks/inference_speed.md`) |

**The camera bank mask never reaches the CPU backend.** The CPU
flash-attention kernel (`ggml-cpu/ops.cpp`, `..._f16_one_chunk`) indexes the
mask row of every query (`iq1 * mask->nb[1]`) and does not broadcast a
single-row mask the way the CUDA kernels do; with a `[max_frames, 1, 1, 1]`
mask the prefix queries 1..7 read past the mask buffer and the camera head
produced NaN on CPU (q8_0 only by chance, bf16 happened to read finite
garbage). The engine therefore keeps the two paths apart: the CUDA streaming
step reads the whole bank through the persistent F16 `[max_frames, 1]`
`bank_mask` (the CUDA kernels broadcast it, and the exact kernel stages the
same row), while the non-CUDA backends keep the visible-prefix view with no
mask at all. A single-row mask passed to `ggml_flash_attn_ext` is a latent
bug on CPU: never rely on mask broadcasting.

## CUDA graphs

The streaming step is launch-bound (about 3200 kernels per step, CPU enqueue
as long as the GPU time), so the engine keeps the streaming cgraph
step-invariant and lets the CUDA backend capture and replay it
(`LINGBOT_GGML_CUDA_GRAPHS`, ON by default; `GGML_CUDA_DISABLE_GRAPHS=1`
disables replay at runtime). What used to change per step now rides in
tensor contents on fixed addresses:

- K/V pages and the camera-bank row land through `ggml_set_rows` with
  per-step index tensors (`idx_page`, `idx_special`, `idx_bank`), replacing
  the per-slot view copies whose addresses moved every step.
- The pool and camera attention read a bucket-aligned extent cut by two
  persistent F16 additive masks (`pool_mask` as `[bucket, 1]`, `bank_mask`
  as `[max_frames, 1]`), so the graph shape never changes; the exact
  attention kernel learned the same broadcast mask row.
- The fill-up special-token move is one gather/scatter over the fused K/V
  pool (`[64, kv_total, heads*layers]`, `ggml_get_rows` -> `ggml_set_rows`,
  ids `[rows, heads*layers]`) with the offsets in the index contents. Baking
  those offsets into view tensors was the first attempt's parity failure: a
  replayed step shifted the specials with the previous step's offsets and
  corrupted every pose (stream rot 1.19 deg, prefix still perfect).

The engine caches one persistent step cgraph per bucket extent (the extent
coarsens to four tokens per frame, so the graph rebuilds every fourth step
in fill-up and every ~465th in the steady state). Bench stream median
46.5 -> 41.0 ms (24.4 FPS, past the 41.3 ms `torch.compile` floor);
interleaved ON/OFF pairs 41.0 vs 43.4 ms, and the ON arm no longer tracks
host load (8 saturated cores: 41.5 vs 43.2 ms, where the pre-graphs engine
drifted 43.5 -> 51.1). Every parity gate digit is unchanged from the
non-replay engine, which is the point of the step-invariance.

## Diagnostics

- `--dump-dir DIR --dump-at N` writes F32 intermediates of streaming frame `N`
  (`embed`, `frame{i}` / `tokens{i}` for layers 0 / 11 / 23, `pose`) for a
  layer-by-layer comparison with Python forward hooks. Snapshots are copied
  immediately after their producer and flagged as graph outputs so the ggml
  allocator never recycles their memory before readback.
- One gallocr for the prefix batch and the streaming step (`impl::allocator`),
  so the compute buffer is the larger of the two shapes and not their sum; a
  steady-state stream never re-reserves memory. One gallocr per frame count
  (the earlier layout) kept both buffers resident.
- `LINGBOT_PROFILE=1` prints one line per step on stderr:
  `PROFILE frames= count= nodes= upload= graph= alloc= enqueue= wait= readback= ms`
  (image upload, graph build, gallocr allocation, CPU enqueue, GPU wait,
  readback). `GGML_VK_PERF_LOGGER=1` adds per-op GPU timestamps on Vulkan,
  `LINGBOT_EXACT_ATTN=0` switches the CUDA attention back to ggml,
  `GGML_VK_DISABLE_NORM_MUL_ADD_FUSION=1` switches the Vulkan LayerNorm fusion
  off, `GGML_VK_DISABLE_MM_XS_TILE=1` the 64x64 GEMM tile and
  `GGML_VK_DISABLE_BIN_BCAST_CHAIN=1` the Vulkan element-wise chain fusion
  (the A/B arms of "Benchmarks"; the CUDA counterparts are
  `GGML_CUDA_DISABLE_MM_BIAS_FUSION=1` and `GGML_CUDA_DISABLE_CHAIN_FUSION=1`).
- Everything written to a backend tensor goes through `ggml_backend_tensor_set`
  (CUDA tensors are device pointers), including the masks and RoPE tables.

## Not implemented

- Windowed inference: no Python counterpart in v2 (the upstream engine streams
  with `GCRStream` only; there is no tracking mode to mirror either).
- Native sky segmentation: the viewer's `--mask-sky` keeps using the official
  onnxruntime skyseg on the Python side.
- CUDA graphs: `GGML_CUDA_GRAPHS=ON` captures a graph only when every node keeps
  its `data` / `nb` / `view_offs`; this engine writes the K/V page of each
  frame through a slot view, so every step would re-capture. Making the graph
  step-invariant (`ggml_set_rows` with index tensors) is the identified path to
  remove the launch overhead; not done. The GPU time of a step is about
  42 ms, so the ceiling of that work is the difference to the 43-52 ms of
  today, larger on a loaded or a slow host: it would also make the latency
  independent of the host CPU load, which no kernel tuning does
  ("Benchmarks").
- Vulkan GEMM: the 288 `MUL_MAT` of a `q8_0` step take about 20 ms of GPU time
  on Vulkan (25-70 TFLOPS/s, coopmat2) against about 8 ms of cuBLAS GEMMs on
  the same CUDA step; with the LayerNorm fused ("Benchmarks") that is the
  largest part of the remaining Vulkan gap to CUDA. Not done.
- CUDA element-wise kernels: about 1145 add / mul launches per step cost
  4.6 ms of GPU time on top of their launch cost, and the LayerNorm fusion of
  ggml-cuda does not reach them (bias adds after a `mul_mat`, residual adds,
  LayerScale, the RoPE pairing). Fusing them means a patch to ggml-cuda as
  well; not done.
