# AGENTS.md — LingBot-Map 2.0 GGML Engineering Guide

This repository is the v2 (LingBot-Map 2.0, `graph_version = "gcr-v2"`) sibling of
`lingbot-map-ggml` (v1). The Python package `lingbot_map2` is the reference
implementation; `cpp_ggml/` is a pure C++ inference engine that mirrors it
function by function and is gated against it numerically. When the two
disagree, the Python engine defines the contract.

## Project Map

```
lingbot_map2/                      reference Python engine (do not fork it for the C++ port)
├── models/gcr_stream.py          Online model: DINOv3 -> 24 x (frame block, global block) -> heads
├── layers/block.py, mlp.py       transformer block / SwiGLU (LayerScale 1e-5)
├── layers/dinov3/                patch_embed, 2D RoPE (patch only), storage tokens, masked K bias
├── layers/rope.py                rope2d (rotate-half) and rope3d (t/h/w interleaved complex pairs)
├── layers/flashinfer_cache.py     PagedKVCache (bf16) the C++ pool mirrors
├── aggregator/stream.py          Stream.online(frame, persistent=...) -- the state machine
├── heads/camera_head.py          4 iterations x 4 blocks, AdaLN, per-iteration camera banks
├── heads/dpt_head.py             depth + confidence (DPT reassembly, bilinear align_corners)
├── utils/load_fn.py              cover_resize / image_paths / uniform_keyframe_ids / exact_keyframe_ids (no torch import)
├── utils/pose_enc.py             pose_enc -> c2w, fov -> intrinsics (decode_predictions)
└── vis/viewer.py, sky_segmentation.py   viser PointCloudViewer, onnxruntime skyseg

cpp_ggml/                         the C++ engine (ggml v1.1.1, submodule branch lingbot-v1.1.1)
├── third_party/ggml              git submodule, branch lingbot-v1.1.1 = tag v1.1.1 (bb877c0c)
│                                 + one squashed lingbot commit: five Vulkan features
│                                 (fa split-K, NORM_MUL_ADD fusion, 64x64 mm xs tile,
│                                 64x64 mmq xs tile, element-wise ADD/MUL chain fusion)
│                                 + two CUDA features (MUL_MAT + bias cublasLt epilogue,
│                                 element-wise ADD/MUL chain fusion); pushed to the fork
│                                 Asher-1/ggml, which is the .gitmodules url
├── third_party/patches/          ggml-lingbot-v1.1.1.patch: single exported diff of the
│                                 squashed commit; re-apply source after a submodule bump
├── CMakeLists.txt                LINGBOT_GGML_CUDA / LINGBOT_GGML_VULKAN / LINGBOT_GGML_CUDA_ARCHITECTURES /
│                                 LINGBOT_GGML_CUDA_FORCE_CUBLAS (ON) / LINGBOT_GGML_BUILD_BENCH (ON) /
│                                 LINGBOT_GGML_CUDA_GRAPHS (ON, forces GGML_CUDA_GRAPHS in the submodule)
├── include/lingbot_map2.h        public API: model::load / online / reset, model_info, output, model_options
├── src/model.cpp                 the whole graph, one `impl` struct per stream; fused K/V pool
│                                 `[64, kv_total, heads*layers]`, persistent step cgraph (CUDA graphs)
├── src/backend.{cpp,h}           backend init, TF32 switch
├── src/exact_attn.cu + include/exact_attn.h   F32-accumulating flash attention, wraps the CUDA backend
├── src/gguf_loader.{cpp,h}       mmap GGUF reader (metadata + tensor lookup)
├── models/MODEL_CARD.md           weight formats, checkpoint dtype, why no Q8_K, accuracy per model
├── models/{gguf,pytorch}/         GGUFs / upstream checkpoint (git-ignored)
├── benchmarks/                    measured CSV / MD / PNG + README (speed, memory, accuracy per format)
├── scripts/checkpoint_io.py     checkpoint source of the GGUF tools: local .pt / .safetensors or the Hub pair
│                                 (the Python engine's own resolve + SHA-256 contract)
├── scripts/convert_lingbot2.py   checkpoint -> GGUF (bf16 / f16 / f32 / q8_0 / q6_k / q4_k, --head-dtype f16,
│                                 --width/--height geometry override, --hub for the published Safetensors)
├── scripts/verify_gguf.py        GGUF vs checkpoint, tensor by tensor (bit-exact, dequantized RMS for q*)
├── scripts/pack_images.py        image folder -> float32 [F, 3, H, W] blob (official cover_resize)
├── scripts/compare_parity.py     ggml vs Python engine, same blob, same keyframes
├── scripts/run_benchmarks.py    speed + memory for every GGUF on CUDA0 / Vulkan0 vs PyTorch -> benchmarks/
├── scripts/plot_accuracy.py     accuracy chart from the parity tables -> benchmarks/accuracy_weights.png
├── scripts/benchmark_pytorch.py  upstream GCRStream under bf16 autocast, same protocol
├── tools/lingbot-map2-cli.cpp    CLI -> LBO1 / LBP2 / LBF3 binaries, `--pipe` frame-by-frame mode
└── tools/lingbot-map2-bench.cpp  streaming throughput + device memory

ggml_infer.py                      infer.py on the GGML engine: GGMLModel / GGMLStream over `--pipe`, NPZ + manifest
benchmark/methods/lingbot_map2_ggml.py  benchmark adapter on ggml_infer.load_model
benchmark/run_ggml.py              run.py counterpart: prepared plan -> GGML predictions (same layout, same --plot-trajectory)
benchmark/configs/methods/lingbot_map2_ggml.yaml  GGUF / backend / build settings (paths relative to the yaml)
ggml_demo.py                      Python bridge: CLI -> live viser preview -> official PointCloudViewer
run_gui.sh                        one command for either engine (--engine ggml|pytorch|auto)
demo.py                           official Python demo (PyTorch engine)
```

Everything user-facing is documented in `README.md` (root) and
`cpp_ggml/README.md` (engine). Keep them in sync with code changes.

## Build, Convert, Run

```bash
export PATH=/usr/local/cuda/bin:$PATH           # nvcc is not on PATH by default
cmake -S cpp_ggml -B cpp_ggml/build-cuda -DCMAKE_BUILD_TYPE=Release \
      -DLINGBOT_GGML_CUDA=ON -DLINGBOT_GGML_CUDA_ARCHITECTURES=89
cmake --build cpp_ggml/build-cuda --parallel 8 # -> cpp_ggml/build-cuda/lingbot-map2-cli

# release binary: every CUDA architecture of ggml's list + the AVX2 CPU baseline
# (the native one above runs on this GPU generation and this CPU only; ~25 min)
cmake -S cpp_ggml -B cpp_ggml/build-cuda-fat -DCMAKE_BUILD_TYPE=Release \
      -DLINGBOT_GGML_CUDA=ON -DGGML_NATIVE=OFF

# checkpoint -> GGUF, then prove it bit-exact before trusting it
# (--hub fetches config.json + SHA256SUMS + model.safetensors from Hugging Face,
#  the source demo.py / infer.py load by default; a local checkpoint works too)
python cpp_ggml/scripts/convert_lingbot2.py --hub \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/verify_gguf.py --hub \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/verify_gguf.py checkpoints/base-streaming/model_weights.pt \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf

# quantized deployment formats (K-quants need a built libggml-cpu.so)
python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0.gguf --outtype q8_0
python cpp_ggml/scripts/verify_gguf.py checkpoints/base-streaming/model_weights.pt \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0.gguf

# same, with F16 heads: 476 MB less, ~2 ms/frame faster, same accuracy
python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt \
        cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0-f16h.gguf --outtype q8_0 --head-dtype f16

# CLI (positional), then the parity gate, then the GUI
cpp_ggml/build-cuda/lingbot-map2-cli MODEL.gguf IMAGE.bin CUDA0 288 512 out.bin 16 stream-dir
python cpp_ggml/scripts/compare_parity.py IMAGE_FOLDER --self-noise
bash run_gui.sh --engine ggml --image_folder example/courthouse

# infer.py / run.py counterparts on the GGML engine (no PyTorch)
python ggml_infer.py --images IMAGE_FOLDER --output outputs/ggml_run
python demo.py --predictions outputs/ggml_run
python benchmark/run_ggml.py --plan <plan.json> --gguf cpp_ggml/models/gguf/<model>.gguf \
        --backend CUDA0 --output <pred dir>       # then benchmark/evaluate.py as usual

# speed + memory of every GGUF vs PyTorch -> cpp_ggml/benchmarks/
python cpp_ggml/scripts/run_benchmarks.py --image_folder IMAGE_FOLDER --frames 64 \
        --pytorch-checkpoint checkpoints/base-streaming/model_weights.pt
# add the Vulkan backend (cpp_ggml/build-vulkan) to the same table and chart
python cpp_ggml/scripts/run_benchmarks.py --build cpp_ggml/build-vulkan --backends Vulkan0 \
        --image_folder IMAGE_FOLDER --extra-csv cpp_ggml/benchmarks/inference_speed_vulkan.csv --name inference_speed
python cpp_ggml/scripts/plot_accuracy.py --parity cpp_ggml/benchmarks/parity_weights.md --label "ggml CUDA0" \
        --parity cpp_ggml/benchmarks/parity_vulkan.md --label "ggml Vulkan0" --self-noise cpp_ggml/benchmarks/parity_weights.md
```

Python for the reference / bridge: `/home/asher/anaconda3/envs/python3.12/bin/python`
(torch + FlashInfer + viser + cv2). `ggml_demo.py` needs only numpy / PIL /
cv2 / viser (plus `gguf` to read the GGUF contract when no `--config` is given);
`ggml_infer.py` and `benchmark/run_ggml.py` need no torch at all. The one step
that does need torch + gguf + safetensors + huggingface_hub is converting the
default GGUF from the Hub when it is missing.

## Python <-> C++ Contract

| Python | C++ | Note |
| --- | --- | --- |
| `Stream.online(frame, persistent=...)` | `model::online(frame_chw, persistent, &outputs)` | frames before `scale_frames` are buffered, then one persistent prefix batch (`count == 0`); afterwards one frame per step; `persistent=false` rolls back pool page and camera bank |
| `uniform_keyframe_ids(prefix=8, interval=N)` | CLI `--keyframe-interval N`: `(f - scale_frames) % N == 0` | prefix always committed; the policy of `infer.py` |
| `exact_keyframe_ids` = `demo.select_demo_keyframes(num_keyframes=K)` | CLI `--num-keyframes K` | prefix + `K - prefix` evenly spaced frames through the last one; default policy of `demo.py` / `ggml_demo.py` (K = 320); both flags together or K < prefix exit with 2 |
| `load_images` (`cover_resize`, INTER_AREA) | `pack_images.py` / `ggml_demo.py::load_frames` | both call the official `lingbot_map2.utils.load_fn.cover_resize`; bit-identical input blob |
| `PagedKVCache` (bf16) | pool `[scale pages | window pages | specials]`, `model_options::kv` | K/V pool layout `[page | window | special]`; kv_dtype only changes storage |
| SDPA / FlashInfer FA2 | `ggml_flash_attn_ext` + F16 additive mask | prefix: no mask; stream: mask hides empty page slots |
| camera head (`outside autocast` FP32) | FP32 graph, TF32 off (`tf32_off`) | `--tf32` is opt-in |
| `decode_predictions` | `decode_frame` | `fx = (W/2) / tan(fov_w/2)`, native c2w |
| `pred_dict` keys | `output` struct / LBO1, LBP2, LBF3 | images / poses_c2w / intrinsics / depth / depth_conf |
| `Stream.online(frame, persistent=)` | CLI `MODEL.gguf BACKEND --pipe` (`'LBIQ'` request / `n` records; `'LBRS'` = `stream.close()`) | `ggml_infer.py::GGMLStream` wraps it; `n = 0` before the last prefix frame, `scale_frames` on it (all buffered frames at once), `1` after |
| `infer.py` | `ggml_infer.py` | same NPZ chunks (`poses_c2w`, `intrinsics` as [N, 3, 3] like `decode_predictions`, `pose_enc`, `depth`, `depth_conf`, `raw_indices`) + `manifest.json` (adds ggml release, GGUF sha256, weight type, backend, kv dtype); `demo.py --predictions` consumes it |
| `GCRStream.from_pretrained` / `hub_checkpoint` (Hub `config.json` + `SHA256SUMS` + `model.safetensors`) | `convert_lingbot2.py --hub`, `verify_gguf.py --hub` (`scripts/checkpoint_io.py`) | the GGUF tools resolve and audit the checkpoint through the Python engine's own `lingbot_map2.utils.checkpoint`; `ggml_infer.resolve_gguf` / `ggml_demo.py` convert the default GGUF on first use, the way `demo.py` / `infer.py` fetch the Hub release by default |
| `benchmark/run.py` + `methods/lingbot_map2.py` | `benchmark/run_ggml.py` + `methods/lingbot_map2_ggml.py` | same prediction layout (`poses_c2w.npy`, `depth.npy`, ...), so `evaluate.py` runs unchanged |

Geometry and hyper-parameters are never hard-coded: the GGUF carries the
checkpoint `config.json` as `lingbot-map2.*` metadata and `model::load`
refuses a mismatching contract (`graph_version`, width / height /
scale_frames / sliding_window / camera_iterations / max_frames).

The numerical contract is **statistical**, not bit-exact: the engines share
weights and graph, not kernels. See "Validation Protocol".

## Validation Protocol (gate hierarchy)

Run in this order; a lower gate must pass before the next one means anything.

1. **GGUF bit-exact** — `verify_gguf.py` compares every tensor with the
   checkpoint (`.pt`, `.safetensors`, or the Hub pair with `--hub`; BF16 / F16
   after the same rounding). Mandatory after every conversion. A GGUF converted
   from the Hub Safetensors and one converted from `model_weights.pt` hold the
   same bytes per tensor name (measured: 1365 / 1365 identical, only the tensor
   order differs), so both sources are the same gate.
2. **Preprocessing bit-identical** — `pack_images.py` vs `load_fn.load_images`
   on the same folder must be `torch.equal` (checked during development with
   a throw-away script; both go through `cover_resize`).
3. **Engine parity** — `compare_parity.py IMAGE_FOLDER --self-noise --save`.
   Both engines consume the same float32 blob; the reference is
   `demo.run_online_inference`. Budgets are `factor x noise` with a floor
   (`METRICS` in the script): pos RMSE (5x, 0.01), rot RMSE (5x, 0.5 deg), fov
   (5x, 0.01), depth REL (2x, 0.02).
4. **End-to-end GUI** — `run_gui.sh --engine ggml` and `--engine pytorch` on
   the same folder, viewer HTTP 200, point cloud / frustums rendered.
5. **Weight-format gate** — every `--outtype` gets gates 1 and 3 on its own
   GGUF (`compare_parity.py --gguf .../<type>.gguf`) on CUDA0 **and** on
   Vulkan0 (`--cli cpp_ggml/build-vulkan/lingbot-map2-cli --backend Vulkan0`).
   Recorded in `cpp_ggml/benchmarks/parity_weights.md` (CUDA),
   `parity_vulkan.md` (Vulkan) and `cpp_ggml/models/MODEL_CARD.md`:
   bf16 / f16 / f32 / q8_0 / q6_k PASS on both, q4_k FAIL on both (never ship it).
6. **Other entry points** — `ggml_infer.py` output is bit-identical to the blob
   CLI (q8_0, 286 frames); `benchmark/run_ggml.py` predictions are bit-identical
   to the CLI on the KITTI 00 diagnostic plan. The CPU backend runs the 16-frame
   gate on bf16 and q8_0 (`compare_parity.py --cli cpp_ggml/build-cpu/lingbot-map2-cli
   --backend CPU`, slow).

What `--self-noise` means: the Python kernels are deterministic, so running the
reference twice is always exactly zero. The flag re-runs the reference under a
benign numerics perturbation (`allow_bf16_reduced_precision_reduction = False`,
i.e. full-precision BF16 GEMM accumulation) to measure how sensitive the model
is to kernel numerics alone. On `courthouse` (16 frames) the Python engine moves
0.0116 relative on streaming depth under that switch; ggml sits at 0.0198 on
the CUDA-graphs build (0.0155 pre-graphs), positions ~1.8 mm, rotations
~0.07 deg. Layer-by-layer dumps show only
bf16-level noise (~1e-3 to 1e-2 per tensor) through DINO and the frame blocks;
the global blocks and the DPT head amplify it for a few chaotic tokens. Do not
"fix" this by lowering the budget or by chasing individual depth pixels.

Reference numbers (RTX 4090, bf16 GGUF, bf16 pool) are in
`cpp_ggml/README.md#validation`. If a regression lands, the numbers there are
the baseline to reproduce.

## Diagnostics

- `GGML_CUDA_DISABLE_GRAPHS=1` runs the same step-invariant engine without
  CUDA graph capture/replay (per-step kernel launches); the parity digits
  must match the ON run digit for digit. Use it to bisect a numerical
  regression between the engine logic and the replay machinery.
- `--dump-dir DIR --dump-at N` (CLI) writes F32 intermediates of streaming
  frame `N` (`embed`, `frame{i}` / `tokens{i}` for layers 0 / 11 / 23, `pose`)
  via `snap()`: copy right after the producer, `ggml_set_output`,
  `ggml_build_forward_expand`. Compare with Python forward hooks.
- `--kv-dtype f32` isolates pool quantization from the graph (it changed nothing
  at the 1e-2 depth level: 0.0152 vs 0.0155 on the pre-graphs build).
- `compare_parity.py --save` keeps both predictions as npz under `--work`.
- `ggml_demo.py` reads the per-frame `LBF3` stream files; `--stream_stride`
  thins the live preview only, never the predictions.
- `LINGBOT_PROFILE=1` (CLI) times graph build / GPU / readback of each step;
  `lingbot-map2-bench` reports median / p90 / max step time and device peak.
- `ggml_infer.py` writes `manifest.json` with `status` and the engine
  metadata; a `status: failed` run carries the exception text.

## Known Pitfalls (hard-won; do not re-learn these)

- **F16 additive masks must be filled row by row.** `commit_prefix_mask()` once
  filled only row 0 of the `[heads, T, kv_total]` mask; the other 15 heads
  saw an all `-inf` mask and silently produced garbage attention. It was the
  single root cause of a long parity gap (depth REL ~0.5 -> 0.015). Any
  host-side mask edit: loop over every row, and verify with a dump.
- **Captures must be snapshotted immediately.** `snap()` = `ggml_cont` right
  after the producer + `GGML_TENSOR_FLAG_OUTPUT` + `ggml_build_forward_expand`.
  Only output-flagged tensors are guaranteed to survive until readback; a plain
  intermediate can be recycled by gallocr within the same graph.
- **One gallocr for the prefix batch and the streaming step** (`impl::allocator`):
  the two shapes never run at the same time and ggml_gallocr re-plans on a
  node count change, so one buffer of the larger shape serves both. A pool of
  one gallocr per shape (the earlier `impl::allocators`) kept both buffers
  resident.
- **`enable_language(CUDA)` must come after `add_subdirectory(ggml)`.** Called
  before it, CMake fixes `CMAKE_CUDA_ARCHITECTURES` to a single default (52 on
  this host) and ggml's own default never applies: a "multi-architecture"
  configure with `-DGGML_NATIVE=OFF` silently builds Maxwell only and fails
  to link (`undefined reference to exact_attn_kernel`). The engine target
  takes its `CUDA_ARCHITECTURES` from the `ggml-cuda` target property.
- **A native CUDA build runs on one GPU generation.** Without
  `GGML_NATIVE=OFF` the binaries carry the SASS of the build GPU only (no
  PTX) and `libggml-cpu` is compiled `-march=native`. For a release, build
  with `-DGGML_NATIVE=OFF` (8 CUDA architectures, AVX2 CPU baseline) and
  check the binary with `cuobjdump --list-elf` / `--list-ptx`. `exact_attn`
  needs compute capability 8.0; below that its kernels compile to empty
  placeholders and `lingbot_exact_attn_wrap` falls
  back to ggml's attention (one stderr line), which no pre-Ampere device has
  been able to test.
- **CUDA tensors are device pointers.** Use `ggml_backend_tensor_set` for
  every host->device write including masks and RoPE tables; `memcpy` into
  `tensor->data` segfaults on CUDA.
- **The loader copies every non-F32 head weight to F32.** For anything that
  is not a 2-D backbone matrix `model.cpp` keeps the stored tensor on the
  device and adds an F32 "derived" tensor; the graph reads the copy. Storing
  heads as F16 without declaring it therefore costs memory, not saves it
  (F16 heads +480 MB in the first attempt). Only a GGUF with
  `lingbot-map2.head_dtype=f16` skips the copy for the 2-D head weights. After
  any change to what sits on the device, look at the nsys memory events or
  `model_mb` of `lingbot-map2-bench`, not at the `add()` calls.
- **TF32 is off by default** (`tf32_off = true`): the FP32 camera head is
  TF32-sensitive. `--tf32` is a speed option only; test `NVIDIA_TF32_OVERRIDE=0`
  before suspecting the graph.
- **`gguf.GGUFWriter.add_tensor(..., raw_dtype=t)` expects pre-quantized
  bytes.** `convert_lingbot2.py` quantizes to BF16 / F16 on the host first
  (`gguf.quants.quantize`); F32 stays F32. Then run `verify_gguf.py`.
- **A GGUF's tensor order is not the checkpoint's.** `model.safetensors` and
  `model_weights.pt` hold the same tensors in a different order, so a GGUF
  converted with `--hub` lists them differently from one converted from the
  `.pt`: identical bytes per name, different positions. The engine looks tensors
  up by name (`gguf_loader::require`), so both run identically (16-frame parity
  gate PASS on the Hub-converted f16 GGUF). Compare two GGUFs by name, never by
  position: `zip(reader.tensors, ...)` reports every tensor as different.
- **argparse cannot match one positional group that a flag splits.**
  `convert_lingbot2.py CKPT --outtype f16 OUT.gguf` hands the second positional
  to the extras, and an optional positional in front of a required one
  (`nargs="?"` + required) silently gives the first argument to the required
  one. Both GGUF tools take a single `nargs="+"` group and split it themselves,
  with `parse_known_args` collecting the trailing positional; unknown flags
  still fail.
- **flash-attn output layout is `[head_dim, heads, T, B]`** in ggml v1.1.1;
  every consumer of `ggml_flash_attn_ext` output must permute accordingly.
- **`demo.py --config` requires `--checkpoint` (upstream 2026-12-03).** Without
  `--checkpoint` the demo loads the published weights from Hugging Face
  (`GCRStream.from_pretrained`), so a config is only needed next to a local
  `.pt` / `.safetensors`; `run_gui.sh` passes `--checkpoint` + `--config` when it
  finds a local one and otherwise lets `demo.py` fetch the Hub release. The
  GGML side has no `--checkpoint`: its geometry comes from the GGUF metadata,
  `--config` only cross-checks it and `--width` / `--height` assert it.
- **`example/` has only a manifest and README**; images come from the public
  HF dataset `robbyant/lingbot-map-v2-examples` (no `hf auth login` needed;
  see `example/README.md`). The v1 checkout
  (`../lingbot-map-ggml/example/courthouse`) is a valid stand-in.
- **Sky segmentation is GPU-first since the upstream sync.** `sky_segmentation.py`
  defaults to `CUDAExecutionProvider` with a runtime GPU->CPU fallback;
  `demo.py` and `ggml_demo.py` expose `--sky-cpu` to force CPU. The GPU path
  needs `onnxruntime-gpu` (README "Install visualization dependencies");
  with the CPU `onnxruntime` wheel it warns once and falls back.
- **nvcc is not on `PATH`** in a fresh shell; `export PATH=/usr/local/cuda/bin:$PATH`
  before `cmake`. `run_gui.sh` does it for its first-time build.
- **A failed build leaves the old binary in place.** If `cmake --build` fails,
  the CLI you then run is the previous build. Check the build log before
  trusting a parity run after code changes.
- **Streaming depth is intrinsically noisy** (~1e-2 relative between any two
  kernel sets). Never gate on a single depth pixel; use `compare_parity.py`
  and compare against the `--self-noise` band.
- **viser's `control_layout` DeprecationWarning** is emitted by the official
  `viewer.py` too; leave it, do not fork the viewer.
- **ggml's CPU flash-attention does not broadcast a single-row mask.**
  `ggml-cpu/ops.cpp` (`..._flash_attn_ext_f16_one_chunk`) indexes the mask row
  of every query (`iq1 * mask->nb[1]`) while the CUDA kernels broadcast. A
  `[kv, 1, 1, 1]` mask with >1 query rows reads past the buffer: the camera
  head returned NaN on CPU for q8_0 and finite garbage for bf16, CUDA was
  fine. The engine therefore keeps the mask off the CPU path entirely: the
  non-CUDA camera attention reads a visible-prefix view with no mask, while
  the CUDA streaming path reads the whole bank through the persistent F16
  `[max_frames, 1]` `bank_mask`. Any new
  `ggml_flash_attn_ext` call: the mask must have one row per query, or no mask.
  On CUDA the mask also changes the kernel selection (GQA-optimised
  variant, prefix rotation 0.20 -> 0.022 deg): re-run the parity gate after
  touching any mask shape.
- **A cached step graph must not bake a per-step offset.** The first
  cuda-graphs attempt kept the fill-up special-token move as a `ggml_cpy`
  between pool views: the view offsets are read at graph build time, while
  `st.special_at` advances every step — a replayed step then shifted the
  specials with the previous step's offsets and corrupted the special
  tokens' K/V, which showed up as stream rot 1.19 deg with the prefix
  (which never shifts) still perfect. Every per-step quantity that enters
  the graph has to ride in tensor *contents*: `ggml_set_rows`/`ggml_get_rows`
  index tensors, the persistent masks, `set_bytes` state — never in a view
  offset, a shape, or a node address.
- **`ggml_get_rows` and `ggml_set_rows` have different ids contracts.**
  `get_rows` asserts `ids.ne[1] == a.ne[2]` and `ids.ne[2] == a.ne[3]` (no
  broadcast) and returns F32 regardless of the source type (`ggml.c` "TODO:
  implement non F32 return"); `set_rows` broadcasts `ids.ne[1] == 1` over
  the source's second axis and accepts F32/BF16 sources into an F16/BF16
  dst (`set-rows.cu`: only `F16 src -> non-F16 dst` is rejected). Both
  kernels flatten the ids the same way — `ids[r + hl*rows]`, with the
  `(r, hl)` dims passing through and only the pool row coming from the ids —
  which is what lets the fill-up special move be one gather/scatter over the
  fused `[64, kv_total, heads*layers]` pool (BF16 -> F32 gather -> BF16
  scatter is lossless).
- **Q8_K is not a CUDA weight type in ggml v1.1.1** (`ggml_cuda_should_use_mmq`
  lists Q2_K..Q6_K; Q8_K is only the activation `vec_dot_type`). "q8" is Q8_0;
  the offered K-quants are Q6_K and Q4_K. `convert_lingbot2.py --outtype` is the
  closed list; do not add a type without a kernel check.
- **The upstream stream returns every buffered frame at once on the last prefix
  frame** (`Stream._online`: `count = len(pending) + 1`). `ggml_infer.py`
  sizes that request as `_pending + 1` and the CLI `--pipe` answers with `n`
  records; anything that assumes "1 frame in, 1 record out" breaks on frame 8.
- **A stream wrapper must count committed frames, not inputs.**
  `GGMLStream._count` once advanced on every `online()` call, so a full-stream
  benchmark scene (every raw frame fed, only the Uniform320 keyframes
  committed) died with "committed temporal capacity reached" at input 1024
  while only ~311 positions were committed. The C++ engine (`impl::count`)
  and the Python `Stream._count` both advance only on persistent arrivals;
  `frame_count = committed + pending prefix`, and `frame_indices` is the
  committed clock, which the engine stamps into every pipe record. Mirror
  `aggregator/stream.py` line by line in any new wrapper.
- **The pipe reset has an ack; consume it.** The CLI answers `'LBRS'` with
  `n_outputs = 0`. `GGMLStream.close()` once sent the reset without reading
  that ack, so the second scene of a multi-scene run read it as the response
  to frame 0 and every answer was off by one ("model omitted an output after
  initialization" at frame 7). The unread prefix-batch response (~9 MB) then
  blocked the CLI on stdout while Python waited for exit: a deadlock, not a
  crash. Single-scene runs never reset, which is why the diagnostic plan
  missed it. Any request/response pipe: every request consumes exactly one
  response, resets included.
- **`benchmark/configs/methods/*.yaml` paths resolve relative to the YAML
  file** (`benchmark/configs/methods/`), not the CWD or the repo root.
- **`compare_parity.py` runs the binary named by `--cli` as-is and defaults to
  `build-cuda`.** For the CPU backend pass `--cli cpp_ggml/build-cpu/lingbot-map2-cli
  --backend CPU` and expect ~4 min for 16 frames on 24 threads.
- **`benchmark/prepare.py` output directories are immutable** (a re-run needs a
  new `output:`), and `evaluate.py` needs a GT trajectory with at least rank 2
  for Sim(3); an identity-matrix diagnostic GT fails with "degenerate Sim(3)
  alignment". Use a curved synthetic trajectory for an end-to-end smoke test.
- **The upstream v2 release has no tracking mode.** A case-insensitive search
  for "track" over the Python package, `infer.py`, `demo.py`, the README and
  the benchmark code finds only prose uses of the word: the only inference
  surface is `GCRStream` + `Stream.online(persistent=)`. Do not invent one for
  the C++ port; what v1 had in addition (`infer.py`-style offline export,
  benchmark adapter, bench) now exists as `ggml_infer.py`,
  `benchmark/run_ggml.py` and `scripts/run_benchmarks.py`.
- **Latency A/B needs an idle GPU and interleaved arms.** Another process on
  the GPU (a viewer holding 46 % of it) moved the Vulkan baseline from 66 to
  79 ms and hid most of a real 8 ms gain; `LINGBOT_PROFILE` cannot show it
  because `vkQueueSubmit` absorbs the GPU time into `enqueue`. Check
  `nvidia-smi`, then alternate the two binaries run by run.
- **Host CPU load moves ggml and not PyTorch.** The ggml step is enqueued by
  one CPU thread (about as long as the GPU time), so a loaded host took
  q8_0 from 43.5 to 51.1 ms while PyTorch eager stayed at 49.5 ms
  (`torch.compile` replays a CUDA graph and ignores the load too). Absolute
  numbers from different moments are not comparable; a claim against
  PyTorch needs both engines interleaved in one quiet window.
- **Read the kernel names before planning a fusion.** On CUDA ggml already
  fuses `NORM -> MUL -> ADD` (`norm_f32<256, true, true>`, about 280 per
  step) and the RMS_NORM variants, so there is nothing to gain from fusing the
  LayerNorm with its weight and bias; an earlier estimate of ~1200 launches
  for that was wrong (on Vulkan it was three dispatches until the
  `norm_mul_add` patch). What is still one launch per operation: the element-wise
  add / mul kernels (`k_bin_bcast`, about 1145 per step, 4.6 ms: bias adds,
  residual adds, LayerScale, RoPE). Check with
  `nsys export --type sqlite` and a `GROUP BY demangledName` on
  `CUPTI_ACTIVITY_KIND_KERNEL` first.
- **A Python reference can OOM before ggml runs.** `compare_parity.py` runs
  the PyTorch engine first; with another process on the GPU it dies with
  `torch.OutOfMemoryError` and the parity line is missing (not a FAIL line).
  Free the GPU and rerun that run alone.
- **The Vulkan flash-attention split cannot be driven from the engine.** The
  split-K heuristic lives inside `ggml_vk_flash_attn` (160 workgroups on 128
  shader cores round to 1 split) and `GGML_FLASH_ATTN_EXT` does not return
  the LSE, so the query rows cannot be split from outside. The rule is the
  15-line patch under `cpp_ggml/third_party/patches/`; it applies to NVIDIA coopmat2 with
  KV >= 4096 only (short KV such as the 581-row frame attention loses).
- **`compare_parity.py` counts the files under `--work/stream/`.** A leftover
  of a longer run makes the next 16-frame run fail with "ggml engine wrote 96
  of 16 frames"; remove `/tmp/lingbot-map2-parity/stream` and rerun.
- **A Vulkan fusion has to take the operands this graph really has.** 96 of the
  282 LayerNorms of a step normalise a cross-attention `PERMUTE` view
  (`64x581x16`, row stride 12288 bytes); a fusion that required a contiguous
  input fused 186 of 282. Dump the graph (`op`, `ne`, `nb`, use count per
  node) before writing the `ggml_vk_can_fuse` constraints, and count the
  fusions with `GGML_VK_PERF_LOGGER=1` (`NORM_MUL_ADD` in its per-step
  summary). Every ggml change is a commit on the submodule branch
  `lingbot-v1.1.1` (pushed to the fork `Asher-1/ggml`, the `.gitmodules` url)
  and the branch carries one squashed lingbot commit on top of v1.1.1 (the
  seven per-feature commits were squashed 2026-12-03; per-feature bisect now
  needs the off-arm env switches, not `git bisect`). The single exported diff
  `cpp_ggml/third_party/patches/ggml-lingbot-v1.1.1.patch` must stay in sync
  with the branch: export as `git diff v1.1.1 lingbot-v1.1.1` (no pathspec:
  a pathspec-limited export once dropped the new `norm_mul_add.comp` shader),
  and verify on a pristine v1.1.1 worktree: apply the patch, `git add -A`
  (a plain `git diff` ignores the untracked new shaders), then
  `git diff --cached lingbot-v1.1.1` must be empty.
- **Judge a kernel-numerics change against the backend-to-backend distance.**
  On 286 frames the model turns any 1e-6 change of the summation order into
  hundredths of a degree: the LayerNorm fusion alone moved the Vulkan output
  by 0.032 deg rotation RMSE against the unfused run, less than the unfused
  Vulkan run differs from CUDA0 (0.055 deg). Compare fused against unfused on
  one backend; a fused-vs-PyTorch number alone cannot tell the two apart.
- **A/B through one binary and an environment switch.** Copying the bench
  binary aside keeps no baseline: ggml is a shared library and the rebuild
  replaces `libggml-vulkan.so` in place. On a shared GPU only the paired
  difference of interleaved runs is readable; wait for a quiet window before
  touching a speed table.
- **The cublasLt bias fusion must mirror the mul_mat routing.** The fused
  path (the cublasLt bias fusion in `ggml-lingbot-v1.1.1.patch`) may only take a matmul that
  would route to cuBLAS anyway: `ggml_cuda_mul_mat_cublas_route` re-checks
  the mmvf / mmf / mmvq / mmq guards, otherwise the fusion steals work from
  the specialised kernels. The fused dst is the ADD node while the precision
  request sits on the MUL_MAT node: read it from the matmul node
  (`prec_node`), or a bf16 GEMM is misclassified as F32. The cublasLt
  heuristic query is a host cost: cache plans (descriptors + algo) per shape
  and set only the bias pointer per call. Quantized MMQ asserts on any bias
  fusion and the GEMV kernels need a same-shape bias, so a broadcast
  `[m,1,1,1]` bias only rides the epilogue, and only for mid-N shapes
  (`64 <= N <= 2048`): tiny-N camera-head GEMMs are GEMV-like and the
  large-N prefix batch keeps the plain GEMM. Off arm:
  `GGML_CUDA_DISABLE_MM_BIAS_FUSION=1`.
- **A block-run A/B on a loaded host can invent a regression.** The bias
  fusion looked like a +6 ms/frame prefix penalty in sequential ON/OFF
  blocks; interleaved `LINGBOT_PROFILE` pairs swung -5 to +140 ms on the
  prefix enqueue (195-339 ms absolute under the desktop load) and a fusion
  counter proved zero prefix fusions. Before believing a penalty: interleave
  the arms, and count the kernels the change actually touches.

## Not in Scope

The CUDA-graphs bullet is done (see `cpp_ggml/README.md`, "CUDA graphs");
the low-vram analysis below stays as reference.

- Windowed inference and native sky segmentation (`--mask-sky` stays on the
  Python side with onnxruntime): no v2 Python counterpart.
- A tracking mode: the upstream v2 release has none (see Known Pitfalls).
- CUDA graphs: done. The streaming cgraph is step-invariant (K/V pages and
  the camera bank land through `ggml_set_rows`, the pool/camera attention
  reads a bucket-aligned extent cut by persistent F16 masks, and the
  fill-up special move is one gather/scatter over the fused pool).
  `LINGBOT_GGML_CUDA_GRAPHS` (ON by default) gates the build;
  `GGML_CUDA_DISABLE_GRAPHS=1` disables replay at runtime. Bench stream
  median 46.5 -> 41.0 ms; the ON arm no longer tracks host load.
- `demo.py --low-vram` has no C++ counterpart (the engine pool lives on
  the device), and the quantified blocker says it should stay that way:
  the pool is a fixed ring of `scale_frames + sliding_window = 72` pages,
  `kv_total = 72 x 576 + 1024 x 5 = 46592` rows; K and V of one layer are
  each `[64, 46592, 16]` bf16 = 95.4 MB, 24 layers hold ~4.58 GB that does
  not grow with the frame count. Every global-attention step reads the
  whole pool, so host-resident pages would move ~4.58 GB over PCIe per
  step (~183 ms at Gen4 x16 ~25 GB/s, against a ~45 ms device step), and
  host attention (~1.35 TFLOP per step) is seconds on the CPU. The
  practical memory levers are already in the engine: a smaller
  `sliding_window` (GGUF metadata, 32/48 gated in mem-win), `--kv-dtype`,
  and `q8_0` / `q8_0-f16h` weights (10111 MB device peak against 13905
  for PyTorch eager). Documented difference, not a parity gate failure.
- Vulkan GEMM: about 20 ms of a `q8_0` step against about 8 ms of cuBLAS on
  the CUDA step, the largest part of the Vulkan gap once the LayerNorm fusion
  is in (NORM_MUL_ADD in `cpp_ggml/third_party/patches/ggml-lingbot-v1.1.1.patch`). Done for
  both pipelines: F16/BF16 (mm xs tile: 64x64
  tile with 256 threads, 2.6-3.5 ms off a `bf16` step, 39.0 -> 19.6 us for
  1024x581x1024 per call, gate digits unchanged,
  `GGML_VK_DISABLE_MM_XS_TILE=1` is the off arm) and quantized
  (mmq xs tile: the same tile on `tc_mmq` / `tc_mmq_k`,
  q8_0 -3.6 ms / q6_k -3.7 ms per step, gate digits unchanged,
  `GGML_VK_DISABLE_MMQ_XS_TILE=1` is the off arm).
- **gallocr buffer reuse aliases a fusion operand with dst in place.**
  `ggml_cuda_check_fusion_memory_ranges` rejects any overlap between a
  non-elided src and the fusion output, but gallocr hands the matmul output
  buffer to the chain tail (bias add + LayerScale + residual), so the
  element-wise chain fusion (CUDA `k_bin_bcast_chain`) matched
  324 chains/step and fired zero until its own check allowed *exact* in-place
  aliasing (same `data`, shape and layout — the per-element kernel reads all
  operands of element i before writing dst[i]). Partial overlaps are still
  rejected. Also: the cublasLt bias epilogue already eats the bias-ADD of most
  of the 180 ADD->MUL->ADD chains, so per step only 4 fire as 3-op chains and
  320 as MUL->ADD (324 fusions, plain bin_bcast 863 -> 211); count fusions with
  nsys kernel names (`k_bin_bcast_chain`), never
  from the matcher alone. The chain kernel rounds every intermediate with
  `__fadd_rn`/`__fmul_rn` (no FMA contraction): output is bit-identical to the
  unfused sequence (verified on 64 frames), `GGML_CUDA_DISABLE_CHAIN_FUSION=1`
  is the off arm, gain ~0.55 ms/step (bin_bcast 863 -> 211 launches). The
  Vulkan port (`bin_bcast_chain.comp`, `precise` intermediates = SPIR-V NoContraction) is
  bit-exact the same way, 324 fusions/step (148 3-op + 176 2-op — no bias
  epilogue on Vulkan), gain ~1 ms/step, off arm
  `GGML_VK_DISABLE_BIN_BCAST_CHAIN=1`.
- **A `precise` GLSL intermediate breaks the 256x2 unrolled loop on NVIDIA.**
  The first `bin_bcast_chain.comp` copied the `multi_add` layout (256 threads
  x 2 `[[unroll]]` iterations); with the `precise` intermediates the bit-exact
  contract needs, only n/2+256 elements landed — half of the second-iteration
  writes were silently dropped, while dispatch params, SPIR-V LocalSize and
  embedded shader data all verified correct, and `multi_add` itself (same
  structure, no `precise`) works. 512 threads x 1 iteration is bit-exact; the
  shader comment forbids switching back. Bisect such bugs with a minimal
  ggml-graph test against a host broadcast reference, not the engine.
- **The Vulkan parity gate needs `--self-noise`.** Without it the budgets
  fall back to their floors and bf16 stream depth REL 0.02044 > 0.02 fails
  spuriously; the historical PASS digits of `parity_vulkan.md` were measured
  with the noise-scaled budget (2 x noise = 0.0233).

## Documentation Map

- `README.md` — installation, model download, Quick Start, `demo.py`,
  `ggml-engine` section (`bash run_gui.sh`), streaming `infer.py`, benchmarks.
- `cpp_ggml/README.md` — build, conversion table (incl. q8_0 / q6_k / q4_k and
  the Q8_K note), CLI usage, `--pipe` protocol, `ggml_infer.py`, benchmarks,
  output binary layout (LBO1 / LBP2 / LBF3), precision contract, validation
  table, backends, diagnostics.
- `cpp_ggml/models/MODEL_CARD.md` — checkpoint dtype, one card per GGUF
  (size, verified backends, parity numbers, speed / memory).
- `cpp_ggml/benchmarks/README.md` — speed / memory / accuracy tables and how
  to read them (launch-bound analysis, the CUDA-graphs engine).
- `benchmark/README.md` — datasets, `prepare.py` / `run.py` / `evaluate.py`,
  and the `run_ggml.py` GGML method.
- `docs/lingbot-map-v2_paper.pdf` — model reference.
