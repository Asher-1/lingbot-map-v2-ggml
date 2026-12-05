<div align="center">
  <img src="assets/teaser.webp" width="100%" alt="LingBot-Map 2.0 technical report teaser">

<h1>Reconsolidatable Streaming 3D Reconstruction</h1>

<p>LingBot-Map 2.0 · <strong>Geometric Streaming Base Model (without GCR) </strong></p>

</div>

<div align="center">

<p><strong>Robbyant Team</strong></p>

<p align="center">
  <a href="docs/lingbot-map-v2_paper.pdf"><img src="https://img.shields.io/badge/Technical_Report-PDF-b31b1b" alt="Technical Report PDF" height="20"></a>
  <a href="https://arxiv.org/pdf/2611.36099"><img src="https://img.shields.io/badge/arXiv_Version-2611.36099-b31b1b" alt="arXiv Version 2611.36099" height="20"></a>
  <a href="https://technology.robbyant.com/lingbot-map-v2"><img src="https://img.shields.io/badge/Project-Website-007ec6" alt="Project Website" height="20"></a>
  <a href="https://huggingface.co/collections/robbyant/lingbot-map-v2"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Model-HuggingFace-orange" alt="Model on Hugging Face" height="20"></a>
  <a href="https://modelscope.cn/models/Robbyant/lingbot-map-v2"><img src="https://img.shields.io/badge/%F0%9F%A4%96_Model-ModelScope-800080" alt="Model on ModelScope" height="20"></a>
  <br>
  <a href="https://huggingface.co/spaces/robbyant/lingbot-v2-space"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Demo-HF_Space-FFD21E" alt="Online Demo on Hugging Face Spaces" height="20"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-80b918" alt="License: CC BY-NC 4.0" height="20"></a>
</p>

</div>

<a id="news"></a>
## 📰 News

- **2026-11-30** — Launched the online interactive demo on [Hugging Face Spaces](https://huggingface.co/spaces/robbyant/lingbot-v2-space).
- **2026-11-23** — Added the [evaluation benchmark](benchmark/README.md) with dataset preparation and evaluation instructions.
- **2026-11-21** — Released the causal streaming inference code. See [Quick Start](#quick-start) to load the Geometric Streaming Base Model.

---

<a id="demo-video"></a>

https://github.com/user-attachments/assets/57b41dfa-0281-4b09-8b57-e2cddf8cb659

[Watch the 1080p demo on Hugging Face](https://huggingface.co/datasets/robbyant/lingbot-map-v2-demo/blob/main/demo.mp4)

---

### 🗺️ Meet LingBot-Map 2.0!

LingBot-Map 2.0 predicts camera poses and dense geometry from incoming RGB sequences. This repository provides the **geometric streaming base model** (without GCR) from the technical report, trained for causal Online Streaming.

- **Streaming Reconstruction:** Predict camera poses, intrinsics, depth and confidence from incoming RGB frames.
- **Flexible Integration:** Run reconstruction from the command line or integrate frame-by-frame inference and keyframe selection into your application.

Compared to **LingBot-Map (V1)**, **LingBot-Map 2.0** substantially reduces long-trajectory drift in causal online streaming across multi-kilometer benchmarks (sequence-averaged Sim(3)-aligned **ATE (m) ↓**, Technical Report Table 2):

| Method | Setting | KITTI (m) ↓ | VBR (m) ↓ | Oxford Spires (m) ↓ |
| :--- | :--- | ---: | ---: | ---: |
| VGGT-Ω | Offline | 122.19 | 65.65 | 10.11 |
| LingBot-Map (V1) | Streaming | 24.07 | 31.12 | 8.25 |
| **LingBot-Map 2.0 (Online Streaming)** | Streaming | **17.56** | **17.01** | **6.17** |

<sub>Sequence-averaged Sim(3)-aligned ATE (m, lower is better) from Table 2 of the technical report across all 11 KITTI, 7 VBR, and 10 Oxford Spires full-timeline trajectories (VGGT-Ω is evaluated on Uniform480 keyframes with interpolation; LingBot-Map 2.0 (Online Streaming) corresponds to <i>Ours (Online)</i> under causal online inference).</sub>

---

## 📑 Table of Contents

<details>
<summary>Click to expand</summary>

- [News](#news)
- [Demo Video](#demo-video)
- [TODO](#todo)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Example Code](#example-code)
- [Interactive Demo (`demo.py`)](#interactive-demo)
  - [Example reconstructions](#example-reconstructions)
- [Native C++ GGML Engine (`cpp_ggml`)](#ggml-engine)
  - [Your image sequences](#your-image-sequences)
  - [View saved predictions](#view-saved-predictions)
  - [Display options](#display-options)
- [Streaming Inference (`infer.py`)](#streaming-inference)
  - [Select an Input Sequence](#select-an-input-sequence)
  - [Streaming with Keyframes](#streaming-with-keyframes)
  - [Inference Options](#inference-options)
  - [Inputs and Outputs](#inputs-and-outputs)
- [Benchmarks](#benchmarks)
- [Resources](#resources)
- [Manual Checkpoint Download (Optional)](#model-download)
- [License](#license)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

</details>

---

<a id="todo"></a>
## 📋 TODO

- ✅ Release model weights
- ✅ Release streaming inference code
- ✅ Release interactive demos and example sequences
- ✅ Release evaluation benchmarks

---

<a id="installation"></a>
## ⚙️ Installation

**1. Create a conda environment**

```bash
conda create -n lingbot-map2 python=3.11 -y
conda activate lingbot-map2
```

**2. Install PyTorch (CUDA 12.8)**

A BF16-capable CUDA GPU and PyTorch 2.8 or later are required. For a CUDA 12.8 environment:

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**3. Install the LingBot-Map 2.0 Geometric Streaming Base Model**

Clone or download this repository, then run from its root directory:

```bash
pip install -e .
```

FlashInfer is included in the package dependencies declared in [`pyproject.toml`](pyproject.toml). If your package mirror does not carry it, install it with `pip install --index-url https://pypi.org/simple flashinfer-python` before installing this package.

**4. Install benchmark dependencies (optional)**

```bash
pip install -e ".[benchmark]"
```

<a id="viewer-install"></a>

**5. Install visualization dependencies (optional)**

```bash
pip install -e ".[vis]"
```

This installs the CPU build of ONNX Runtime for sky segmentation. To run
`--mask-sky` on CUDA, replace it with the GPU build in the same environment
after installing `.[vis]`:

```bash
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-gpu
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Look for `CUDAExecutionProvider` in the output. See the
[ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)
for compatible CUDA and cuDNN versions.

---

<a id="quick-start"></a>
## 🚀 Quick Start

Start with `GCRStream.from_pretrained()` to load the released model from Hugging Face. The first load downloads the configuration and Safetensors weights. Subsequent loads reuse the Hub cache. For offline use after the first download, pass `local_files_only=True`.

<a id="python-api"></a>

### Example Code

Run the Geometric Streaming Base Model on a folder containing at least eight RGB images in capture order. Streaming inference requires a BF16-capable CUDA GPU.

```python
from lingbot_map2 import GCRStream
from lingbot_map2.utils.load_fn import image_paths, uniform_keyframe_ids

# Setup
model = GCRStream.from_pretrained("robbyant/lingbot-map-v2-base-streaming").to("cuda").eval()

# Load images in natural filename order and select frames for the KV cache.
paths = image_paths("path/to/rgb", None)
keyframes = set(uniform_keyframe_ids(len(paths), prefix=model.config.scale_frames))

# Run online inference on every image.
with model.create_stream() as stream:
    for index, path in enumerate(paths):
        prediction = stream.online(path, persistent=index in keyframes)
        if prediction is None:
            continue  # The first seven frames are buffered for initialization.
        poses = prediction["poses_c2w"]
        depth = prediction["depth"]
        print(poses.shape, depth.shape)
```

The eighth call returns poses and depth maps for the first eight frames. Each subsequent call returns one frame. Predictions also include `intrinsics` and `depth_conf`. See [Inputs and Outputs](#inputs-and-outputs) for shapes and coordinate conventions.

### Command Line

Run streaming reconstruction on a folder of RGB images. The CLI loads the released model from the Hugging Face Hub by default.

```bash
python infer.py \
    --images path/to/rgb \
    --output outputs/sequence
```

Images are processed in natural filename order. The CLI retains Uniform320 keyframes while predicting every input frame; `--keyframe-interval 1` retains every frame. Predictions include original `raw_indices` and are saved as `.npz` files containing poses, intrinsics, depth and confidence, alongside a run manifest. Use `--image-list frames.json` to supply an explicit input order.

---

<a id="interactive-demo"></a>
## 🖥️ Interactive Demo (`demo.py`)

> **Online Demo:** Try LingBot-Map 2.0 directly in your browser on [Hugging Face Spaces](https://huggingface.co/spaces/robbyant/lingbot-v2-space) without local setup.

To run the [Viser](https://github.com/nerfstudio-project/viser) demo locally, first
[install the viewer dependencies](#viewer-install). For faster sky masking on long
sequences, follow the CUDA setup in that step.

```bash
python demo.py \
    --images path/to/rgb --mask-sky
```

Open **http://localhost:8080**. The viewer mirrors LingBot-Map's interactive
Viser interface: **Video Display** (current RGB frame preview), **Reset up
direction**, **Reset Defaults**, and **Reset View Direction** presets (**Look
At Scene Center**, **Overview**, **Front/Back/Top/Left/Right**, **First
Camera**), **3D / 4D** mode switching, **Playback** timeline and FPS controls,
display sliders (**Focal Length**, **Point Size**, **Camera Size**,
**Downsample Factor**, **Show Camera**, **Visibility Threshold**, **Camera
Downsample Factor**), **Screenshot**, **Export GLB** (Points/Spheres with
optional cameras and trajectory), and **Video Saving** (FFmpeg export of point
cloud and original RGB videos; `pip install -e ".[vis]"` bundles
`imageio-ffmpeg`, or a system `ffmpeg` binary on `PATH` is used if available).
The viewer stays open until you press Ctrl+C in the terminal.

### Example reconstructions

Online streaming reconstructions produced by `demo.py`:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/examples/courthouse.webp" width="100%" alt="Courthouse 3D reconstruction"><br>
      <sub><b>Courthouse</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/examples/university.webp" width="100%" alt="University 3D reconstruction"><br>
      <sub><b>University</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/examples/bund.webp" width="100%" alt="The Bund 3D reconstruction"><br>
      <sub><b>The Bund</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/examples/apartment.webp" width="100%" alt="Apartment 3D reconstruction"><br>
      <sub><b>Apartment</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/examples/kitti08.webp" width="100%" alt="KITTI 08 3D reconstruction"><br>
      <sub><b>KITTI 08</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/examples/oxford_keble_college_05.webp" width="100%" alt="Oxford Keble College 05 3D reconstruction"><br>
      <sub><b>Oxford Keble College 05</b></sub>
    </td>
  </tr>
</table>
---

<a id="ggml-engine"></a>
## ⚡ Native C++ GGML Engine (`cpp_ggml`)

The same Online streaming model runs as a pure C++ ggml inference engine
([ggml](https://github.com/ggml-org/ggml) v1.1.1, no PyTorch at inference time),
behind the same official viewer. `run_gui.sh` is the one-command entry for
either engine:

```bash
bash run_gui.sh --engine ggml --image_folder path/to/rgb          # native engine
bash run_gui.sh --engine pytorch --image_folder path/to/rgb        # demo.py
bash run_gui.sh                                                    # auto: pytorch when the checkpoint + torch exist, else ggml
```

The ggml engine streams a live viser view while the C++ runtime runs, then
hands the reconstruction to the identical `PointCloudViewer`; preprocessing
(`cover_resize`), the 8-frame prefix, the sliding window, the keyframe policy
of `demo.py` (`select_demo_keyframes`: the 320-frame budget, so sequences of up
to 320 frames keep every frame) and the output contract (`poses_c2w`,
`intrinsics`, `depth`, `depth_conf`) are the same, so the two reconstructions
are directly comparable. It needs only the viewer dependencies
(`pip install -e ".[vis]"`) and a GGUF converted from the official checkpoint —
straight from the published Hub weights, the same source `demo.py` / `infer.py`
load by default:

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S cpp_ggml -B cpp_ggml/build-cuda -DCMAKE_BUILD_TYPE=Release -DLINGBOT_GGML_CUDA=ON
cmake --build cpp_ggml/build-cuda --parallel 8
python cpp_ggml/scripts/convert_lingbot2.py --hub \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf
python cpp_ggml/scripts/verify_gguf.py --hub \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf   # bit-exact check
# a local model_weights.pt / model.safetensors converts the same way:
# python cpp_ggml/scripts/convert_lingbot2.py checkpoints/base-streaming/model_weights.pt <out>.gguf
```

`ggml_demo.py` and `ggml_infer.py` convert that default GGUF themselves when it
is missing, so a first run needs no `.pt` download at all.

Accuracy is validated against the Python engine by
`cpp_ggml/scripts/compare_parity.py`: on the first 16 frames of `courthouse` the
prefix batch agrees to ~0.6 mm / 0.024 deg / 0.6 % depth relative (digit-for-digit
with earlier builds), the streaming phase to ~1.8 mm / 0.071 deg / 2.0 % relative
on the current CUDA-graphs engine — the latter being the same order as the
model's own kernel-numerics noise (the Python engine alone moves 1.2 % under a
benign GEMM accumulation change); the 96-frame gate re-passed on CUDA
(stream rot 0.144 deg). Every weight format was re-gated on this engine on
both backends (`cpp_ggml/benchmarks/README.md`).

The checkpoint is F32, so the GGUF family has a lossless copy of it
(`-outtype f32`), the default `bf16` (the BF16 values the Python engine
actually multiplies after autocast: the bit-exact image of the official
engine and therefore the parity reference) and three quantised variants:
`q6_k` and `q4_k` (fails the accuracy budget) and `q8_0`, the one to deploy.
With `--head-dtype f16` the `q8_0` model also stores the camera and depth
heads in F16: 1.4 GB instead of 1.9 GB, about 2 ms/frame faster on CUDA and
Vulkan, and as accurate as `q8_0` (rotation RMSE 0.13 deg against PyTorch over
286 frames, measured on the 2026-11-29 engine). `q6_k` passes the gates but its
rotation error grows along a
long stream (0.15 -> 0.27 deg) while it is larger than `q8_0` with F16 heads:
no reason to use it. `q8_k` is not offered because ggml v1.1.1 has no CUDA
MMQ kernel for it.

```bash
python cpp_ggml/scripts/convert_lingbot2.py --hub --outtype q8_0 --head-dtype f16 \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-q8_0-f16h.gguf
python cpp_ggml/scripts/run_benchmarks.py            # speed and memory per format
```

On an RTX 4090 (64 frames of `courthouse`, 512x288, one measured stream) every
weight format except `q4_k` passes the parity gate on both the CUDA and the
Vulkan backend. The streaming step of the C++ engine is replayed from a
captured CUDA graph (step-invariant cgraph: K/V pages land through
`ggml_set_rows`, the attention reads a bucket-aligned extent cut by
persistent masks), which closed the launch gap the engine used to have: in
the same loaded measurement window the CUDA backend needs 43.5 ms/frame for
`bf16` against 50.6 for PyTorch eager and 41.6 for `torch.compile`, and on
a quiet host it sits at the GPU floor at 41.0 ms — at the same number as
`torch.compile`, and unlike the pre-graphs engine it no longer tracks the
host load. In an earlier quiet-host session with both engines interleaved,
PyTorch eager needed 49.5 ms/frame, `torch.compile` 47.5-48.3, and the ggml
CUDA backend 41.5-41.8 for `q8_0` with F16 heads and 43.3-45.0 for `bf16`,
with 2.5-3.8 GB less device memory (about 9.5 GB against 12-13 GB). A
MUL_MAT + bias cublasLt epilogue fusion
(`cpp_ggml/third_party/patches/ggml-lingbot-v1.1.1.patch`) had already
taken ~1.25 ms off the bf16 step on the launch-bound CPU side. The Vulkan backend
with all five Vulkan fusions under `cpp_ggml/third_party/patches/` is at eager level:
50.8 ms/frame for `bf16` and 52.3 for `q8_0` with F16 heads in the 2026-11-30
headline window (66.9 before the long-K/V attention split; a LayerNorm fusion takes
4-7 ms off the Vulkan step, its BF16 64x64 GEMM tile 2.6-3.5 ms more off the
`bf16` step, the quantized tile 3.6-3.7 ms off `q8_0` / `q6_k`, and an
element-wise ADD/MUL chain fusion ~1 ms more in its own interleaved A/B,
which postdates the headline rows).

A binary built without `-DGGML_NATIVE=OFF` only runs on the GPU generation it
was built on; `cpp_ggml/README.md` ("Build") lists the three ways to set the
target architectures.

![GGML speed and memory against the official PyTorch engine](cpp_ggml/benchmarks/inference_speed.png)

![GGML accuracy per weight format on CUDA and Vulkan](cpp_ggml/benchmarks/accuracy_weights.png)

`infer.py` also runs on the native engine: `python ggml_infer.py --images <dir>
--output <dir>` drives `lingbot-map2-cli --pipe` frame by frame through the
same `load_model`/`Stream` interface, and `demo.py --predictions <dir>` replays
the result. Full tables (per format and backend, with the MMQ build and the
CPU backend), the model cards and the validation protocol are in
[`cpp_ggml/benchmarks/`](cpp_ggml/benchmarks/README.md) and
[`cpp_ggml/models/MODEL_CARD.md`](cpp_ggml/models/MODEL_CARD.md); the paper
benchmark's `run.py` stage has a GGML counterpart in
[`benchmark/run_ggml.py`](benchmark/README.md#ggml-engine-method-run_ggmlpy);
on the full KITTI odometry split (11 scenes, 23,201 frames) both engines agree
within the kernel-numerics noise band (Sim(3) ATE 18.70 vs 18.64 m, micro
AUC@5 17.73 vs 17.63). The contract, the numbers and the diagnostics are
documented in [`cpp_ggml/README.md`](cpp_ggml/README.md).

### Your image sequences

The four original example sequences are documented in [`example/`](example/README.md):
`courthouse`, `university`, `bund`, and `apartment` (**1,570 images, 0.918 GiB**).
Download the original images from the [Hugging Face example dataset](https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples). [View all-time dataset downloads](https://huggingface.co/api/datasets/robbyant/lingbot-map-v2-examples?expand=downloadsAllTime).

```bash
pip install -U huggingface_hub
hf download robbyant/lingbot-map-v2-examples --repo-type dataset \
    courthouse.tar university.tar bund.tar apartment.tar --local-dir example
(cd example && for scene in courthouse university bund apartment; do tar -xf "$scene.tar" || exit 1; done)
```

[KITTI 08](example/README.md#kitti-08) and [Oxford Keble College 05](example/README.md#oxford-keble-college-05) are two additional long-trajectory examples built from official datasets. For KITTI, extract the fixed frames from the official ZIP. For Oxford, download the ready-to-use keyframes:

```bash
# KITTI 08 (321 preselected keyframes)
python example/prepare_kitti08.py /path/to/data_odometry_color.zip
python demo.py --images example/kitti08 \
    --width 512 --height 288 --keyframe-interval 1 --depth-stride 1

# Oxford Keble College 05 (320 preselected keyframes from the 11,544-frame sequence)
hf download robbyant/lingbot-map-v2-examples --repo-type dataset oxford_keble_college_05.tar --local-dir example
tar -xf example/oxford_keble_college_05.tar -C example
python demo.py --images example/oxford_keble_college_05 \
    --width 512 --height 384 --keyframe-interval 1 --depth-stride 1 --mask-sky
```

The interval of 1 retains every supplied keyframe. See the example README for the ordered manifest, image checksums and attribution.

On the native engine the same sequences run through `ggml_demo.py`; a geometry
other than 512x288 is another GGUF (`--width` / `--height` at conversion), so
Oxford at 512x384 converts once:

```bash
python cpp_ggml/scripts/convert_lingbot2.py --hub --width 512 --height 384 \
    cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16-512x384.gguf
python ggml_demo.py --images example/oxford_keble_college_05 \
    --model cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16-512x384.gguf \
    --keyframe-interval 1 --depth-stride 1 --mask-sky
```

Use `--images path/to/rgb` for your own image folder, or provide an ordered list
with `--image-list frames.json`. `--model_path` and `--image_folder` are accepted
aliases. `demo.py` uses the same preprocessing as `infer.py` and caps persistent
KV-cache keyframes with `--num-keyframes` (default `320`, keeping the
initialization prefix plus uniformly spaced frames through the final frame so
non-keyframes are predicted without entering the KV cache; inputs with up to
`320` frames keep all frames, while setting `--num-keyframes` equal to the
8-frame initialization prefix retains only the initialization frames). Pass
`--keyframe-interval` to use a fixed interval instead.

### View saved predictions

You can also display a completed `infer.py` run without loading a model or using CUDA:

```bash
python demo.py --predictions outputs/sequence --mask-sky
```

The run must include depth and its original images must remain accessible at the
paths recorded in `manifest.json`. The viewer uses the recorded processed image
size to align RGB colors with predicted depth.

### Display options

- **Point cloud.** Increase `--conf-threshold` (default `1.5`) to hide low-confidence points. By default, `--downsample-factor 10` shows every tenth remaining point. Adjust marker sizes with `--point-size` (default `0.00001`) and `--camera-size` (default `0.01`).
- **Depth display.** `--depth-stride N` displays depth from every Nth frame (default `1`). Camera poses and RGB previews are shown for every frame.
- **Sky masking.** `--mask-sky` uses CUDA when the [ONNX Runtime GPU provider](#viewer-install) is available and falls back to CPU otherwise. Use `--sky-cpu` to save GPU memory at the cost of speed.
- **Low GPU memory.** The demo automatically enables `--low-vram` to keep the KV cache on CPU. Use `--no-low-vram` to override it.

For a remote demo, forward the default port and open `http://localhost:8080` locally.

```bash
ssh -L 8080:127.0.0.1:8080 user@host
```

---

<a id="streaming-inference"></a>
## 🎬 Streaming Inference (`infer.py`)

### Select an Input Sequence

Use `--images` for a naturally sorted image folder, or provide a JSON list of image paths with `--image-list`:

```bash
python infer.py \
    --image-list frames.json \
    --output outputs/sequence
```

Relative image paths in the list are resolved against the JSON file. Use a new output directory for each run.

### Streaming with Keyframes

After initialization, choose whether each frame enters persistent memory:

```python
prediction = stream.online(rgb_frame, persistent=is_keyframe)
```

All initialization frames must be keyframes. For an external selector:

```python
with model.create_stream() as stream:
    for rgb, is_keyframe in arrivals:
        prediction = stream.online(rgb, persistent=not stream.ready or is_keyframe)
        if prediction is not None:
            consume(prediction)
```

After initialization, non-keyframes produce predictions without changing persistent KV, Camera state or the committed clock. `frame_indices` identifies committed positions, so a non-keyframe position can be reused by the next arrival. Keep raw input IDs in the caller; the CLI records these separately as `raw_indices`.

One active stream owns a model. Use the context manager or `stream.close()` to release its state; the synchronous API is not thread-safe. Closing before the full prefix arrives discards the pending frames.

### Inference Options

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint` | Hugging Face Hub | Optional local model weights |
| `--config` | `<checkpoint>.json` for local weights | Matching configuration when using `--checkpoint` |
| `--width`, `--height` | From configuration | Input size; each dimension must be divisible by 16 |
| `--device` | `cuda:0` | Inference device |
| `--compile` / `--no-compile` | Enabled | Compiled or eager streaming computation |
| `--depth` / `--no-depth` | Enabled | Include depth and confidence, or return pose-only outputs |
| `--keyframe-interval` | `ceil(N/320)` | Retain the prefix, then every N-th frame; all frames produce outputs |
| `--max-frames` | From configuration | Maximum number of persistent frames |

The example configuration uses 512×288 input, an eight-frame prefix and a 64-frame sliding window. Image paths and RGB arrays are resized and center-cropped automatically.


### Inputs and Outputs

`stream.online()` accepts one image path, an HWC `uint8` RGB array, or a preprocessed
float32 `[3,H,W]` tensor. Paths and RGB arrays use float32 AREA cover-resize,
center crop and division by 255. Tensor inputs must already contain RGB values
in `[0,1]` at the configured size. Width and height must be positive multiples of
16; changing the aspect ratio changes the crop and field of view.

| Field | Shape | Meaning |
| :--- | :--- | :--- |
| `poses_c2w` | `[N,4,4]` | Camera-to-world poses |
| `intrinsics` | `[N,3,3]` | Intrinsics for the processed image size |
| `pose_enc` | `[N,9]` | Translation, quaternion and field-of-view encoding |
| `depth` | `[N,H,W,1]` | Depth, when enabled |
| `depth_conf` | `[N,H,W]` | Depth confidence, when enabled |
| `frame_indices` | `[N]` | Committed-clock positions |

`N` is the prefix size on initialization and one afterward. Coordinates use
x-right, y-down, z-forward. Depth and translation have arbitrary scene scale.
Outputs are owned CPU NumPy arrays by default; use
`model.create_stream(output_device="cuda")` for device tensors. Returned storage
remains valid across subsequent arrivals. Use `load_model(..., depth=False)` for
pose-only inference.

The CLI saves one `.npz` per prediction group, using raw input positions in
filenames. `progress.json` tracks written frames; `manifest.json` records source
paths, persistent raw IDs and completed outputs on completion or a caught failure.
Existing output directories are rejected to prevent overwriting predictions.

---

<a id="benchmarks"></a>
## 📊 Benchmarks

Evaluate the geometric streaming base model on the datasets used in the technical report:

| Task | Datasets |
| :--- | :--- |
| Camera trajectory | KITTI, VBR, Oxford Spires |
| Scene pose | CroCoDL, Tanks and Temples, Princeton365 |
| Dense reconstruction | CroCoDL, EuRoC, Oxford Spires |

Follow the [Benchmark README](benchmark/README.md) to download and prepare the data. Set the dataset and checkpoint paths in the YAML configuration, then run:

```bash
cd benchmark
python prepare.py  --config configs/kitti.yaml
python run.py      --config configs/kitti.yaml
python evaluate.py --config configs/kitti.yaml
```

Use the same workflow with another dataset configuration. The benchmark guide includes [data preparation](benchmark/README.md#data-preparation), [configuration](benchmark/README.md#configuration-system) and [evaluation metrics](benchmark/README.md#evaluation-metrics). `benchmark/run_ggml.py` replaces the `run.py` stage with the native C++ engine and takes the same `--plot-trajectory`; `benchmark/visualize.py` reads its predictions unchanged.

---

<a id="resources"></a>
## 🔗 Resources

| Resource | Link | Description |
| :--- | :--- | :--- |
| Technical Report | [Read the PDF](docs/lingbot-map-v2_paper.pdf) | Reconsolidatable Streaming 3D Reconstruction |
| <a id="arxiv"></a>arXiv | [2611.36099 (PDF)](https://arxiv.org/pdf/2611.36099) | Preprint and technical report |
| <a id="project-website"></a>Project Website | [Website](https://technology.robbyant.com/lingbot-map-v2) | Project overview and visual results |
| <a id="hugging-face"></a>Hugging Face | [Geometric Streaming Base Model](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming) ([Collection](https://huggingface.co/collections/robbyant/lingbot-map-v2)) | Geometric streaming base model checkpoint and configuration |
| <a id="modelscope"></a>ModelScope | [Geometric Streaming Base Model](https://modelscope.cn/models/Robbyant/lingbot-map-v2) | Geometric streaming base model checkpoint mirror |
| <a id="online-demo"></a>Online Demo | [Hugging Face Space](https://huggingface.co/spaces/robbyant/lingbot-v2-space) | Interactive browser-based 3D reconstruction demo |
| Demo Video | [Watch on Hugging Face](https://huggingface.co/datasets/robbyant/lingbot-map-v2-demo/blob/main/demo.mp4) | English streaming reconstruction demo |

---

<a id="model-download"></a>
## 📦 Manual Checkpoint Download (Optional)

| Model Name | Hugging Face | ModelScope | Description |
| :--- | :--- | :--- | :--- |
| LingBot-Map 2.0 Geometric Streaming Base Model | [Hugging Face](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming) ([Collection](https://huggingface.co/collections/robbyant/lingbot-map-v2)) | [ModelScope](https://modelscope.cn/models/Robbyant/lingbot-map-v2) | Pure causal checkpoint for online 3D reconstruction. |

For a local PyTorch checkpoint, download `config.json` and `model_weights.pt` together using one of the following commands.

**From Hugging Face:**

```bash
pip install -U huggingface_hub
python download_model.py --source hf --output checkpoints/base-streaming
```

Or download directly with the Hugging Face CLI:

```bash
hf download robbyant/lingbot-map-v2-base-streaming \
    config.json model_weights.pt --local-dir checkpoints/base-streaming
```

**From ModelScope:**

```bash
pip install -U modelscope
python download_model.py --source modelscope --output checkpoints/base-streaming
```

Or download directly with the ModelScope CLI:

```bash
modelscope download --model Robbyant/lingbot-map-v2 \
    config.json model_weights.pt --local_dir checkpoints/base-streaming
```

To use these local files, add `--checkpoint checkpoints/base-streaming/model_weights.pt --config checkpoints/base-streaming/config.json` to the inference or demo command. The [released configuration](configs/base-streaming.json) describes the Geometric Streaming Base Model checkpoint; [causal.example.json](configs/causal.example.json) is only a schema example. The loader checks the checkpoint SHA256, causal training mode, and every parameter key and shape. It accepts a model-only tensor dictionary or a `model` tensor dictionary loaded with `weights_only=True`.

---

<a id="license"></a>
## 📜 License

The Robbyant Team licenses its original code and Geometric Streaming Base Model weights under
[CC BY-NC 4.0](LICENSE.txt). Copyright 2026 The Robbyant Team Authors.
Third-party components and adaptations retain their upstream licenses and copyright notices.
See the [third-party notices](LICENSES/THIRD_PARTY.md).

---

<a id="citation"></a>
## 📖 Citation

```bibtex
@misc{chen2026reconsolidatablestreaming3dreconstruction,
      title={Reconsolidatable Streaming 3D Reconstruction},
      author={Yihang Chen and Lin-Zhuo Chen and Jian Gao and Jiacheng Dong and Yao Yao and Nan Xue and Xing Zhu and Yujun Shen and Yinghao Xu},
      year={2026},
      eprint={2611.36099},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.36099},
}
```

---

<a id="acknowledgments"></a>
## ✨ Acknowledgments

This implementation builds on [LingBot-Map](https://github.com/Robbyant/lingbot-map), [LingBot-Vision](https://github.com/Robbyant/lingbot-vision), [VGGT](https://github.com/facebookresearch/vggt), [DINOv3](https://github.com/facebookresearch/dinov3) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). Encoder adaptation credits and original notices are retained in the source and [third-party notices](LICENSES/THIRD_PARTY.md).
