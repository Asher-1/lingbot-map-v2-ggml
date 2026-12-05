#!/usr/bin/env python3
"""Export a LingBot-Map 2.0 (GCR) checkpoint to GGUF for the C++ ggml runtime.

Every checkpoint tensor keeps its state_dict key. The architecture metadata
mirrors the checkpoint config so the C++ graph never hard-codes a shape.

Weight source (checkpoint_io.py): a local `model_weights.pt` or
`model.safetensors`, or `--hub`, which fetches `config.json`, `SHA256SUMS` and
`model.safetensors` from one Hugging Face revision exactly like
`GCRStream.from_pretrained` / `demo.py` do by default. The checkpoint config is
audited and the weights are SHA-256 checked against it (and against
`SHA256SUMS` for Safetensors) by the Python engine's own
`lingbot_map2.utils.checkpoint`, so a GGUF is converted from the published
release without a PyTorch `.pt` download.

Weight types:
  bf16 (default)    backbone matmul/conv weights in BF16 — exactly what the
                    Python autocast path multiplies with — and F32 for the
                    FP32 heads, norms and token tables. (Named `mirror` before
                    2026-11-30: it mirrors the autocast values.)
  f16                every weight with >= 2 dims in F16, the rest F32.
  f32                everything in F32 (the lossless copy: the checkpoint is F32).
  q8_0 / q6_k / q4_k
                    the backbone GEMM matrices (2-D `aggregator.*.weight`) in
                    that ggml type, quantized from the BF16 values autocast
                    multiplies with; everything else F32 as in `bf16`.
                    Only types the CUDA mmq kernels support are offered: ggml
                    v1.1.1 has no Q8_K weight kernel (Q8_K is an activation
                    type there), so "q8" means Q8_0, as in the v1 repository.
                    K-quants are produced by the built libggml (ggml_quantize_chunk,
                    the same reference code the engine runs) via --libggml, since
                    the gguf Python package does not implement them.
  --head-dtype f16    (only with a q* type) the >= 2-d tensors that are not
                    backbone GEMM matrices (camera head, pose and depth heads)
                    in F16 instead of F32. The 2-D head weights are then consumed
                    as stored (F16 x F32 matmuls): half the bytes of these
                    weights in VRAM and half the bytes every camera-head GEMV
                    reads. Default f32 leaves every tensor type unchanged.
  --width / --height  override the input geometry recorded in the metadata
                    (positive multiples of 16, the load_model contract of the
                    Python engine). Weights are geometry-independent; the C++
                    graph derives every shape from these keys, so one GGUF per
                    benchmark protocol geometry (e.g. 512x384 for Oxford /
                    CroCoDL) is a conversion, not an engine change.
"""
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch
import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_io import load_state, resolve, tensor_items  # noqa: E402

ARCH = "lingbot-map2"
QUANT = {"q8_0": gguf.GGMLQuantizationType.Q8_0, "q6_k": gguf.GGMLQuantizationType.Q6_K, "q4_k": gguf.GGMLQuantizationType.Q4_K}
ROOT = Path(__file__).resolve().parents[2]


def libggml_quantizer(path):
    """ggml_quantize_chunk through ctypes: the engine's own reference quantizer."""
    lib = ctypes.CDLL(str(path))
    fn = lib.ggml_quantize_chunk
    fn.restype = ctypes.c_size_t
    fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                   ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def quantize(arr, qtype):
        rows, ne0 = arr.shape
        block, size = gguf.constants.GGML_QUANT_SIZES[qtype]
        out = np.empty((rows, ne0 // block * size), dtype=np.uint8)
        src = np.ascontiguousarray(arr, dtype=np.float32)
        fn(int(qtype), src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data, 0, rows, ne0, None)
        return out

    return quantize


def find_libggml(explicit):
    if explicit:
        return Path(explicit)
    for build in sorted(ROOT.glob("cpp_ggml/build*/ggml/src/libggml-cpu.so")):
        return build
    raise SystemExit("K-quant types need the built libggml: pass --libggml cpp_ggml/build-cuda/ggml/src/libggml-cpu.so")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="CHECKPOINT OUTPUT (.pt / .safetensors and the output GGUF), or OUTPUT alone with --hub")
    ap.add_argument("--hub", action="store_true",
                    help="fetch config.json + SHA256SUMS + model.safetensors from the Hub instead of a local checkpoint")
    ap.add_argument("--revision", help="Hub revision with --hub (default: the main branch)")
    ap.add_argument("--config", type=Path,
                    help="checkpoint config.json (default: <checkpoint>.json, else the config.json next to the weights)")
    ap.add_argument("--outtype", choices=("bf16", "f16", "f32", "q8_0", "q6_k", "q4_k"), default="bf16")
    ap.add_argument("--libggml", help="libggml-cpu.so for K-quants (default: first cpp_ggml/build*/ggml/src/libggml-cpu.so)")
    ap.add_argument("--head-dtype", choices=("f32", "f16"), default="f32",
                    help="storage of the non-backbone >= 2-d tensors when --outtype is a q* type (default: f32, as in bf16)")
    ap.add_argument("--width", type=int, help="override the metadata input width (positive multiple of 16)")
    ap.add_argument("--height", type=int, help="override the metadata input height (positive multiple of 16)")
    args, extra = ap.parse_known_args()
    # argparse cannot match one positional group that a flag splits in two
    # (`CKPT --outtype f16 OUT.gguf`), so the second half arrives as extras.
    unknown = [item for item in extra if item.startswith("-")]
    if unknown:
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")
    paths = list(args.paths) + [item for item in extra if not item.startswith("-")]
    for value in (args.width, args.height):
        if value is not None and (value <= 0 or value % 16):
            raise SystemExit("--width/--height must be positive multiples of 16 (the Python load_model contract)")
    qtype = QUANT.get(args.outtype)
    if args.head_dtype != "f32" and qtype is None:
        raise SystemExit("--head-dtype applies to the q* types only: bf16 and f16 already define these tensors")
    if args.hub:
        if len(paths) != 1 or args.config is not None:
            raise SystemExit("--hub takes only the output GGUF path (it fetches the weights and the config)")
        checkpoint, output = None, Path(paths[0])
    else:
        if len(paths) != 2:
            raise SystemExit("expected CHECKPOINT and OUTPUT (or OUTPUT alone with --hub)")
        checkpoint, output = Path(paths[0]), Path(paths[1])

    path, spec = resolve(checkpoint, args.config, hub=args.hub, revision=args.revision)
    state = load_state(path)
    items = tensor_items(state)
    if not items:
        raise SystemExit("checkpoint does not contain a non-empty state_dict")

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(output), ARCH)
    writer.add_string(f"{ARCH}.graph_version", "gcr-v2")
    writer.add_string(f"{ARCH}.checkpoint_sha256", spec.sha256)
    writer.add_string(f"{ARCH}.weight_type", args.outtype)
    writer.add_string(f"{ARCH}.head_dtype", args.head_dtype)
    writer.add_string(f"{ARCH}.spatial_rope", spec.spatial_rope)
    for key in ("scale_frames", "sliding_window", "camera_iterations", "max_frames", "width", "height"):
        override = getattr(args, key, None)
        writer.add_uint32(f"{ARCH}.{key}", int(getattr(spec, key) if override is None else override))

    def tensor_type(name, value):
        big = value.ndim >= 2
        backbone = name.startswith("aggregator.")
        if args.outtype == "f32":
            return gguf.GGMLQuantizationType.F32
        if qtype is not None:
            # Same selection the C++ loader treats as an autocast GEMM weight:
            # a 2-D `.weight` matrix (gamma is 2-D as well, hence excluded).
            matrix = value.ndim == 2 and name.endswith(".weight") and not name.endswith(".gamma")
            if not (backbone and matrix) and args.head_dtype == "f16" and big:
                return gguf.GGMLQuantizationType.F16
            return qtype if backbone and matrix else gguf.GGMLQuantizationType.F32
        if args.outtype == "f16":
            return gguf.GGMLQuantizationType.F16 if big else gguf.GGMLQuantizationType.F32
        if backbone and big:
            return gguf.GGMLQuantizationType.BF16
        return gguf.GGMLQuantizationType.F32

    counts = {}
    quantizer = None
    for name, value in items:
        t = tensor_type(name, value)
        counts[str(t)] = counts.get(str(t), 0) + 1
        arr = value.detach().to(torch.float32).cpu().numpy()
        if qtype is not None and str(t) == str(qtype):
            arr = value.detach().to(torch.bfloat16).to(torch.float32).cpu().numpy()
            if quantizer is None:
                try:
                    gguf.quants.quantize(np.zeros((1, 256), dtype=np.float32), qtype)
                    quantizer = gguf.quants.quantize
                except NotImplementedError:
                    quantizer = libggml_quantizer(find_libggml(args.libggml))
            packed = quantizer(arr, qtype)
        else:
            packed = gguf.quants.quantize(arr, t)
        # add_tensor with raw_dtype expects pre-quantized bytes (F32 stays F32).
        writer.add_tensor(name, packed, raw_dtype=t)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{output}: {len(items)} tensors from {path.name}, {counts}, size {output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
