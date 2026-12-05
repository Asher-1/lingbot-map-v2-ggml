#!/usr/bin/env python3
"""Verify a converted GGUF against its checkpoint tensor by tensor.

The reference is the state dict of a local `model_weights.pt` /
`model.safetensors`, or of the published Hub pair with `--hub` (fetched and
SHA-256 checked by checkpoint_io.py, the Python engine's own contract).

F32/BF16 tensors must match bit-for-bit.  F16 tensors must round-trip the
checkpoint values exactly (bf16 -> f16 is lossless, f32 -> f16 is checked to
equal torch's own conversion).  Quantized tensors (q8_0 / q6_k) are dequantized
and compared with the BF16 values they were quantized from: the relative RMS
error is reported per tensor and must stay below QUANT_REL_MAX (a layout /
block-size mistake shows up as an error of order 1, quantization noise is
~1e-2).  Exits non-zero on any mismatch.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_io import load_state, resolve, tensor_items  # noqa: E402

# Generous multiples of the measured quantization noise (Q8_0 ~5e-3, Q6_K
# ~2e-2, Q4_K ~7e-2 rel RMS on this checkpoint); a layout or block-size mistake
# lands at O(1).
QUANT_REL_MAX = {
    gguf.GGMLQuantizationType.Q8_0: 0.02,
    gguf.GGMLQuantizationType.Q6_K: 0.05,
    gguf.GGMLQuantizationType.Q4_K: 0.15,
}
QUANT_REL_DEFAULT = 0.25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="CHECKPOINT GGUF (.pt / .safetensors and the GGUF), or GGUF alone with --hub")
    ap.add_argument("--hub", action="store_true",
                    help="verify against the published Hub Safetensors instead of a local checkpoint")
    ap.add_argument("--revision", help="Hub revision with --hub (default: the main branch)")
    args, extra = ap.parse_known_args()
    # argparse cannot match one positional group that a flag splits in two
    # (`CKPT --hub GGUF`), so the second half arrives as extras.
    unknown = [item for item in extra if item.startswith("-")]
    if unknown:
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")
    paths = list(args.paths) + [item for item in extra if not item.startswith("-")]
    if args.hub:
        if len(paths) != 1:
            ap.error("--hub takes only the GGUF path (it fetches the checkpoint)")
        path, gguf_path = resolve(None, None, hub=True, revision=args.revision)[0], Path(paths[0])
    else:
        if len(paths) != 2:
            ap.error("expected CHECKPOINT and GGUF (or GGUF alone with --hub)")
        path, gguf_path = Path(paths[0]), Path(paths[1])

    refs = dict(tensor_items(load_state(path)))
    reader = gguf.GGUFReader(str(gguf_path))
    weight_type = reader.get_field("lingbot-map2.weight_type").parts[-1].tobytes().decode()

    # dequantize keeps F32/BF16/F16 values exact (16-bit values widen losslessly).
    def to_torch(field):
        tt = field.tensor_type
        if tt == gguf.GGMLQuantizationType.F32:
            arr = field.data
        else:
            arr = gguf.dequantize(field.data, tt)
        return torch.from_numpy(np.ascontiguousarray(arr)).reshape(tuple(reversed(field.shape)))

    file_dtype = {
        gguf.GGMLQuantizationType.F32: torch.float32,
        gguf.GGMLQuantizationType.F16: torch.float16,
        gguf.GGMLQuantizationType.BF16: torch.bfloat16,
    }

    if len(reader.tensors) != len(refs):
        raise SystemExit(f"tensor count mismatch: gguf {len(reader.tensors)} vs checkpoint {len(refs)}")

    bad = 0
    quant_rows = []
    for field in reader.tensors:
        if field.name not in refs:
            raise SystemExit(f"tensor {field.name} is absent from the checkpoint")
        ref = refs[field.name]
        got = to_torch(field)
        if field.tensor_type in file_dtype:
            # torch's f32 -> bf16/f16 rounding is round-to-nearest-even, the same
            # rule ggml_compute_fp32_to_bf16 / fp32_to_fp16 and the writer use.
            ok = torch.equal(got, ref.to(file_dtype[field.tensor_type]).float())
        else:
            # Quantized from the BF16 autocast values (scripts/convert_lingbot2.py).
            src = ref.to(torch.bfloat16).float()
            rel = ((got - src).norm() / src.norm().clamp_min(1e-12)).item()
            bound = QUANT_REL_MAX.get(field.tensor_type, QUANT_REL_DEFAULT)
            quant_rows.append((field.name, str(field.tensor_type), rel))
            ok = rel < bound
        if not ok:
            bad += 1
            print(f"MISMATCH {field.name} {tuple(got.shape)} vs {tuple(ref.shape)}")
    if bad:
        raise SystemExit(f"{bad} tensors differ")
    if quant_rows:
        worst = max(quant_rows, key=lambda r: r[2])
        rels = np.array([r[2] for r in quant_rows])
        print(f"OK: {len(reader.tensors)} tensors ({weight_type}); {len(quant_rows)} quantized: "
              f"rel RMS mean {rels.mean():.2e}, max {worst[2]:.2e} ({worst[0]}), per-type bound in QUANT_REL_MAX")
    else:
        print(f"OK: {len(reader.tensors)} tensors bit-exact ({weight_type})")


if __name__ == "__main__":
    sys.exit(main())
