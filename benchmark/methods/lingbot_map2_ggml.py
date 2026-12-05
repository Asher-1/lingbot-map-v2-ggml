# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Pure Online GGML engine adapter (cpp_ggml) for the paper benchmark.

The model object is `ggml_infer.load_model` (root package): it exposes the
GCRStream surface `run_scene` consumes (geometry, config, metadata, depth
head, `create_stream(output_device="cpu")`), so the scene runner and every
prediction file are shared with the PyTorch method. `benchmark/run_ggml.py`
is the entry point.
"""

import importlib.metadata

from .lingbot_map2 import run_scene

__all__ = ["load_model", "run_scene"]


def load_model(plan, gguf, *, backend="CUDA0", build=None, kv_dtype=None, depth=True, threads=None):
    """Load the GGUF with the frozen plan geometry; the capacity is checked against it."""
    from ggml_infer import load_model as load_ggml_model

    capacity = max(sum(r["persistent"]) + 1 for r in plan["scenes"])
    width, height = plan["protocol"]["input_wh"]
    model = load_ggml_model(
        gguf,
        device=backend,
        depth=depth,
        width=width,
        height=height,
        max_frames=capacity,
        build=build,
        kv_dtype=kv_dtype,
        threads=threads,
    )
    model.metadata["versions"] = {"numpy": importlib.metadata.version("numpy")}
    return model
