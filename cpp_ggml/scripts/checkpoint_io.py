#!/usr/bin/env python3
"""Checkpoint source of the GGUF tools: a local .pt / .safetensors or the Hub pair.

Resolution and the SHA-256 contract are the Python engine's own
(`lingbot_map2.utils.checkpoint`), so a GGUF converted from the published Hub
Safetensors release is validated exactly like `lingbot_map2.load_model` does:
the checkpoint config is read and audited, the Safetensors manifest
(`SHA256SUMS`) must agree with it, and the weights file must hash to the
published digest. `load_state` returns the tensor dict the engine's
`load_state_dict` receives, for both weight formats.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lingbot_map2.utils.checkpoint import HF_MODEL_ID, hub_checkpoint, resolve_checkpoint  # noqa: E402


def resolve(checkpoint=None, config=None, *, hub=False, repo_id=HF_MODEL_ID, revision=None):
    """`(weights path, CheckpointConfig)` of a local checkpoint or of the Hub pair.

    With `hub=True` the architecture config, `SHA256SUMS` and
    `model.safetensors` are fetched from one Hub revision, exactly like
    `GCRStream.from_pretrained`. A local checkpoint uses `--config`, else
    `<checkpoint>.json`, else the `config.json` next to the weights (the layout
    `download_model.py` and `hf download --local-dir` produce).
    """
    if hub:
        if checkpoint is not None or config is not None:
            raise SystemExit("--hub fetches the weights and the config: drop the checkpoint and --config")
        weights, config_path = hub_checkpoint(repo_id, revision=revision)
        path, spec, _ = resolve_checkpoint(weights, config_path)
        return path, spec
    if checkpoint is None:
        raise SystemExit("provide a checkpoint (.pt / .safetensors) or --hub to fetch the published weights")
    if config is None:
        weights = Path(checkpoint).expanduser()
        if not Path(str(weights.absolute()) + ".json").is_file() and (weights.parent / "config.json").is_file():
            config = weights.parent / "config.json"
    path, spec, _ = resolve_checkpoint(checkpoint, config)
    return path, spec


def load_state(path):
    """The state dict `lingbot_map2.load_model` hands to `load_state_dict`."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    import torch

    # Only model-only tensor exports are supported; never unpickle training objects.
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(data, dict):
        raise ValueError("expected a model state dictionary or a model-only export")
    if data.get("training_mode", "causal") != "causal":
        raise ValueError("checkpoint metadata contradicts the causal configuration")
    return data.get("model", data)


def tensor_items(state):
    """The tensor entries of a state dict, in checkpoint order."""
    import torch

    return [(name, value) for name, value in state.items() if torch.is_tensor(value)]
