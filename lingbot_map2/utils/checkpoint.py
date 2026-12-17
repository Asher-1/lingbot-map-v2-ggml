# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Explicit identity and training contract for the causal-only weight release."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class CheckpointConfig:
    name: str
    sha256: str
    schema_version: int = 1
    training_mode: str = "causal"
    architecture: str = "dinov3_vitl16_causal24"
    spatial_rope: str = "max"
    scale_frames: int = 8
    sliding_window: int = 64
    camera_iterations: int = 4
    max_frames: int = 1024
    width: int = 512
    height: int = 288

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text())
        fields = set(cls.__dataclass_fields__)
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError(f"checkpoint config must contain exactly {sorted(fields)}")
        config = cls(**data)
        if config.schema_version != 1 or type(config.schema_version) is not int:
            raise ValueError("unsupported checkpoint schema")
        if (
            config.training_mode != "causal"
            or config.architecture != "dinov3_vitl16_causal24"
        ):
            raise ValueError(
                "this release accepts only pure causal LingBot-Map2 weights"
            )
        if config.spatial_rope not in {"max", "none"}:
            raise ValueError("unsupported global spatial RoPE contract")
        if not isinstance(config.name, str) or not config.name.strip():
            raise ValueError("checkpoint name must be non-empty")
        if (
            not isinstance(config.sha256, str)
            or len(config.sha256) != 64
            or any(c not in "0123456789abcdef" for c in config.sha256)
            or config.sha256 == "0" * 64
        ):
            raise ValueError(
                "provide the published SHA256; placeholders are not weights"
            )
        for field in (
            "scale_frames",
            "sliding_window",
            "camera_iterations",
            "max_frames",
            "width",
            "height",
        ):
            value = getattr(config, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if (
            config.camera_iterations != 4
            or config.max_frames > 1024
            or config.scale_frames > config.max_frames
        ):
            raise ValueError("require Camera4 and scale_frames <= max_frames <= 1024")
        if config.width % 16 or config.height % 16:
            raise ValueError("input dimensions must be multiples of 16")
        return config

    def to_dict(self):
        return asdict(self)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


HF_MODEL_ID = "robbyant/lingbot-map-v2-base-streaming"


def hub_checkpoint(
    repo_id=HF_MODEL_ID, *, revision=None, cache_dir=None, local_files_only=False
):
    """Fetch the architecture config, checksums and weights from one Hub revision."""
    from huggingface_hub import hf_hub_download

    options = dict(cache_dir=cache_dir, local_files_only=local_files_only)
    config = Path(hf_hub_download(repo_id, "config.json", revision=revision, **options))
    # Hub cache paths are snapshots/<commit>/<filename>, even for a moving branch.
    commit = config.parent.name
    hf_hub_download(repo_id, "SHA256SUMS", revision=commit, **options)
    weights = hf_hub_download(repo_id, "model.safetensors", revision=commit, **options)
    return Path(weights), config


def checkpoint_paths(checkpoint, config=None):
    """Resolve aliases before looking for the checkpoint's adjacent JSON."""
    if checkpoint is None:
        if config is not None:
            raise ValueError("--config requires an explicit --checkpoint")
        return hub_checkpoint()
    requested = Path(checkpoint).expanduser()
    path = requested.resolve(strict=True)
    # Retain the snapshot filename and adjacent manifest for Hub blob symlinks.
    if requested.suffix == ".safetensors":
        path = requested.absolute()
    config_path = (
        Path(config).expanduser() if config is not None else Path(str(path) + ".json")
    )
    if not config_path.is_file():
        raise FileNotFoundError(
            "provide the published causal checkpoint config with --config "
            "or as <checkpoint>.json; there is no bundled weight preset"
        )
    return path, config_path.resolve()


# The original config.json identifies the PyTorch export. Pin its verified
# Safetensors counterpart for standalone downloads of this release.
_RELEASE_SAFETENSORS = {
    "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27":
        "9dcd47971f8915e731f19ff50cc42bbdbca97ffd50e3fa138d1e98f707732aeb",
}


def _safetensors_digest(path, spec):
    manifest = path.parent / "SHA256SUMS"
    try:
        entries = manifest.read_text().splitlines()
    except FileNotFoundError:
        if spec.sha256 in _RELEASE_SAFETENSORS:
            return _RELEASE_SAFETENSORS[spec.sha256]
        raise FileNotFoundError(
            f"Download the matching SHA256SUMS alongside {path} to verify these weights"
        ) from None

    hashes = {}
    for line in entries:
        if line.strip():
            digest, name = line.split()
            hashes[name] = digest
    if hashes.get("model_weights.pt") != spec.sha256 or path.name not in hashes:
        raise ValueError("Safetensors manifest does not match the checkpoint config")
    return hashes[path.name]


def resolve_checkpoint(checkpoint, config=None):
    path, config_path = checkpoint_paths(checkpoint, config)
    spec = CheckpointConfig.read(config_path)
    if path.suffix == ".safetensors":
        spec = replace(spec, sha256=_safetensors_digest(path, spec))
    if sha256_file(path) != spec.sha256:
        raise ValueError(
            "checkpoint SHA256 mismatch; use the matching published weights/config pair"
        )
    return path, spec, config_path
