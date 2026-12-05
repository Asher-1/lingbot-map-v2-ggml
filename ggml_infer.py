#!/usr/bin/env python3
# Modifications copyright 2026 The Robbyant Team Authors.
"""Drive the native C++ GGML engine (cpp_ggml) through the Python streaming API.

`GGMLModel` / `GGMLStream` expose the subset of `lingbot_map2.GCRStream` /
`Stream` that the offline tools consume: `model.width / height / config /
metadata / create_stream(output_device="cpu")`, `stream.online(frame,
persistent=)` with a path, a uint8 HWC RGB array or a float32 CHW tensor, the
same preprocessing (`cover_resize`, /255) and the same prediction dict
(`poses_c2w`, `intrinsics` as [N, 3, 3], `pose_enc`, `depth`, `depth_conf`,
`frame_indices`). The transport is `lingbot-map2-cli MODEL.gguf BACKEND --pipe`
(see cpp_ggml/tools/lingbot-map2-cli.cpp): one frame per request over
stdin/stdout, so every tool built on the Python engine can run on GGML:

    python ggml_infer.py --images example/courthouse --output outputs/ggml_run
    python demo.py --predictions outputs/ggml_run            # official viewer
    python benchmark/run_ggml.py --plan ... --gguf ... --output ...

Without `--gguf` the engine converts the published Hub weights on first use,
exactly like `infer.py` / `demo.py` fetch them by default (that one step needs
torch, gguf, safetensors and huggingface_hub; inference itself needs none of
them). PyTorch is not required (numpy, Pillow and cv2 are enough), so the
offline GGML path has no torch dependency at all.
"""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lingbot_map2.utils.load_fn import cover_resize, image_paths, uniform_keyframe_ids  # noqa: E402

PIPE_MAGIC = 0x4C424951  # 'LBIQ': one frame follows
PIPE_RESET = 0x4C425253  # 'LBRS': reset the stream, no payload
RECORD_HEAD = 3  # frame index, height, width
DEFAULT_GGUF = ROOT / "cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf"
DEFAULT_BUILD = ROOT / "cpp_ggml/build-cuda"
CONVERT = ROOT / "cpp_ggml/scripts/convert_lingbot2.py"


def resolve_gguf(gguf=None):
    """The GGUF to run: an explicit path as given, else the bf16 default.

    A missing default is converted from the published Hub weights
    (`convert_lingbot2.py --hub`), the GGML counterpart of `infer.py` /
    `demo.py` loading the Hub release by default.
    """
    if gguf is not None:
        path = Path(gguf)
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {path}; convert it with {CONVERT.relative_to(ROOT)}")
        return path
    if DEFAULT_GGUF.is_file():
        return DEFAULT_GGUF
    print(f"{DEFAULT_GGUF.relative_to(ROOT)} is missing: converting the published Hub weights "
          f"(the first run downloads the Safetensors release)...", flush=True)
    try:
        subprocess.run([sys.executable, str(CONVERT), "--hub", str(DEFAULT_GGUF)], check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"GGUF conversion failed (exit code {error.returncode}). It needs torch, gguf, safetensors and "
            f"huggingface_hub in {sys.executable}:\n"
            f"  pip install torch gguf safetensors huggingface_hub\n"
            f"or convert it yourself:\n"
            f"  python {CONVERT.relative_to(ROOT)} --hub {DEFAULT_GGUF.relative_to(ROOT)}"
        ) from error
    return DEFAULT_GGUF


def sha256_file(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class GGMLStream:
    """One stream owns one model. Only persistent arrivals advance its clock."""

    def __init__(self, model):
        self.model = model
        self.output_device = "cpu"
        self._count = 0  # committed frames (Stream._count); transient arrivals never advance it
        self._pending = 0  # buffered prefix frames (len(Stream._pending))
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def frame_count(self):
        return self._count + self._pending

    @property
    def ready(self):
        return self._count >= self.model.config.scale_frames

    def _check(self):
        if self._closed:
            raise ValueError("stream is closed")
        if self.model._stream is not self:
            raise ValueError("this stream is not the model's active stream")

    def online(self, frame, persistent):
        self._check()
        if not persistent and not self.ready:
            raise ValueError("the initialization prefix must be persistent")
        if self.frame_count >= self.model.config.max_frames:
            raise ValueError("committed temporal capacity reached; start a new stream")
        image = self.model.prepare(frame)  # float32 [3, H, W] at the engine geometry
        # The engine buffers the prefix and answers with every buffered frame at once.
        expected = self._pending + 1 if not self.ready else 1
        if not self.ready:
            self._pending += 1
        self.model._request(PIPE_MAGIC, int(bool(persistent)), image)
        outputs = self.model._read_outputs()
        if not outputs:
            return None
        if len(outputs) != expected:
            raise RuntimeError("prediction frame count differs from input")
        # The prediction dict of Stream.online / decode_predictions: [N, 3, 3]
        # camera matrices ([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]).
        intrinsic = np.zeros((len(outputs), 3, 3), dtype=np.float32)
        focal = np.stack([o["intrinsics"] for o in outputs])
        intrinsic[:, 0, 0], intrinsic[:, 1, 1] = focal[:, 0], focal[:, 1]
        intrinsic[:, 0, 2], intrinsic[:, 1, 2] = focal[:, 2], focal[:, 3]
        intrinsic[:, 2, 2] = 1.0
        prediction = {key: np.stack([o[key] for o in outputs]) for key in ("poses_c2w", "pose_enc", "depth", "depth_conf")}
        prediction["intrinsics"] = intrinsic
        # The engine stamps every record with the committed clock (Stream._count + n).
        prediction["frame_indices"] = np.asarray([o["frame"] for o in outputs])
        if persistent:
            self._count += len(outputs)
            self._pending = 0
        if not self.model.depth_enabled:
            prediction.pop("depth", None)
            prediction.pop("depth_conf", None)
        return prediction

    def close(self):
        """Release the engine: the K/V pool and camera banks are cleared for the next stream."""
        if self._closed:
            return
        self._closed = True
        if self.model._stream is self:
            self.model._stream = None
            self.model._request(PIPE_RESET, 0)
            # The CLI answers 'LBRS' with n_outputs = 0; consume it or the next
            # stream reads this ack as its first response and desyncs by one.
            self.model._read_outputs()


class GGMLModel:
    """The ggml engine behind the GCRStream surface used by the offline tools."""

    def __init__(self, gguf, *, backend="CUDA0", build=DEFAULT_BUILD, kv_dtype=None, threads=None, tf32=False):
        self.gguf = Path(gguf)
        self.cli = Path(build) / "lingbot-map2-cli"
        if not self.cli.is_file():
            raise FileNotFoundError(f"GGML CLI not found at {self.cli}; build cpp_ggml first (see cpp_ggml/README.md)")
        if not self.gguf.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.gguf}; convert it with cpp_ggml/scripts/convert_lingbot2.py")
        self.backend = backend
        cmd = [str(self.cli), str(self.gguf), backend, "--pipe"]
        if kv_dtype:
            cmd += ["--kv-dtype", kv_dtype]
        if threads:
            cmd += ["--threads", str(threads)]
        if tf32:
            cmd += ["--tf32"]
        self.kv_dtype = kv_dtype or "bf16"
        self._stderr_tail = []
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=lambda: self._stderr_tail.extend(l.decode(errors="replace").rstrip() for l in self._proc.stderr), daemon=True).start()
        ready = self._proc.stdout.readline()
        if not ready.startswith(b"READY"):
            raise RuntimeError(f"{self.cli.name} did not start:\n{self._stderr()}")
        info = dict(item.split("=") for item in ready.decode().split()[1:])
        self.width, self.height = int(info["w"]), int(info["h"])
        self.config = SimpleNamespace(
            scale_frames=int(info["scale"]),
            sliding_window=int(info["window"]),
            camera_iterations=int(info["iters"]),
            max_frames=int(info["max_frames"]),
        )
        self.weight_type = info["weight"]
        self.depth_enabled = True  # the GGUF always carries the DPT head
        self._native = SimpleNamespace(depth_head=object())
        self._stream = None
        self.metadata = dict(
            release="LingBot-Map 2.0 GGML engine (ggml v" + info.get("ggml", "?") + ", pure C++)",
            ggml=info.get("ggml"),
            gguf=str(self.gguf.resolve()),
            gguf_sha256=sha256_file(self.gguf),
            weight_type=self.weight_type,
            backend=backend,
            kv_dtype=self.kv_dtype,
            temporal_capacity=self.config.max_frames,
            depth_enabled=True,
            attention="ggml flash-attn F32 accumulation over the paged BF16 K/V pool",
            precision={"bf16": "BF16 backbone (autocast values); FP32 Camera4 and DPT",
                       "f16": "F16 backbone; FP32 Camera4 and DPT",
                       "f32": "FP32 end to end"}.get(self.weight_type, f"{self.weight_type} backbone GEMMs; FP32 Camera4 and DPT"),
            compile=False,
        )

    def _stderr(self):
        return "\n".join(self._stderr_tail[-20:]) if self._stderr_tail else "(no stderr output)"

    def prepare(self, frames):
        """A path, one uint8 HWC RGB array, or float32 [3, H, W] / [1, N, 3, H, W] at the engine geometry."""
        if isinstance(frames, (str, Path)):
            from PIL import Image

            with Image.open(frames) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
            rgb = cover_resize(rgb, (self.width, self.height))
        elif isinstance(frames, np.ndarray) and frames.dtype == np.uint8:
            if frames.ndim != 3 or frames.shape[-1] != 3:
                raise ValueError("array input must be one uint8 HWC RGB frame")
            rgb = cover_resize(frames.astype(np.float32), (self.width, self.height))
        else:
            tensor = frames.detach().cpu().numpy() if hasattr(frames, "detach") else np.asarray(frames)
            if tensor.ndim == 3:
                tensor = tensor[None]
            elif tensor.ndim == 5:
                tensor = tensor[0]
            if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3 or \
                    tuple(tensor.shape[-2:]) != (self.height, self.width) or tensor.dtype != np.float32:
                raise ValueError(f"expected float32 [1, 3, {self.height}, {self.width}] at the engine geometry")
            if not (np.isfinite(tensor).all() and tensor.min() >= -1e-6 and tensor.max() <= 1 + 1e-6):
                raise ValueError("expected finite RGB in [0, 1]")
            return np.ascontiguousarray(tensor[0])
        return np.ascontiguousarray(rgb.transpose(2, 0, 1) / 255, dtype=np.float32)

    def _request(self, magic, flag, image=None):
        try:
            self._proc.stdin.write(struct.pack("<II", magic, flag))
            if image is not None:
                self._proc.stdin.write(image.tobytes())
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise RuntimeError(f"GGML engine exited:\n{self._stderr()}")

    def _read_outputs(self):
        head = self._proc.stdout.read(4)
        if len(head) != 4:
            raise RuntimeError(f"GGML engine exited before answering:\n{self._stderr()}")
        outputs = []
        for _ in range(struct.unpack("<I", head)[0]):
            frame, height, width = struct.unpack("<3I", self._proc.stdout.read(12))
            plane = height * width
            values = np.frombuffer(self._proc.stdout.read((9 + 16 + 4 + 2 * plane) * 4), dtype="<f4")
            outputs.append({
                "frame": int(frame),
                "pose_enc": values[:9].copy(),
                "poses_c2w": values[9:25].reshape(4, 4).copy(),
                "intrinsics": values[25:29].copy(),
                "depth": values[29:29 + plane].reshape(height, width).copy(),
                "depth_conf": values[29 + plane:29 + 2 * plane].reshape(height, width).copy(),
            })
        return outputs

    def create_stream(self, *, output_device=None):
        if output_device not in (None, "cpu"):
            raise ValueError("GGML predictions are always decoded on the host: output_device must be cpu")
        if self._stream is not None:
            raise RuntimeError("close the active stream before creating another one")
        self._stream = GGMLStream(self)
        return self._stream

    def warmup(self, paths):
        """Run `paths` through a throw-away stream so the backend kernels are compiled / cached."""
        stream = self.create_stream()
        for index, path in enumerate(paths):
            stream.online(path, persistent=index < self.config.scale_frames)
        stream.close()
        self.metadata["last_warmup"] = {"frames": len(paths), "input_wh": [self.width, self.height]}

    def close(self):
        if self._stream is not None:
            self._stream.close()
        if self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait()
        self._native.depth_head = None


def load_model(checkpoint=None, *, config=None, device="cuda:0", depth=True, width=None, height=None, compile=None, max_frames=None, build=DEFAULT_BUILD,
               threads=None, kv_dtype=None):
    """`lingbot_map2.load_model` signature for the GGML engine.

    `checkpoint` is a GGUF (default: the bf16 conversion, converted from the
    published Hub weights when it is missing); `config`, when given, must be the
    checkpoint JSON whose geometry the GGUF carries. `device` maps `cuda:N` to
    the ggml backend `CUDA{N}`. `depth=False` drops the depth keys from the
    predictions (the engine always computes them); `compile` is accepted for
    API parity and ignored; the geometry and capacity are fixed by the GGUF
    metadata, so differing `width` / `height` / `max_frames` raise.
    """
    if config is not None:
        spec = json.loads(Path(config).read_text())
        if (width, height) != (None, None) and (width, height) != (spec["width"], spec["height"]):
            raise ValueError("the GGML engine runs at the checkpoint geometry of the GGUF")
        if max_frames is not None and max_frames > spec["max_frames"]:
            raise ValueError("max_frames cannot exceed the temporal capacity of the GGUF")
    if device in (None, "cpu"):
        backend = "CPU"
    elif device.startswith("cuda"):
        backend = "CUDA" + (device.split(":")[1] if ":" in device else "0")
    elif device.startswith("vulkan"):
        backend = "Vulkan" + (device.split(":")[1] if ":" in device else "0")
    elif device.startswith(("CUDA", "Vulkan", "CPU")):  # an explicit ggml backend name
        backend = device
    else:
        raise ValueError(f"unsupported device for the GGML engine: {device}")
    model = GGMLModel(resolve_gguf(checkpoint), backend=backend, build=build, threads=threads, kv_dtype=kv_dtype)
    if (width, height) not in ((None, None), (model.width, model.height)):
        raise ValueError(f"the GGUF geometry is {model.width}x{model.height}; the GGML engine cannot resize")
    if max_frames is not None and max_frames > model.config.max_frames:
        raise ValueError("max_frames cannot exceed the temporal capacity of the GGUF")
    model.depth_enabled = depth
    return model


def write_manifest(path, metadata):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv=None):
    """infer.py for the GGML engine: the same NPZ chunks + manifest.json that demo.py consumes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", help="GGUF model (default: the bf16 conversion, converted from the Hub when missing)")
    parser.add_argument("--config", help="checkpoint JSON recorded in the manifest (requires --gguf)")
    parser.add_argument("--build", type=Path, default=DEFAULT_BUILD, help="directory holding lingbot-map2-cli")
    parser.add_argument("--backend", default="CUDA0", help="ggml backend: CUDA0, Vulkan0 or CPU")
    parser.add_argument("--kv-dtype", "--kv_dtype", default=None, choices=["bf16", "f16", "f32"])
    parser.add_argument("--threads", type=int, help="CPU backend threads (default: 4)")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", help="PNG/JPEG folder, natural filename order")
    inputs.add_argument("--image-list", help="ordered JSON list of image paths")
    parser.add_argument("--output", required=True, help="new output directory")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--keyframe-interval", type=int, help="persistent-frame interval after the prefix; default: ceil(N/320)")
    parser.add_argument("--max-frames", type=int, help="committed temporal capacity; must not exceed the GGUF's")
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="accepted for parity with infer.py; the C++ engine needs no compilation")
    args = parser.parse_args(argv)
    if args.config is not None and args.gguf is None:
        parser.error("--config requires --gguf")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    paths = image_paths(args.images, args.image_list)
    model = load_model(args.gguf, config=args.config, device=args.backend, depth=args.depth, width=args.width,
                       height=args.height, max_frames=args.max_frames, build=args.build, threads=args.threads, kv_dtype=args.kv_dtype)
    keyframes = uniform_keyframe_ids(len(paths), prefix=model.config.scale_frames, interval=args.keyframe_interval)
    persistent = set(keyframes)
    required = len(keyframes) + int(len(paths) - 1 not in persistent)
    if model.config.max_frames < required:
        raise ValueError(f"--max-frames must be at least {required} for this keyframe plan")
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        model.metadata,
        checkpoint_config=json.loads(Path(args.config).read_text()) if args.config else None,
        status="running",
        input_count=len(paths),
        image_paths=[str(p) for p in paths],
        persistent_raw_ids=keyframes,
        keyframe_policy="Uniform320" if args.keyframe_interval is None else "fixed_interval",
        keyframe_interval=args.keyframe_interval or (len(paths) + 319) // 320,
        input_wh=[model.width, model.height],
        pose_convention="C2W",
        scene_scale="arbitrary",
        completed_outputs=[],
    )
    manifest = output / "manifest.json"
    write_manifest(manifest, metadata)
    try:
        with model.create_stream() as stream:
            written = 0
            for raw_id, path in enumerate(paths):
                prediction = stream.online(path, persistent=raw_id in persistent)
                if prediction is None:
                    continue
                count = len(prediction["poses_c2w"])
                expected = model.config.scale_frames if written == 0 else 1
                if count != expected or written + count != raw_id + 1:
                    raise RuntimeError("prediction coverage differs from input order")
                prediction["raw_indices"] = np.arange(written, written + count)
                relative = f"{written:06d}_{written + count:06d}.npz"
                np.savez(output / relative, **prediction)
                written += count
                metadata["completed_outputs"].append(relative)
                write_manifest(output / "progress.json", {"written_frames": written, "last_output": relative})
                print(f"Saved {relative}", flush=True)
            if written != len(paths):
                raise RuntimeError("incomplete output coverage")
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_manifest(manifest, metadata)
        raise
    metadata["status"] = "complete"
    write_manifest(manifest, metadata)
    model.close()


if __name__ == "__main__":
    main()
