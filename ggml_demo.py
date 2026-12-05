#!/usr/bin/env python3
# Modifications copyright 2026 The Robbyant Team Authors.
"""One-command GGML reconstruction GUI, matching the official demo.py viewer.

Runs the native C++ GGML Online streaming runtime (cpp_ggml, lingbot-map2-cli)
on an image folder while a live viser scene grows frame by frame (point clouds
+ camera frustums + progress), then hands the finished reconstruction to the
exact same `lingbot_map2.vis.PointCloudViewer` the official demo.py uses, so the
final 3D visualization is identical -- only the inference engine differs.

Preprocessing and the streaming contract mirror demo.py as well: frames go
through the official `cover_resize` (AREA cover-resize / centre crop, cv2, no
PyTorch needed), keyframes follow the official `select_demo_keyframes` policy
imported from demo.py (default: the exact 320-frame budget, which keeps every
frame of a sequence of up to 320 frames; `--num-keyframes` and
`--keyframe-interval` override it) and the CLI commits exactly those frames
while every other step is transient. Like `demo.py` / `infer.py`, the weights
come from Hugging Face by default: without `--model` the bf16 GGUF is
converted from the published Safetensors release on first use (that one step
needs torch, gguf, safetensors and huggingface_hub). PyTorch is not required
for inference; only the viewer dependencies (viser, cv2, numpy, PIL) are.

    python3 ggml_demo.py --image_folder example/courthouse
    python3 ggml_demo.py --image_folder example/courthouse --frames 40 --no-streaming_view
    python3 ggml_demo.py --predictions outputs/ggml_run   # viewer of a saved ggml_infer.py run
"""
import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from demo import DEFAULT_DEMO_KEYFRAMES, load_saved_predictions, select_demo_keyframes  # noqa: E402
from ggml_infer import resolve_gguf  # noqa: E402
from lingbot_map2.utils.load_fn import cover_resize, image_paths  # noqa: E402

_LBF3 = 0x4C424633  # per-frame streaming record emitted by lingbot-map2-cli
LBF3_HEADER = 4  # magic, frame index, height, width


def read_gguf_contract(gguf):
    """Geometry and streaming profile the GGUF carries (lingbot-map2.* metadata)."""
    try:
        import gguf as gguf_reader
    except ImportError as error:
        raise SystemExit(f"reading the contract of {gguf} needs the gguf package (pip install gguf)") from error
    reader = gguf_reader.GGUFReader(str(gguf))

    def u32(key):
        return int(reader.get_field(f"lingbot-map2.{key}").parts[-1][0])

    return {key: u32(key) for key in ("width", "height", "scale_frames", "sliding_window", "camera_iterations", "max_frames")}


def read_stream_frame(path: Path):
    """LBF3 per-frame record from lingbot-map2-cli's stream-out directory."""
    try:
        raw = path.read_bytes()
    except (FileNotFoundError, OSError):
        return None
    if len(raw) < LBF3_HEADER * 4:
        return None
    magic, idx, fh, fw = struct.unpack_from("<4I", raw)
    if magic != _LBF3:
        return None
    vals = np.frombuffer(raw, dtype=np.float32, offset=LBF3_HEADER * 4)
    plane = fh * fw
    if vals.size < 9 + 2 * plane + 20:
        return None  # writer still mid-flush; the FRAME line re-checks below
    return {
        "index": idx,
        "height": fh,
        "width": fw,
        "pose_enc": vals[:9].copy(),
        "depth": vals[9 : 9 + plane].reshape(fh, fw).copy(),
        "depth_conf": vals[9 + plane : 9 + 2 * plane].reshape(fh, fw).copy(),
        "c2w": vals[9 + 2 * plane : 9 + 2 * plane + 16].reshape(4, 4).copy(),
        "intrinsics": vals[9 + 2 * plane + 16 : 9 + 2 * plane + 20].copy(),
    }


def load_frames(paths, width, height, bin_path):
    """Official preprocessing (lingbot_map2.utils.load_fn.cover_resize) -> uint8 [N, H, W, 3] display frames.

    The CLI input (float32 [N, 3, H, W] in [0, 1]) is streamed to `bin_path`
    frame by frame, so a long sequence never needs a second float32 copy in RAM.
    """
    frames = []
    with open(bin_path, "wb") as out:
        for path in paths:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
            rgb = cover_resize(rgb, (width, height))
            frames.append(np.rint(rgb).clip(0, 255).astype(np.uint8))
            np.ascontiguousarray(rgb.transpose(2, 0, 1) / 255.0, dtype=np.float32).tofile(out)
    return np.stack(frames)


class StreamingViewer:
    """Live viser scene that grows frame-by-frame while GGML streams.

    A lightweight preview so the reconstruction is watchable during the native
    inference: each completed frame adds its confidence-filtered point cloud
    (depth unprojected with the frame's c2w/intrinsics, exactly the geometry the
    official viewer will show) and a camera frustum, plus progress / ETA text.
    Once inference finishes the server is stopped and the full official
    PointCloudViewer takes over on the same port.
    """

    def __init__(self, port, total_frames, prefix, conf_threshold=1.5, stride=4, point_size=0.00001):
        import viser

        self.total = total_frames
        self.conf_thr = conf_threshold
        self.stride = max(1, int(stride))
        self.point_size = point_size
        self.count = 0
        self.degenerate = 0
        self.t0 = time.time()
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.server.gui.configure_theme(titlebar_content=None, control_layout="collapsible")
        with self.server.gui.add_folder("GGML Online streaming reconstruction"):
            self._status = self.server.gui.add_text("Status", f"warming up ({prefix}-frame prefix)...")
            self._counter = self.server.gui.add_text("Frames", f"0 / {total_frames}")
            self._elapsed = self.server.gui.add_text("Elapsed", "0.0s")
            self._eta = self.server.gui.add_text("ETA", "--")
        self.server.gui.add_button("Fit view to reconstruction").on_click(lambda _: self._fit_view())
        self._last_world = None
        self._cam_mats = []

    @staticmethod
    def _quat_wxyz(R):
        """Rotation matrix (3,3) -> unit quaternion [w, x, y, z]."""
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        return q / (np.linalg.norm(q) or 1.0)

    def _fit_view(self):
        if self._last_world is None or not self._last_world.size:
            return
        center = self._last_world.mean(axis=0)
        radius = max(float(np.linalg.norm(self._last_world - center, axis=1).max()), 1e-3)
        eye = center + np.array([radius, -radius, radius * 0.6])
        for client in list(self.server.get_clients().values()):
            try:
                client.camera.position = eye
                client.camera.look_at = center
            except Exception:
                pass

    def add_frame(self, idx, image_hwc, depth, conf, c2w, intr):
        fx, fy, cx, cy = (float(v) for v in intr)
        H, W = depth.shape
        if not (np.isfinite(depth).all() and np.isfinite(c2w).all() and fx > 0.0 and fy > 0.0):
            # A degenerate frame renders as a frustum only, so one bad frame
            # cannot poison the live scene with NaN points.
            self.degenerate += 1
            if self.degenerate == 1 or self.degenerate % 10 == 0:
                print(f"warning: frame {idx} is degenerate (non-finite depth/pose or zero intrinsics); "
                      f"degenerate frames so far: {self.degenerate}")
        else:
            step = self.stride
            keep = (conf[::step, ::step] > self.conf_thr).reshape(-1)
            ys, xs = np.mgrid[0:H:step, 0:W:step]
            d = depth[::step, ::step]
            R, t = c2w[:3, :3], c2w[:3, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                pts_cam = np.stack([(xs - cx) * d / fx, (ys - cy) * d / fy, d], axis=-1).reshape(-1, 3)
                world = (pts_cam @ R.T + t)[keep]
            colors = image_hwc[::step, ::step].reshape(-1, 3)[keep]
            if world.size == 0 or not np.isfinite(world).all():
                world = np.zeros((0, 3), dtype=np.float32)
                colors = np.zeros((0, 3), dtype=np.uint8)
            self.server.scene.add_point_cloud(
                f"/frames/{idx:05d}", points=world, colors=colors, point_size=self.point_size, point_shape="circle"
            )
            self._last_world = world
        # camera frustum (viser cameras are OpenCV-convention, like the model's c2w)
        scale = 0.05
        if self._cam_mats:
            med = float(np.median([np.linalg.norm(c2w[:3, 3] - m[:3, 3]) for m in self._cam_mats[-5:]]))
            if med > 0:
                scale = med * 0.35
        self._cam_mats.append(c2w)
        try:
            self.server.scene.add_camera_frustum(
                f"/cams/{idx:05d}",
                fov=2.0 * math.atan2(H / 2.0, fy),
                aspect=W / H,
                wxyz=self._quat_wxyz(c2w[:3, :3]),
                position=c2w[:3, 3],
                scale=scale,
                color=(60, 145, 255),
            )
        except Exception:
            pass
        self.count += 1
        elapsed = time.time() - self.t0
        eta = elapsed / self.count * (self.total - self.count)
        self._counter.value = f"{self.count} / {self.total}"
        self._elapsed.value = f"{elapsed:.1f}s"
        self._eta.value = f"{eta / 60.0:.1f} min" if eta >= 90.0 else f"{eta:.0f}s"
        self._status.value = "streaming frames..."
        if self.count in (1, 10, 50, 120):
            self._fit_view()

    def finish(self):
        self._status.value = "done -- switching to the full viewer..."
        try:
            self.server.stop()
        except Exception:
            pass


def run_ggml_inference(args, work, n_frames, height, width, commit, on_frame=None):
    """Run the native CLI on the float32 [N, 3, H, W] frames of `work / "frames.f32"`; return the raw outputs.

    `commit` is the CLI keyframe policy (["--keyframe-interval", N] or
    ["--num-keyframes", K]). Every completed frame is written to a stream
    directory (LBF3) with a `FRAME i/n` line on stdout; with `on_frame`, each
    line triggers the callback with that frame's depth/conf/c2w/intrinsics so
    the caller can render it live. stdout is relayed line-by-line instead of
    being captured, so the console shows progress while the stream runs.
    """
    cli = args.build / "lingbot-map2-cli"
    if not cli.is_file():
        raise SystemExit(f"GGML CLI not found at {cli}; build it first (see cpp_ggml/README.md)")
    if not Path(args.model).is_file():
        raise SystemExit(f"GGUF model not found: {args.model}; convert it with cpp_ggml/scripts/convert_lingbot2.py")
    stream_dir = work / "stream"
    stream_dir.mkdir()
    cmd = [str(cli), str(args.model), str(work / "frames.f32"), args.backend, str(height), str(width),
           str(work / "out.bin"), str(n_frames), str(stream_dir)]
    if args.kv_dtype:
        cmd += ["--kv-dtype", args.kv_dtype]
    cmd += commit
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    err_tail = []
    threading.Thread(target=lambda: err_tail.extend(l.rstrip() for l in proc.stderr), daemon=True).start()
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith("FRAME ") and on_frame is not None:
            try:
                idx = int(line.split()[1].split("/")[0]) - 1
            except (IndexError, ValueError):
                continue
            frame = None
            for _ in range(20):  # the writer flushes before printing, but be safe
                frame = read_stream_frame(stream_dir / f"frame_{idx:04d}.bin")
                if frame is not None:
                    break
                time.sleep(0.05)
            if frame is not None:
                on_frame(frame["index"], frame)
        elif line:
            print(line, flush=True)
    proc.wait()
    if proc.returncode != 0:
        tail = "\n".join(err_tail[-25:] if err_tail else [f"(no stderr output; exit code {proc.returncode})"])
        raise SystemExit(f"GGML inference failed (exit code {proc.returncode}):\n{tail}")
    for line in err_tail:
        if line.startswith("RESULT"):
            print(line, flush=True)
    records = [read_stream_frame(p) for p in sorted(stream_dir.glob("frame_*.bin"))]
    if len(records) != n_frames or any(r is None for r in records) or any(r["index"] != i for i, r in enumerate(records)):
        raise SystemExit(f"ggml engine wrote {len(records)} usable frames of {n_frames}")
    stack = lambda key: np.stack([r[key] for r in records])  # noqa: E731
    return stack("pose_enc"), stack("depth"), stack("c2w"), stack("intrinsics"), stack("depth_conf")


def build_pred_dict(images_u8, depth, c2w, intr, conf):
    """Assemble the exact pred_dict contract of lingbot_map2.vis.PointCloudViewer."""
    n = len(images_u8)
    intrinsic = np.zeros((n, 3, 3), dtype=np.float32)
    intrinsic[:, 0, 0] = intr[:, 0]
    intrinsic[:, 1, 1] = intr[:, 1]
    intrinsic[:, 0, 2] = intr[:, 2]
    intrinsic[:, 1, 2] = intr[:, 3]
    intrinsic[:, 2, 2] = 1.0
    return {
        "images": images_u8,                        # [N, H, W, 3] uint8, as demo.py
        "depth": depth[:, :, :, None],               # [N, H, W, 1]
        "depth_conf": conf,                          # [N, H, W]
        "poses_c2w": c2w,                            # [N, 4, 4] camera-to-world
        "intrinsics": intrinsic,                     # [N, 3, 3]
    }


def main():
    ap = argparse.ArgumentParser(description="GGML Online streaming 3D reconstruction GUI (official viewer)")
    ap.add_argument("--images", "--image_folder", type=str, default=None,
                    help="naturally ordered RGB folder (default: example/courthouse)")
    ap.add_argument("--image-list", "--image_list", help="ordered JSON list of RGB paths")
    ap.add_argument("--predictions", help="complete output folder of ggml_infer.py / infer.py: open its viewer without inference")
    ap.add_argument("--frames", type=int, default=0, help="0 = all frames in the folder")
    ap.add_argument("--model", type=str, default=None,
                    help="GGUF model (default: the bf16 conversion, converted from the published Hub weights when missing)")
    ap.add_argument("--build", type=Path, default=ROOT / "cpp_ggml/build-cuda")
    ap.add_argument("--backend", type=str, default="CUDA0")
    ap.add_argument("--kv-dtype", "--kv_dtype", type=str, default=None, choices=["bf16", "f16", "f32"],
                    help="cache dtype of the native engine (default: its own, bf16)")
    ap.add_argument("--config", type=Path, default=None,
                    help="checkpoint JSON to cross-check against the GGUF geometry (default: the GGUF metadata alone)")
    ap.add_argument("--width", type=int, help="assert the GGUF input width")
    ap.add_argument("--height", type=int, help="assert the GGUF input height")
    keyframe_policy = ap.add_mutually_exclusive_group()
    keyframe_policy.add_argument("--num-keyframes", "--num_keyframes", type=int,
                                  help=f"exact persistent keyframe budget, the default policy of demo.py ({DEFAULT_DEMO_KEYFRAMES} when unset)")
    keyframe_policy.add_argument("--keyframe-interval", "--keyframe_interval", type=int,
                                  help="fixed persistent-frame interval after the prefix (overrides the default policy)")
    ap.add_argument("--max-frames", "--max_frames", type=int,
                    help="committed temporal capacity (default: the checkpoint's max_frames)")
    # Viewer parameters, aligned with demo.py
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--conf-threshold", "--conf_threshold", type=float, default=1.5)
    ap.add_argument("--downsample-factor", "--downsample_factor", type=int, default=10)
    ap.add_argument("--point-size", "--point_size", type=float, default=0.00001)
    ap.add_argument("--camera-size", "--camera_size", type=float, default=0.01)
    ap.add_argument("--depth-stride", "--depth_stride", type=int, default=1)
    ap.add_argument("--mask-sky", "--mask_sky", action="store_true",
                    help="zero the depth confidence of sky pixels (official onnxruntime skyseg, as demo.py)")
    ap.add_argument("--sky-cpu", "--sky_cpu", action="store_true",
                    help="run ONNX sky segmentation on CPU instead of GPU when GPU memory is limited (significantly slower, especially on long sequences)")
    ap.add_argument("--sky-model", "--sky_model", help="skyseg.onnx; downloaded to ~/.cache/lingbot-map2/skyseg.onnx if omitted")
    ap.add_argument("--sky-mask-dir", "--sky_mask_dir", help="optional directory for cached sky masks")
    ap.add_argument("--sky-mask-visualization-dir", "--sky_mask_visualization_dir",
                    help="optional directory to save original | mask | overlay previews")
    # Live streaming view during the native inference run.
    ap.add_argument("--streaming_view", action=argparse.BooleanOptionalAction, default=True,
                    help="grow a live viser scene (point clouds + frustums) while the native runtime streams")
    ap.add_argument("--stream_stride", type=int, default=4, help="point-cloud decimation for the live view")
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error("port must be between 1 and 65535")
    if args.predictions and any((args.images, args.image_list, args.frames, args.num_keyframes, args.keyframe_interval, args.max_frames)):
        ap.error("--predictions uses the saved run's images and configuration")
    if args.num_keyframes is not None and args.num_keyframes < 1:
        ap.error("--num-keyframes must be positive")
    if args.keyframe_interval is not None and args.keyframe_interval < 1:
        ap.error("--keyframe-interval must be positive")

    if not args.predictions:
        # The GGUF carries the geometry contract; the engine refuses anything else.
        model = resolve_gguf(args.model)
        args.model = str(model)
        contract = read_gguf_contract(model)
        width, height = contract["width"], contract["height"]
        prefix, max_frames = contract["scale_frames"], contract["max_frames"]
        if args.config is not None:
            spec = json.loads(args.config.read_text())
            if (spec["width"], spec["height"]) != (width, height):
                ap.error(f"--config describes {spec['width']}x{spec['height']} but {model.name} runs at {width}x{height}")
        if (args.width, args.height) != (None, None) and (args.width, args.height) != (width, height):
            ap.error(f"{model.name} runs at {width}x{height}; convert a {args.width}x{args.height} GGUF with "
                     f"cpp_ggml/scripts/convert_lingbot2.py --width {args.width} --height {args.height}")
        if args.max_frames is not None and args.max_frames > max_frames:
            ap.error(f"--max-frames cannot exceed the checkpoint's max_frames={max_frames}")

    folder = args.images
    if not (folder or args.image_list or args.predictions):
        folder = "example/courthouse"  # the bundled official scene, as run_gui.sh
    stream = None
    if args.predictions:
        print(f"Loading the saved predictions of {args.predictions}")
        pred_dict, str_paths = load_saved_predictions(args.predictions)
    else:
        paths = image_paths(folder, args.image_list)
        if args.frames > 0:
            paths = paths[: args.frames]
        try:
            keyframes = select_demo_keyframes(len(paths), prefix=prefix, num_keyframes=args.num_keyframes,
                                               keyframe_interval=args.keyframe_interval)
        except ValueError as error:
            ap.error(str(error))
        # demo.py: the last frame must commit too, otherwise its predictions are transient.
        required = len(keyframes) + int(len(paths) - 1 not in keyframes)
        if (args.max_frames if args.max_frames is not None else max_frames) < required:
            ap.error(f"--max-frames must be at least {required} for these keyframes")
        budget = args.num_keyframes if args.num_keyframes is not None else DEFAULT_DEMO_KEYFRAMES
        commit = (["--keyframe-interval", str(args.keyframe_interval)] if args.keyframe_interval is not None
                 else ["--num-keyframes", str(budget)])
        policy = f"interval {args.keyframe_interval}" if args.keyframe_interval is not None else f"exact budget {budget}"
        str_paths = [str(p) for p in paths]

        if args.streaming_view:
            try:
                stream = StreamingViewer(args.port, len(paths), prefix, args.conf_threshold, args.stream_stride, args.point_size)
                print(f"Live streaming view: http://localhost:{args.port} (point clouds and frustums appear as frames complete)")
            except Exception as exc:
                print(f"streaming view unavailable ({exc}); falling back to console progress")
                stream = None

        with tempfile.TemporaryDirectory(prefix="ggml-demo-") as tmp:
            print(f"Loading {len(paths)} frames from {folder or args.image_list} -> {width}x{height} (WxH)")
            images_u8 = load_frames(paths, width, height, Path(tmp) / "frames.f32")  # demo.py display frames
            print(f"Keyframes: {len(keyframes)} persistent frames of {len(paths)} ({policy})")
            print("Running native GGML inference (Online streaming)...")
            try:
                def on_frame(idx, frame):
                    if stream is not None:
                        stream.add_frame(idx, images_u8[idx], frame["depth"], frame["depth_conf"], frame["c2w"], frame["intrinsics"])

                pose_enc, depth, c2w, intr, conf = run_ggml_inference(
                    args, Path(tmp), len(paths), height, width, commit, on_frame=on_frame if stream else None
                )
            except SystemExit:
                if stream is not None:
                    stream.finish()
                raise
        if stream is not None:
            stream.finish()
            time.sleep(0.5)  # let the OS release the port for the official viewer

        print(f"Reconstructed {len(images_u8)} frames; pose_enc[0]={np.round(pose_enc[0], 4)}")
        pred_dict = build_pred_dict(images_u8, depth, c2w, intr, conf)

    try:
        from lingbot_map2.vis import PointCloudViewer
    except ImportError as error:
        raise SystemExit(f"viewer import failed ({error}); install with: pip install -e '.[vis]'")

    viewer = PointCloudViewer(
        pred_dict=pred_dict,
        host=args.host,
        port=args.port,
        point_size=args.point_size,
        camera_size=args.camera_size,
        vis_threshold=args.conf_threshold,
        downsample_factor=args.downsample_factor,
        depth_stride=args.depth_stride,
        mask_sky=args.mask_sky,
        sky_cpu=args.sky_cpu,
        image_folder=folder,
        image_paths=str_paths,
        skyseg_model_path=args.sky_model,
        sky_mask_dir=args.sky_mask_dir,
        sky_mask_visualization_dir=args.sky_mask_visualization_dir,
    )
    print(f"Open http://{args.host}:{viewer.server.get_port()} in your browser.", flush=True)
    print("Finished. The viewer stays open; press Ctrl+C to exit.", flush=True)
    try:
        viewer.run()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
