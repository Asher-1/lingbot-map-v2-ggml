"""Extract the fixed Oxford Keble College 05 example from preprocessed Oxford Spires images."""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path


def _resolve_images_dir(source: Path) -> Path:
    if (source / "images").is_dir():
        return source / "images"
    if (source / "keble-college-05" / "images").is_dir():
        return source / "keble-college-05" / "images"
    if source.is_dir():
        return source
    raise ValueError(
        "Expected the preprocessed keble-college-05/images directory "
        f"(or its parent directory): {source}"
    )


def prepare(source: Path, output: Path):
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    scene = next(
        scene
        for scene in manifest["scenes"]
        if scene["name"] == "oxford_keble_college_05"
    )
    frames = scene["files"]
    names = [f"{frame['frame_id']:06d}.png" for frame in frames]
    if (
        len(names) != 320
        or names != sorted(set(names))
        or any(not re.fullmatch(r"[0-9]{6}\.png", name) for name in names)
        or any(
            frame["file"] != f"oxford_keble_college_05/{name}"
            for frame, name in zip(frames, names)
        )
    ):
        raise ValueError("Invalid Oxford Keble College 05 frame manifest")
    if output.exists():
        if not output.is_dir() or {p.name for p in output.iterdir()} != set(names):
            raise ValueError(
                f"Choose a new output directory or an exact existing example: {output}"
            )
        for name, frame in zip(names, frames):
            verify((output / name).read_bytes(), frame)
        return

    images_dir = _resolve_images_dir(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "oxford_keble_college_05"
        staged.mkdir()
        for name, frame in zip(names, frames):
            image_path = images_dir / name
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Missing Oxford Keble College 05 frame: {image_path}"
                )
            data = image_path.read_bytes()
            verify(data, frame)
            (staged / name).write_bytes(data)
        staged.rename(output)


def verify(data: bytes, frame: dict):
    if (
        len(data) != frame["bytes"]
        or hashlib.sha256(data).hexdigest() != frame["sha256"]
    ):
        raise ValueError(f"Image differs from the tested frame: {frame['file']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="preprocessed Oxford Spires keble-college-05/images directory (or parent directory)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "oxford_keble_college_05",
    )
    args = parser.parse_args()
    prepare(args.source, args.output)
    print(f"Verified 320 ordered Oxford Keble College 05 images in {args.output}")
