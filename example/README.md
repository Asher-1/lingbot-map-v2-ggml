# Example sequences

Six ordered image sequences for Online streaming reconstruction. The four original scene
archives contain the full example inputs. KITTI 08 and Oxford Keble College 05
use fixed Uniform320 keyframe selections from their official long-trajectory
benchmarks.

| Sequence | Input frames | Persistent frames with the documented settings |
| --- | ---: | ---: |
| `courthouse` (Courthouse) | 286 | 286 |
| `university` (University) | 324 | 320 |
| `bund` (The Bund / 外滩) | 480 | 320 |
| `apartment` (Apartment / 公寓) | 480 | 320 |
| `kitti08` (KITTI Odometry 08) | 321 | 321 |
| `oxford_keble_college_05` (Oxford Keble College 05) | 320 | 320 |

## Download the four original scenes

The **1,570 images** total **985,781,941 bytes (approximately 0.918 GiB)**.
They are distributed independently in the
[Hugging Face example dataset](https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples).
Image files are not included in the GitHub code repository. These four scenes are packaged
as separate uncompressed TAR archives. Extracting an archive restores
the original images under `example/<scene>/` in manifest order.

Run from the code repository root:

```bash
pip install -U huggingface_hub
hf download robbyant/lingbot-map-v2-examples --repo-type dataset \
    courthouse.tar university.tar bund.tar apartment.tar --local-dir example
(cd example && for scene in courthouse university bund apartment; do tar -xf "$scene.tar" || exit 1; done)
```

The `archives` section of `manifest.json` records the SHA-256 of each TAR.
Each scene lists its images in order with their original dimensions, byte sizes
and SHA-256. To verify the four downloaded archives, run this from `example/`:

```bash
python - <<'PYTHON'
import hashlib
import json
from pathlib import Path

archives = json.loads(Path("manifest.json").read_text())["archives"]
for name in ("courthouse.tar", "university.tar", "bund.tar", "apartment.tar"):
    archive = archives[name]
    digest = hashlib.sha256()
    with open(name, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != archive["sha256"]:
        raise SystemExit(f"Checksum mismatch: {name}")
    print(f"Verified {name}")
PYTHON
```

## Run

Install the visualization dependencies and download the Base Streaming model
as described in the main README, then run:

```bash
python demo.py \
    --checkpoint checkpoints/base-streaming/model_weights.pt \
    --config checkpoints/base-streaming/config.json \
    --images example/courthouse \
    --width 512 --height 288 \
    --mask-sky
```

For the four hosted scenes, replace `courthouse` with the chosen scene name. By default,
`demo.py` caps persistent KV-cache keyframes to `320` (`--num-keyframes 320`): sequences
with up to `320` frames keep every frame, while longer sequences keep the first eight
initialization frames plus `312` uniformly spaced frames. All input frames receive
predictions without non-keyframes entering the KV cache. Inference completes before the
viewer starts.
The viewer uses point size `0.00001`, camera size `0.01`, visibility threshold
`1.5` and downsample factor `10` by default. The checkpoint is downloaded
separately.

## KITTI 08

Download **odometry data set (color)** from the [official KITTI odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) using your registered account. From the code repository root, pass the original ZIP or the extracted `dataset/sequences/08/image_2` directory to the helper:

```bash
python example/prepare_kitti08.py /path/to/data_odometry_color.zip
python demo.py --checkpoint checkpoints/base-streaming/model_weights.pt \
    --config checkpoints/base-streaming/config.json --images example/kitti08 \
    --width 512 --height 288 --keyframe-interval 1 --depth-stride 1
```

The helper copies the 321 PNGs listed in `manifest.json`, checks each SHA-256, and preserves the original six-digit frame names. Natural filename order reproduces the tested Uniform320 selection from the 4,071-frame sequence. Use `--keyframe-interval 1` because these inputs are already keyframes. All 321 produce camera poses and dense depth. With `--depth-stride 1`, the viewer projects every frame into the point cloud.

The Hugging Face example dataset also supplies the helper and manifest independently:

```bash
hf download robbyant/lingbot-map-v2-examples --repo-type dataset \
    prepare_kitti08.py manifest.json --local-dir kitti08-tools
```

KITTI imagery is credited to Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun (*Vision meets Robotics: The KITTI Dataset*, 2013). KITTI lists [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) for its datasets. Obtain the original images through the [official download process](https://www.cvlibs.net/datasets/kitti/user_login.php) under the [KITTI terms of service](https://www.cvlibs.net/datasets/kitti/terms_of_service.php).

## Oxford Keble College 05

Download the 320 selected cam0 PNGs from the [example dataset](https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples/blob/main/oxford_keble_college_05.tar) and run from the code repository root:

```bash
hf download robbyant/lingbot-map-v2-examples --repo-type dataset oxford_keble_college_05.tar --local-dir example
tar -xf example/oxford_keble_college_05.tar -C example
python demo.py --checkpoint checkpoints/base-streaming/model_weights.pt \
    --config checkpoints/base-streaming/config.json --images example/oxford_keble_college_05 \
    --width 512 --height 384 --keyframe-interval 1 --depth-stride 1 --mask-sky
```

The archive preserves the rectified images and original frame IDs selected from the 11,544-frame sequence. Use `--keyframe-interval 1` to predict all 320 input frames and `--depth-stride 1` to project each frame. Full-trajectory benchmark evaluation uses the complete sequence.

To recreate the same example from official data, follow the [Oxford Spires preparation instructions](../benchmark/README.md#oxford-spires) and run:

```bash
python example/prepare_oxford_kc05.py /path/to/oxford_full/keble-college-05/images
```

The helper checks each PNG's byte size and SHA-256 against `manifest.json`. The archive SHA-256 is `0cd0414c9433b383ab9dd362c155bbe11fe59fc179fee6d532ae224ae5f96061`.

The Oxford subset is derived from rectified cam0 images from [The Oxford Spires Dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/) by Yifu Tao et al. (2024). This 320-frame selection is distributed under the original [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Sources

- `courthouse` and `university` are reproduced from the
  [LingBot-Map examples](https://github.com/Robbyant/lingbot-map/tree/b9dd1b1de535e6d36e777fb42b8433c781bfd783/example)
  at commit `b9dd1b1de535e6d36e777fb42b8433c781bfd783`. Refer to the upstream
  project and the code repository's third-party notices for attribution.
- `bund` and `apartment` are example sequences provided by the Robbyant Team.
  Each contains 480 uniformly selected frames from its source video, saved at
  native resolution as JPEG images. The source video files are not included.
