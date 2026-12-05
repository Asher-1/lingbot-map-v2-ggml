#!/usr/bin/env bash
# Copyright 2026 The Robbyant Team Authors.
# One-command 3D reconstruction GUI, for either inference engine.
#
# Both engines open the same official viser viewer (lingbot_map2.vis.PointCloudViewer)
# with the same preprocessing (official cover_resize to the checkpoint geometry,
# 512x288 for base-streaming) and the same Online streaming contract (8-frame
# prefix, sliding window 64, demo.py's keyframe policy: the exact 320-frame
# budget by default, --keyframe-interval / --num-keyframes to override), so the
# two reconstructions are directly comparable -- only the inference engine differs.
#
# Engines:
#   --engine ggml     native C++ GGML runtime (cpp_ggml, no PyTorch needed);
#                     a live viser view grows the reconstruction frame by frame
#                     during inference, then the official viewer takes over
#   --engine pytorch  official PyTorch pipeline (demo.py); without a local
#                     checkpoint it loads the published weights from Hugging Face
#   --engine auto     pick per what this machine has: the checkpoint plus a torch
#                     environment -> pytorch; otherwise ggml            [default]
#
# Usage:
#   bash run_gui.sh                                             # auto engine, courthouse
#   bash run_gui.sh --engine ggml --image_folder example/courthouse --frames 40
#   bash run_gui.sh --engine pytorch --image_folder example/courthouse
#   bash run_gui.sh --engine ggml --kv-dtype f32                 # exact F32 cache
#   bash run_gui.sh --engine ggml --gguf cpp_ggml/models/gguf/lingbot-map2-base-streaming-f16.gguf
#   bash run_gui.sh --engine ggml --predictions outputs/ggml_run   # viewer of a saved ggml_infer.py run
#   bash run_gui.sh --engine pytorch --low-vram                  # CPU-offloaded KV cache (official demo.py)
#   PYTHON=/path/to/python bash run_gui.sh --engine pytorch --mask-sky
#
# The example scenes are not in the git repository: download them first (see
# example/README.md), or point --image_folder at any ordered RGB folder.
#
# Flags pass through to demo.py / ggml_demo.py unchanged (--frames is translated
# to demo.py's --max-frames-free spelling: demo.py has no frame limit flag, so
# --frames N slices the folder through a temporary image list).
#
# GGML defaults: --backend CUDA0 when a build-cuda exists, else CPU (built on
# first run); the bf16 GGUF (checkpoint dtype) when it exists, else f16. A
# missing default GGUF is converted from the published Hub weights by
# ggml_demo.py on first use (like demo.py fetches them by default).
# Override via --backend / --gguf or the GGML_MODEL / GGML_BUILD env vars.
#
# Env overrides: PYTHON, GGML_MODEL, GGML_BUILD, LINGBOT_CKPT.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

ENGINE=auto
GGUF_FLAG=""
EXACT=0
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --engine) ENGINE="${2:-}"; shift 2 ;;
    --engine=*) ENGINE="${1#*=}"; shift ;;
    --gguf) GGUF_FLAG="${2:-}"; shift 2 ;;
    --gguf=*) GGUF_FLAG="${1#*=}"; shift ;;
    --exact) EXACT=1; shift ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
case "$ENGINE" in
  ggml|pytorch|auto) ;;
  *) echo "error: --engine must be 'ggml', 'pytorch' or 'auto' (got '$ENGINE')" >&2; exit 2 ;;
esac

# ----------------------------------------------------------------------------
# Interpreter discovery: explicit PYTHON wins, then the project venv, then the
# system interpreters, then every conda-flavour env on this machine.
# ----------------------------------------------------------------------------
PYTHON_CANDIDATES=(${PYTHON:+"$PYTHON"})
[ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ] && PYTHON_CANDIDATES+=("$VIRTUAL_ENV/bin/python")
[ -x "$ROOT/.venv/bin/python" ] && PYTHON_CANDIDATES+=("$ROOT/.venv/bin/python")
PYTHON_CANDIDATES+=(python3 python)
for base in "$HOME"/*conda*/envs/* "$HOME"/envs/*; do
  [ -x "$base/bin/python" ] && PYTHON_CANDIDATES+=("$base/bin/python")
done

GGML_MODULES="numpy, PIL, cv2, viser"
PT_MODULES="numpy, PIL, cv2, viser, torch"

probe_python () { # $1 = modules expression; sets PYTHON_BIN
  PYTHON_BIN=""
  for cand in "${PYTHON_CANDIDATES[@]}"; do
    if command -v "$cand" > /dev/null 2>&1 || [ -x "$cand" ]; then
      if "$cand" -c "import $1" > /dev/null 2>&1; then PYTHON_BIN="$cand"; return 0; fi
    fi
  done
  return 1
}

# ----------------------------------------------------------------------------
# PyTorch checkpoint discovery (official engine): explicit env, then the
# checkpoints/ folder shipped by download_model.py, then the repository root.
# ----------------------------------------------------------------------------
find_ckpt () {
  [ -n "${LINGBOT_CKPT:-}" ] && [ -f "$LINGBOT_CKPT" ] && { CKPT="$LINGBOT_CKPT"; return 0; }
  local i=-1 a
  for a in ${ARGS[@]+"${ARGS[@]}"}; do
    i=$((i+1))
    if [ "$a" = "--checkpoint" ] || [ "$a" = "--model_path" ]; then
      [ $((i+1)) -lt ${#ARGS[@]} ] && [ -f "${ARGS[$((i+1))]}" ] && { CKPT="${ARGS[$((i+1))]}"; return 0; }
    fi
    case "$a" in --checkpoint=*|--model_path=*) [ -f "${a#*=}" ] && { CKPT="${a#*=}"; return 0; } ;; esac
  done
  local f
  for f in "$ROOT"/checkpoints/*/model_weights.pt "$ROOT"/checkpoints/*.pt "$ROOT"/lingbot-map2*.pt; do
    [ -f "$f" ] && { CKPT="$f"; return 0; }
  done
  return 1
}
has_arg () { # $1 = flag (either spelling)
  local a
  for a in ${ARGS[@]+"${ARGS[@]}"}; do
    case "$a" in "$1"|"$1="*) return 0 ;; esac
  done
  return 1
}

resolve_engine () {
  case "$ENGINE" in
    ggml|pytorch) RESOLVED="$ENGINE"; return 0 ;;
  esac
  # auto: prefer the official PyTorch pipeline when this machine can run it
  if find_ckpt && probe_python "$PT_MODULES"; then
    RESOLVED=pytorch
  else
    RESOLVED=ggml
  fi
}

resolve_engine
if [ "$ENGINE" = auto ]; then
  echo "Engine: $RESOLVED (auto-detected; force one with --engine ggml|pytorch)"
else
  RESOLVED="$ENGINE"
  echo "Engine: $RESOLVED"
fi

# ----------------------------------------------------------------------------
# Interpreter resolution for the chosen engine. The viewer extras are small
# enough to auto-install when only those are missing; torch is NOT
# auto-installed (multi-GB) -- print the official pointer instead.
# ----------------------------------------------------------------------------
if [ "$RESOLVED" = pytorch ]; then
  if ! probe_python "$PT_MODULES"; then
    for cand in "${PYTHON_CANDIDATES[@]}"; do
      if command -v "$cand" > /dev/null 2>&1 || [ -x "$cand" ]; then
        if "$cand" -c "import numpy, PIL, cv2, torch" > /dev/null 2>&1; then
          echo "Installing viewer dependencies (viser, trimesh) into $cand..."
          "$cand" -m pip install --quiet viser trimesh && probe_python "$PT_MODULES" && break
        fi
      fi
    done
  fi
  if [ -z "$PYTHON_BIN" ]; then
    echo "error: no python satisfying '$PT_MODULES' found for the PyTorch engine." >&2
    echo "  Install the official environment first:  pip install -e '.[vis]'" >&2
    echo "  Then rerun with: PYTHON=/path/to/python bash run_gui.sh --engine pytorch" >&2
    echo "  (or use --engine ggml, which needs no torch)" >&2
    exit 1
  fi
else
  if ! probe_python "$GGML_MODULES"; then
    for cand in "${PYTHON_CANDIDATES[@]}"; do
      if command -v "$cand" > /dev/null 2>&1 || [ -x "$cand" ]; then
        if "$cand" -c "import numpy, PIL, cv2" > /dev/null 2>&1; then
          echo "Installing viewer dependencies (viser, trimesh) into $cand..."
          "$cand" -m pip install --quiet viser trimesh && probe_python "$GGML_MODULES" && break
        fi
      fi
    done
  fi
  if [ -z "$PYTHON_BIN" ]; then
    echo "error: no python satisfying '$GGML_MODULES' found. Install first:" >&2
    echo "  pip install viser trimesh opencv-python    # viewer only, into any python" >&2
    echo "Then rerun with: PYTHON=/path/to/python bash run_gui.sh --engine ggml" >&2
    exit 1
  fi
fi
echo "Using Python: $PYTHON_BIN"

# Default to the bundled official scene when the caller did not pick one.
case " ${ARGS[*]-} " in *" --image_folder "*|*" --images "*|*" --image-list "*|*" --predictions "*) ;;
  *) ARGS+=(--image_folder example/courthouse) ;;
esac

if [ "$RESOLVED" = pytorch ]; then
  CKPT=""
  if find_ckpt; then
    echo "Checkpoint: $CKPT"
    [ "$EXACT" = 1 ] && echo "note: --exact ignored (the PyTorch engine always runs its own cache dtype)"
    # demo.py looks for <checkpoint>.json; download_model.py ships config.json
    # next to model_weights.pt, so point at it unless the caller chose one.
    if ! has_arg --config; then
      if [ -f "${CKPT%.pt}.json" ]; then ARGS+=(--config "${CKPT%.pt}.json")
      elif [ -f "$(dirname "$CKPT")/config.json" ]; then ARGS+=(--config "$(dirname "$CKPT")/config.json")
      fi
    fi
  else
    echo "No local checkpoint: demo.py loads the published weights from Hugging Face (the first run downloads them)."
  fi
  if ! "$PYTHON_BIN" -c "import torch; assert torch.cuda.is_available()" > /dev/null 2>&1; then
    echo "warning: CUDA is not available to this python - the PyTorch engine will run on CPU (very slow)." >&2
  fi
  # demo.py has no frame-limit flag: honour --frames N by handing it an ordered
  # image list of the first N frames (its --image-list input replaces --images).
  [ -n "$GGUF_FLAG" ] && echo "warning: --gguf ignored by the PyTorch engine" >&2
  SLICE_LIST="" FOLDER=""
  i=-1
  for a in ${ARGS[@]+"${ARGS[@]}"}; do
    i=$((i+1))
    case "$a" in
      --frames) [ $((i+1)) -lt ${#ARGS[@]} ] && SLICE_LIST="${ARGS[$((i+1))]}" ;;
      --frames=*) SLICE_LIST="${a#*=}" ;;
      --images|--image_folder) [ $((i+1)) -lt ${#ARGS[@]} ] && FOLDER="${ARGS[$((i+1))]}" ;;
      --images=*|--image_folder=*) FOLDER="${a#*=}" ;;
    esac
  done
  if [ -n "$SLICE_LIST" ]; then
    [ -n "$FOLDER" ] || { echo "error: --frames needs an image folder for the PyTorch engine" >&2; exit 2; }
    LIST="$(mktemp -t lingbot_frames_XXXXXX.json)"
    "$PYTHON_BIN" - "$FOLDER" "$SLICE_LIST" "$LIST" <<'PY'
import json, sys
from lingbot_map2.utils import load_fn
folder, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
json.dump([str(p) for p in load_fn.image_paths(folder, None)[:n]], open(out, "w"))
PY
    # replace the folder argument by the list and drop --frames
    out=(); i=0; n=${#ARGS[@]}
    while [ $i -lt $n ]; do
      a="${ARGS[$i]}"
      case "$a" in
        --frames) i=$((i+2)); continue ;;
        --frames=*) i=$((i+1)); continue ;;
        --images|--image_folder) out+=(--image-list "$LIST"); i=$((i+2)); continue ;;
        --images=*|--image_folder=*) out+=(--image-list "$LIST"); i=$((i+1)); continue ;;
      esac
      out+=("$a"); i=$((i+1))
    done
    ARGS=("${out[@]}")
  fi
  if [ -n "$CKPT" ]; then
    exec "$PYTHON_BIN" "$ROOT/demo.py" --checkpoint "$CKPT" "${ARGS[@]}"
  fi
  exec "$PYTHON_BIN" "$ROOT/demo.py" "${ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# GGML engine: resolve the model and the build directory for the requested
# backend (build-<name> when it exists, otherwise build it on first run).
# ----------------------------------------------------------------------------
MODEL="${GGML_MODEL:-}"
[ -n "$GGUF_FLAG" ] && MODEL="$GGUF_FLAG"
if [ -z "$MODEL" ]; then
  for f in "$ROOT"/cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf \
           "$ROOT"/cpp_ggml/models/gguf/lingbot-map2-base-streaming-f16.gguf; do
    [ -f "$f" ] && { MODEL="$f"; break; }
  done
fi
[ -n "$MODEL" ] || MODEL="$ROOT/cpp_ggml/models/gguf/lingbot-map2-base-streaming-bf16.gguf"
MODEL_ARGS=()
if [ -f "$MODEL" ]; then
  MODEL_ARGS=(--model "$MODEL")
else
  echo "GGUF not found: ggml_demo.py converts the published Hub weights on first use"
  echo "  (or run: python cpp_ggml/scripts/convert_lingbot2.py --hub $MODEL)"
fi

# Backend default: CUDA0 when a CUDA build exists, else CPU. An explicit
# --backend always wins.
BACKEND="CPU"
[ -f "$ROOT/cpp_ggml/build-cuda/lingbot-map2-cli" ] && BACKEND="CUDA0"
i=-1
for a in ${ARGS[@]+"${ARGS[@]}"}; do
  i=$((i+1))
  if [ "$a" = "--backend" ] && [ $((i+1)) -lt ${#ARGS[@]} ]; then BACKEND="${ARGS[$((i+1))]}"; fi
  case "$a" in --backend=*) BACKEND="${a#*=}" ;; esac
done
BUILD="${GGML_BUILD:-}"
if [ -z "$BUILD" ]; then
  case "$BACKEND" in
    CUDA*|cuda*) [ -f "$ROOT/cpp_ggml/build-cuda/lingbot-map2-cli" ] && BUILD="$ROOT/cpp_ggml/build-cuda" ;;
    *)           [ -f "$ROOT/cpp_ggml/build-cpu/lingbot-map2-cli" ] && BUILD="$ROOT/cpp_ggml/build-cpu" ;;
  esac
  [ -n "$BUILD" ] || BUILD="$ROOT/cpp_ggml/build-cuda"
fi
if [ ! -f "$BUILD/lingbot-map2-cli" ]; then
  echo "Building the native GGML runtime (first run)..."
  CMAKE_FLAGS=(-DCMAKE_BUILD_TYPE=Release)
  case "$BACKEND" in
    CUDA*|cuda*)
      export PATH="/usr/local/cuda/bin:$PATH"
      CMAKE_FLAGS+=(-DLINGBOT_GGML_CUDA=ON) ;;
    *) CMAKE_FLAGS+=() ;;
  esac
  cmake -S "$ROOT/cpp_ggml" -B "$BUILD" "${CMAKE_FLAGS[@]}"
  cmake --build "$BUILD" --parallel 8
fi
echo "GGUF: $MODEL"
echo "Build: $BUILD ($BACKEND)"

# --exact: run with the exact F32 KV cache (--kv-dtype f32) instead of the
# default bf16 one that mirrors the Python engine's paged cache.
EXTRA_ARGS=()
[ "$EXACT" = 1 ] && EXTRA_ARGS+=(--kv-dtype f32)
exec "$PYTHON_BIN" "$ROOT/ggml_demo.py" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} --build "$BUILD" --backend "$BACKEND" "${EXTRA_ARGS[@]}" "${ARGS[@]}"
