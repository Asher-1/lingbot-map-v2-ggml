#!/usr/bin/env bash
# Re-measure the headline speed/memory table with the current binaries
# (five Vulkan fusions + the two CUDA fusions, one squashed commit on lingbot-v1.1.1, engine rebuilt).
set -e
cd /home/asher/develop/code/dl/lingbot-map-v2-ggml
PY=/home/asher/anaconda3/envs/python3.12/bin/python
B=cpp_ggml/benchmarks
IMG=../lingbot-map-ggml/example/courthouse
# f32 is not kept on disk (regenerate with convert_lingbot2.py --outtype f32
# and add it here to reproduce its archived rows); a missing GGUF is skipped.
TYPES="bf16 f16 q8_0 q6_k q8_0-f16h"

# archive the previous headline (mixed vintage) before overwriting
for ext in csv md png; do
  cp "$B/inference_speed.$ext" "$B/inference_speed_prev.$ext"
done

echo "=== Vulkan0 ==="
$PY cpp_ggml/scripts/run_benchmarks.py --build cpp_ggml/build-vulkan \
    --backends Vulkan0 --types $TYPES --image_folder "$IMG" --frames 64 \
    --name inference_speed_vulkan

echo "=== CUDA0 + PyTorch eager + merged Vulkan ==="
$PY cpp_ggml/scripts/run_benchmarks.py --build cpp_ggml/build-cuda \
    --backends CUDA0 --types $TYPES --image_folder "$IMG" --frames 64 \
    --pytorch-checkpoint checkpoints/base-streaming/model_weights.pt \
    --extra-csv "$B/inference_speed_vulkan.csv" --name inference_speed

echo "=== PyTorch compile row ==="
$PY cpp_ggml/scripts/benchmark_pytorch.py checkpoints/base-streaming/model_weights.pt \
    "$IMG" --frames 64 --compile > outputs/pt-compile-result.txt 2>outputs/pt-compile-err.txt
grep "^RESULT" outputs/pt-compile-result.txt

echo "=== merge compile row + regenerate md/png ==="
$PY - <<'EOF'
import csv, importlib.util, sys
from pathlib import Path
root = Path("/home/asher/develop/code/dl/lingbot-map-v2-ggml")
spec = importlib.util.spec_from_file_location("rb", root / "cpp_ggml/scripts/run_benchmarks.py")
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
fields = None
for line in (root / "outputs/pt-compile-result.txt").read_text().splitlines():
    if line.startswith("RESULT"):
        fields = dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
assert fields, "no RESULT line from benchmark_pytorch --compile"
csv_path = root / "cpp_ggml/benchmarks/inference_speed.csv"
rows = list(csv.DictReader(csv_path.open(newline="")))
rows = [r for r in rows if r["weights"] != "bf16-autocast+compile"]
row = {"engine": "pytorch", "backend": fields.get("backend", "cuda"),
       "weights": "bf16-autocast+compile", "kv": "bf16"}
row.update({c: fields.get(c, "") for c in rb.COLUMNS if c not in row})
rows.append(row)
with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rb.COLUMNS, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
(root / "cpp_ggml/benchmarks/inference_speed.md").write_text(rb.markdown(rows) + "\n")
rb.plot(rows, root / "cpp_ggml/benchmarks/inference_speed.png")
print(f"headline regenerated: {len(rows)} rows")
EOF
echo "=== done ==="