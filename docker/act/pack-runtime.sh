#!/usr/bin/env bash
set -euo pipefail

# Package the already-validated ACT Conda environment for the bootstrap image.
# Usage: docker/act/pack-runtime.sh [output-directory]
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:-$script_dir/runtime}"
prefix="${ACT_CONDA_PREFIX:-/root/miniconda3/envs/dobot-nexus}"
pack_tool="${CONDA_PACK_BIN:-/root/noah/files/pert-runtime/pack-tools/bin/conda-pack}"

test -x "$prefix/bin/python" || { echo "ACT Python not found: $prefix/bin/python" >&2; exit 1; }
test -x "$pack_tool" || { echo "conda-pack not found: $pack_tool" >&2; exit 1; }
"$prefix/bin/python" - <<'PY'
import importlib.util
required = ("accelerate", "boto3", "cv2", "einops", "numpy", "omegaconf", "pyarrow", "scipy", "torch", "torchvision", "yaml")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Install missing runtime packages before packing: " + ", ".join(missing))
PY

mkdir -p "$output_dir"
output_dir="$(realpath "$output_dir")"
rm -f "$output_dir/act-runtime.tar.gz" "$output_dir/act-runtime.tar.gz.sha256"
"$pack_tool" --prefix "$prefix" --ignore-editable-packages --output "$output_dir/act-runtime.tar.gz"
(cd "$output_dir" && sha256sum act-runtime.tar.gz > act-runtime.tar.gz.sha256)
printf 'Created %s and %s\n' "$output_dir/act-runtime.tar.gz" "$output_dir/act-runtime.tar.gz.sha256"
