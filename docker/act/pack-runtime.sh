#!/usr/bin/env bash
set -euo pipefail

# Package the already-validated ACT Conda environment for the bootstrap image.
# Usage: docker/act/pack-runtime.sh [output-directory]
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:-$script_dir/runtime}"
prefix="${ACT_CONDA_PREFIX:?Set ACT_CONDA_PREFIX to the verified ACT Conda environment}"
pack_tool="${CONDA_PACK_BIN:-$(command -v conda-pack || true)}"

test -x "$prefix/bin/python" || { echo "ACT Python not found: $prefix/bin/python" >&2; exit 1; }
test -x "$pack_tool" || { echo "conda-pack not found: $pack_tool" >&2; exit 1; }
"$prefix/bin/python" - <<'PY'
import importlib

required = ("torch", "torchvision", "yaml", "numpy", "pandas", "pyarrow", "PIL", "accelerate", "einops", "scipy")
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:
        raise SystemExit(f"ACT runtime cannot import {name}: {exc}") from exc
PY

mkdir -p "$output_dir"
output_dir="$(realpath "$output_dir")"
if [[ -e "$output_dir/act-runtime.tar.gz" || -e "$output_dir/act-runtime.tar.gz.sha256" ]]; then
  echo "Output files already exist in $output_dir; choose a new output directory" >&2
  exit 1
fi
staging="$(mktemp -d "$output_dir/.act-runtime-pack.XXXXXXXX")"
cleanup() { rm -rf "$staging"; }
trap cleanup EXIT
"$pack_tool" --prefix "$prefix" --ignore-editable-packages --output "$staging/act-runtime.tar.gz"
(cd "$staging" && sha256sum act-runtime.tar.gz > act-runtime.tar.gz.sha256)
mv "$staging/act-runtime.tar.gz" "$output_dir/act-runtime.tar.gz"
mv "$staging/act-runtime.tar.gz.sha256" "$output_dir/act-runtime.tar.gz.sha256"
printf 'Created %s and %s\n' "$output_dir/act-runtime.tar.gz" "$output_dir/act-runtime.tar.gz.sha256"
