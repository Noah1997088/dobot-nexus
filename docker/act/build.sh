#!/usr/bin/env bash
set -euo pipefail

# Build a minimal temporary Docker context, so the repository can be built
# without relying on an untracked parent-directory .dockerignore.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
act_source="${ACT_SOURCE_ROOT:-$repo_root/../dodotnexus}"
image="${ACT_IMAGE:-dobot-nexus-act:dev}"
runtime_dir="$script_dir/runtime"
service_ref="${ACT_SERVICE_REF:-service}"

test -d "$act_source" || { echo "ACT source not found: $act_source" >&2; exit 1; }
test -f "$runtime_dir/act-runtime.tar.gz" || { echo "Run pack-runtime.sh first." >&2; exit 1; }
test -f "$runtime_dir/act-runtime.tar.gz.sha256" || { echo "Missing runtime checksum." >&2; exit 1; }
actual_ref="$(git -C "$repo_root" branch --show-current)"
test "$actual_ref" = "$service_ref" || {
  echo "Refusing to build: dobot-nexus is on '$actual_ref', expected '$service_ref'." >&2
  echo "Switch explicitly with: git -C $repo_root switch $service_ref" >&2
  exit 1
}
service_commit="$(git -C "$repo_root" rev-parse HEAD)"
train_ref="$(git -C "$act_source" branch --show-current 2>/dev/null || true)"
train_commit="$(git -C "$act_source" rev-parse HEAD 2>/dev/null || true)"

context="$(mktemp -d "${TMPDIR:-/tmp}/dobot-nexus-act-context.XXXXXXXX")"
cleanup() { rm -rf "$context"; }
trap cleanup EXIT

mkdir -p "$context/dodotnexus" "$context/dobot-nexus/examples/configs/train" \
  "$context/dobot-nexus/docker/act"
for directory in core data optim policies; do
  cp -a "$act_source/$directory" "$context/dodotnexus/$directory"
done
mkdir -p "$context/dodotnexus/scripts"
cp -a "$act_source/scripts/train.py" "$context/dodotnexus/scripts/train.py"
cp -a "$repo_root/act_train_service" "$context/dobot-nexus/act_train_service"
cp -a "$repo_root/examples/configs/train/act.yaml" "$context/dobot-nexus/examples/configs/train/act.yaml"
cp -a "$script_dir/Dockerfile" "$context/dobot-nexus/docker/act/Dockerfile"
mkdir -p "$context/dobot-nexus/docker/act/runtime"
cp -a "$runtime_dir/act-runtime.tar.gz" "$runtime_dir/act-runtime.tar.gz.sha256" \
  "$context/dobot-nexus/docker/act/runtime/"

docker build \
  --build-arg ACT_SERVICE_REF="$service_ref" \
  --build-arg ACT_SERVICE_COMMIT="$service_commit" \
  --build-arg ACT_TRAIN_REF="$train_ref" \
  --build-arg ACT_TRAIN_COMMIT="$train_commit" \
  -f "$context/dobot-nexus/docker/act/Dockerfile" -t "$image" "$context"
