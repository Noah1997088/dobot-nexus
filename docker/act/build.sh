#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image="${ACT_IMAGE:-dobot-nexus-act:dev}"
docker build -f "$script_dir/Dockerfile" -t "$image" "$script_dir"
