#!/usr/bin/env bash
set -euo pipefail

runtime_dir="${ACT_RUNTIME_DIR:-/runtime}"
cache_root="${ACT_RUNTIME_CACHE:-/runtime-cache}"
archive="$runtime_dir/act-runtime.tar.gz"
checksum="$runtime_dir/act-runtime.tar.gz.sha256"

test -r "$archive" && test -r "$checksum" || {
  echo "Mount act-runtime.tar.gz and act-runtime.tar.gz.sha256 at $runtime_dir" >&2
  exit 1
}
# Only accept a checksum for the expected file; never execute checksum file paths.
read -r digest filename _ < "$checksum"
if [[ ! "$digest" =~ ^[[:xdigit:]]{64}$ || "$filename" != "act-runtime.tar.gz" ]]; then
  echo "Invalid ACT runtime checksum file: $checksum" >&2
  exit 1
fi
digest="${digest,,}"
printf 'Verifying ACT runtime archive...\n' >&2
printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status || {
  echo "ACT runtime checksum mismatch" >&2
  exit 1
}

mkdir -p "$cache_root"
cache_root="$(cd -- "$cache_root" && pwd -P)"
runtime="$cache_root/$digest"
exec 9>"$cache_root/$digest.lock"
flock 9
if [[ ! -f "$runtime/.act-runtime-ready" ]]; then
  if [[ -e "$runtime" ]]; then
    echo "Incomplete ACT runtime cache: $runtime; use a fresh cache or remove it after checking for active jobs" >&2
    exit 1
  fi
  mkdir "$runtime"
  echo "Extracting ACT runtime into $runtime" >&2
  tar -xzf "$archive" -C "$runtime" >&2
  test -x "$runtime/bin/python" && test -x "$runtime/bin/conda-unpack"
  PATH="$runtime/bin:$PATH" "$runtime/bin/conda-unpack" >&2
  printf '%s\n' "$digest" > "$runtime/.act-runtime-ready"
fi
test -x "$runtime/bin/python" || { echo "ACT runtime Python missing: $runtime" >&2; exit 1; }
flock -u 9
exec 9>&-
export PATH="$runtime/bin:$PATH"
export GIT_TERMINAL_PROMPT=0
source_url="${ACT_GIT_URL:-https://github.com/Noah1997088/dobot-nexus.git}"
source_ref="${ACT_GIT_REF:-service}"
code_root="$(mktemp -d "${ACT_CODE_TMPDIR:-/tmp}/act-code.XXXXXXXX")"
export ACT_SERVICE_ROOT="$code_root/dobot-nexus"
echo "Cloning ACT source (ref: $source_ref)..." >&2
if ! git clone --quiet --depth 1 --single-branch --branch "$source_ref" -- "$source_url" "$ACT_SERVICE_ROOT"; then
  "$runtime/bin/python" -c 'import datetime,json,os
base = {"job_id": os.environ.get("NEXUS_JOB_ID"), "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
for event, fields in (("error", {"error_code": "SOURCE_CLONE_FAILED", "message": "Could not clone ACT source; check network, access and ref."}), ("job_done", {"status": "failed"})):
    print(json.dumps({"event": event, **base, **fields}), flush=True)'
  exit 1
fi
export PYTHONPATH="$ACT_SERVICE_ROOT/src:$ACT_SERVICE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ACT_SERVICE_ROOT"
exec "$runtime/bin/python" -m act_train_service "$@"
