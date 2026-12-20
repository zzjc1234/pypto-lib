#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export TMPDIR="$root/tmp"
mkdir -p -- "$TMPDIR"
if (( $# == 0 )); then set -- all; fi
exec make -C "$root" -j16 "$@"
