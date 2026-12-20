#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export TMPDIR="$root/tmp"

inputs="${AGENTX_INPUTS:-$root/build/track0/agentx-e2e/inputs}"
libraries="${K7_LIBRARIES:-$root/build/track0}"
benchmark="${K7_BENCHMARK:-$libraries/e2e_k7_tp8_8c}"
lut="${K7_ACTIVATION_LUT:-$root/track3-moe-mla/moe_silicon_1c/fixture_u38/arg7.bin}"

if [[ $# -eq 2 && $1 == --export-only ]]; then
    capture=$(realpath -e -- "$2")
    case "$capture" in
        "$root"/*) ;;
        *) echo "Capture directory must be inside $root" >&2; exit 2 ;;
    esac
    if [[ -f "$capture/launch-result.json" && -d "$capture/PipeUtilization" ]]; then
        analyzer="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}/tools/profiler/profiler_tool/analysis/msprof/msprof.py"
        python3 -B "$analyzer" export summary -dir "$capture/PipeUtilization"
        exec python3 -B "$root/prof/export_swimlane.py" "$capture" --first-slot "$inputs/cache/manifest.json"
    fi
    exec python3 -B "$root/prof/export_swimlane.py" "$capture"
fi

if [[ $# -eq 1 && $1 == --plan ]]; then
    "$benchmark" --agentx-plan "$inputs"
    "$benchmark" --library "$libraries/libdsv41_k7_modeA.so"
    "$benchmark" --library "$libraries/libdsv41_k7_modeB.so"
    [[ $(stat -c '%s' "$lut") -eq 1536 ]]
    exit
fi

if [[ $# -ne 1 || $1 != --slot || -z ${OUT_DIR:-} || -z ${TASK_DEVICE:-} ]]; then
    echo "Usage: $0 --plan | --slot | --export-only CAPTURE_DIRECTORY" >&2
    exit 2
fi

exec timeout --signal=TERM --kill-after=1s 140s "$benchmark" --run-agentx \
    "$inputs" "$libraries" "$lut" "$OUT_DIR/agentx"
