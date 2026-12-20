#!/usr/bin/env bash
track_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sprint_root="$(dirname -- "$track_root")"
export HW_NATIVE_SCRATCH_DIR="$sprint_root"
export TMPDIR="$sprint_root/tmp" TEMP="$sprint_root/tmp" TMP="$sprint_root/tmp"
export PYPTO_BUILD_JOBS=16 MAX_JOBS=16 CMAKE_BUILD_PARALLEL_LEVEL=16 DSPARK_COMPILE_WORKERS=16
export PYTHONDONTWRITEBYTECODE=1
source /data/pyptouser/zhouzhaojiacheng/hw-native/env-main.sh
export PYPTO_PROG_BUILD_DIR="$sprint_root/build_cache"
export SIMPLER_STARTUP_ARTIFACT_CACHE="$sprint_root/simpler_cache"
