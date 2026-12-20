#!/usr/bin/env python3
"""Stage the #2027 native sources for the clock-free profiling build.

Keep the experiment's source tree read-only. Audit every get_sys_cnt call in
the mixed clock files before replacing the profiling ones.
"""
from pathlib import Path
from shutil import copytree
import sys


CLOCK = "get_sys_cnt()"
PROFILE_CLOCK = "dsv41_mode_a_profile_tick()"

# These headers only sample a stage or a telemetry receipt. They do not
# use the timer to terminate a wait.
PROFILE_ONLY = {
    "resident_native_target.hpp",
    "resident_native_draft.hpp",
    "kernels/mk_aux_lm_head_resident.hpp",
    "kernels/mk_aux_source_layer_resident.hpp",
    "kernels/mk2_moe_resident.hpp",
    "kernels/mk2_parallel_phases.hpp",
    "kernels/mk2_moe_abi.hpp",
}
# Exact statements left as hardware watchdogs in headers that also time work.
MIXED = {
    "resident_native_device.hpp": {
        "const auto start = get_sys_cnt();": 1,
        "if (get_sys_cnt() - start > MeshTimeoutTicks) {": 1,
    },
    "resident_native_mesh_ub.hpp": {
        "const uint64_t deadline = get_sys_cnt() + 100000000ULL;": 1,
        "if (get_sys_cnt() >= deadline) break;": 1,
    },
    "resident_native_mesh_post.hpp": {
        "const uint64_t deadline = get_sys_cnt() + 100000000ULL;": 1,
        "if (get_sys_cnt() >= deadline) {": 2,
    },
    "resident_native_unified.hpp": {
        "const auto deadline = get_sys_cnt() + 100000000ULL;": 1,
        "if (get_sys_cnt() >= deadline) {": 1,
    },
    "kernels/mk_aux_shared.hpp": {
        "const auto start = get_sys_cnt();": 1,
        "if (get_sys_cnt() - start > MeshTimeoutTicks) {": 1,
    },
}


def transform(path, watches):
    data = path.read_text()
    if path.name == "resident_native_unified.hpp":
        # One read used to serve both the timeout and the optional projection
        # receipt. Read the deadline only on the path that actually waits.
        old = "const auto deadline = started + 100000000ULL;"
        if data.count(old) != 1:
            raise ValueError(f"{path}: upload watchdog declaration changed")
        data = data.replace(old, "const auto deadline = get_sys_cnt() + 100000000ULL;")
    lines = data.splitlines(keepends=True)
    for statement, count in watches.items():
        if sum(line.strip() == statement for line in lines) != count:
            raise ValueError(f"{path}: unexpected number of watchdog statements for {statement}")
    # Prevent a new deadline expression from being treated as instrumentation.
    for line in lines:
        if CLOCK in line and line.strip() not in watches and any(
            term in line.lower() for term in ("timeout", "deadline", "expired")
        ):
            raise ValueError(f"{path}: unclassified timeout expression {line.strip()}")
    replaced = [line if line.strip() in watches else line.replace(CLOCK, PROFILE_CLOCK) for line in lines]
    path.write_text('#include "mode_a_profile_clock.hpp"\n' + "".join(replaced))


def main(source, dest):
    copytree(source, dest, dirs_exist_ok=True)
    (dest / "mode_a_profile_clock.hpp").write_text(
        "#pragma once\n"
        "#ifdef __CCE_AICORE__\n"
        "__aicore__ __attribute__((always_inline)) inline unsigned long long dsv41_mode_a_profile_tick()\n"
        "{\n    return 0;\n}\n"
        "#endif\n"
    )
    for file in sorted(PROFILE_ONLY | MIXED.keys()):
        transform(dest / file, MIXED.get(file, {}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
