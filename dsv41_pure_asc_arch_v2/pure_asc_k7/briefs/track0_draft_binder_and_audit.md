# Track 0 Next Milestone — Validated Draft K=7 Host Binder + Mode A `SYS_CNT` Audit Cleanup (`Sol xhigh`, `w4:p4Z`)

Super clean skeleton delivery (`./build.sh all test-cpu` GREEN, 90 real 1017 records + 8 Engram slabs verified, 83.5MB expert repack bit-exact, MoE AIV `10,104 B`, `e2e_k7_tp8_8c --plan` PASS)!

Track 1 (`w4:p4X`) is now building the **40-layer Target TP8 packet binder** in `csrc/runtime/`. To eliminate the **two exact remaining blockers** you identified in `SKELETON_STATUS.md` (with ZERO file overlap with Track 1!):

1. **Build Validated Draft 3L + 4-Slot LM Head + K=7 Markov/Accept Host Buffer Binder (`csrc/runtime/draft_binder.{hpp,cpp}` + `tests/test_draft_1c.cpp`)**:
   - Allocate and bind all real 1017 Pure TP8 3-layer Draft weights, 4-slot LM Head weights, K=7 Markov (536B ABI), and validated tail workspace buffers from `weights_mmap`.
   - Pass a short (`<45s`) 880 1-card smoke test verifying `finite == true`, `hit_count > 0`, `fallback == 0`, and bit-exact/reference parity against real 1017 Draft/LM-Head CPU reference so Track 1 can attach the complete Draft tail to `e2e_k7_tp8_8c` in 3 lines!
2. **Resolve the `71` `SYS_CNT` Instructions in Linked `libdsv41_k7_modeA.so` (`make -j16 check-device` GREEN)**:
   - Inspect `build/track0/device-audit.json`:
     * Strip EVERY unnecessary per-stage/profiling `get_sys_cnt()` inside `#2027` Draft/LM-Head/Engram/Target helpers when `DSV41_PROFILE_MODE == 0`!
     * For genuinely unavoidable wire-timeout watchdogs (if any remain in comm wait loops), keep them strictly bounded & explicitly whitelisted by symbol in `tests/check_device.py` while enforcing **0 profiling `SYS_CNT`** across all compute/hot kernels AND **MoE AIV `.text ≤ 12,288 B`**, **fused HC/comm AIV `.text ≤ 12,288 B`**!
   - Re-run `./build.sh all test-cpu check-device` (`-j16`) until ALL THREE are 100% GREEN!

Update `SKELETON_STATUS.md` and output `TRACK0_DRAFT_AND_AUDIT_READY` when complete.
