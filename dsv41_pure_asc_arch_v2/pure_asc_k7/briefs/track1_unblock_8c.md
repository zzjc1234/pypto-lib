# Track 1 Next Milestone — Clear the Last 2 Preflight Gates & Launch First 8-Card `K=7 (S=8)` Pure TP8 Run (`Sol xhigh`, `w4:p4X`)

Awesome job getting the 40L Target host packet binder + Draft hook + all 80 Target HC shards (`19.66 MB` bit-exact) + K7 Prepare + Sharded Engram 1c + `check-device` ALL GREEN!

You caught the **exact last 2 preflight mismatches** blocking `02_track1_v0.env`:
1. **Committed 16K KV Boundary (`position = 16384` vs `16385`)**:
   - The real 16K archive ALREADY has real committed KV for positions `0..16383`!
   - **Clean fix**: Start our steady-state `B=1, S=8` decode right at **`position = 16384`** (with real `S=8` input tokens/proposals for `16384..16391`, or execute 1 live commit step `16384 -> 16385` inside the persistent loop and measure steady-state steps after warmup!). Note: `position >= 16384` satisfies Gate 4's real 16K context requirement (`> 16000`)!
2. **W2 `K320/N256 -> K288/N160` Compact Carrier + Fast RAM-Backed `pto-filepin` Upload**:
   - Track 0 (`w4:p4Z`) is RIGHT NOW implementing `csrc/runtime/w2_compact_loader.{hpp,cpp}` (16-thread parallel streaming `K320/N256 -> K288/N160` converter + pinned H2D staging) AND wiring `/usr/local/bin/pto-filepin` (`/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-{up,down,rest}/` — ALL 324 GiB of TP8 weights are ALREADY pinned in RAM on 880!!).
   - Wire your 40L Target host packet binder + `benchmarks/e2e_k7_tp8_8c.cpp` to consume `csrc/runtime/w2_compact_loader.hpp` (and `csrc/runtime/draft_binder.hpp` which Track 0 just verified 1c PASS!) and use `pto-filepin` RAM paths so 8-card weight upload takes `< 15s` instead of hitting disk!
3. **3-Minute Slot Time Budget Discipline (`< 145s` total)**:
   - Inside ONE 8-card slot (`02_track1_v0.env`, `MAX_RUN_SEC="145"`): run **RAM-pinned H2D upload → Warmup + Parity Check → Mode A uninstrumented steady-state timing (≥ 20 steps) → Mode B 96-lane Perfetto Swimlane + `PipeUtilization` PMU** (export Perfetto/SVG offline or keep PMU lean so total slot stays `< 110s`, and if all 5 PMU groups would push past 130s, put extra 4 PMU groups into a second queued `.env` `02b_track1_v0_pmu.env` which `run_slot.sh` packs automatically!).
4. Pass 1c smoke (`hit_count > 0, fallback == 0, finite == true, comm_fault_mask == 0`) → atomically drop `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/auto_queue/02_track1_v0.env`!

Update `track1-engine/STATUS.md` and output `TRACK1_8C_V0_QUEUED` once `02_track1_v0.env` is live.
