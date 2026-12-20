// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
// Draft retains its compact weight carrier and scratch format. Isolate the
// device helpers so linking Target's burst leaf cannot replace their bodies.
#define TRACK3_DRAFT_COMPACT_LEAF
#define TRACK3_DRAFT_SINGLE_WAVE_W13
#define TRACK3_DRAFT_TOKEN_WINDOWS
#define TRACK3_DRAFT_W2_HARDWARE_COHORTS
#define TRACK3_MOE_W13_LIVE_ROWS
#define TRACK3_MOE_E2E_BURST
#define TRACK3_MOE_W2_BURST
#define TRACK3_MOE_W2_BATCH_ACTIVATION
#define TRACK3_MOE_W2_PAIR_RING
#define TRACK3_MOE_PHASE_FRONTIERS
#define track3 track3_draft_compact
#define grouped_w13 draft_grouped_w13
#define mk2_fused draft_mk2_fused
#include "ascend_kernels/moe/mk2_tp8_s8.hpp"
#endif
