// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#include "../../csrc/runtime/native_k7_layers.cpp"
#include "../../csrc/ascend_kernels/moe/mk2_tp8_s8.hpp"
#include "../../csrc/ascend_kernels/draft/native_draft_tail_entry.hpp"
#endif

#include "../../csrc/runtime/target_entry.cpp"
