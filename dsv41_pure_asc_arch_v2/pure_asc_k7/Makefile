SHELL := /bin/bash
.DEFAULT_GOAL := all
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SPRINT := $(patsubst %/,%,$(dir $(realpath refs)))
SCRATCH := $(abspath $(SPRINT)/..)
BUILD := $(ROOT)/build/track0
TMP := $(SPRINT)/tmp
JOBS ?= 16
K7_SOURCE_LONG_SCAN ?= 1
K7_SOURCE_VEC_FP4 ?= 0
ifeq ($(K7_SOURCE_LONG_SCAN),1)
K7_SOURCE_FLAGS := -DDSV41_K7_SOURCE_LONG_SCAN -DDSV41_K7_SOURCE_SCORE_SHARD -DDSV41_K7_SOURCE_SCORE_OVERLAP \
    -DDSV41_K7_SOURCE_WINDOW_PLAN -DDSV41_K7_SOURCE_PREP_FUSION -DDSV41_K7_SOURCE_HOT_SPLIT
endif
ifeq ($(K7_SOURCE_VEC_FP4),1)
K7_SOURCE_FLAGS += -DDSV41_K7_SOURCE_VEC_FP4
endif
ifeq ($(K7_SOURCE_DIRECT_PULL),1)
K7_SOURCE_FLAGS += -DDSV41_K7_SOURCE_DIRECT_PULL
SOURCE_HOST_FLAGS := -DDSV41_K7_SOURCE_DIRECT_PULL
ifeq ($(K7_SOURCE_V7_PIPE),1)
K7_SOURCE_FLAGS += -DDSV41_K7_SOURCE_V7_PIPE
endif
ifeq ($(K7_SOURCE_PARITY_CONTROL),1)
K7_SOURCE_FLAGS += -DDSV41_K7_SOURCE_PARITY_CONTROL
endif
endif
ifeq ($(K7_ROUTE_C),1)
ROUTE_C_FLAGS := -DDSV41_TARGET_ROUTE_C
endif
K7_DRAFT_FLAGS := -DDSV41_K7_DRAFT_CONTEXT_LOOKAHEAD -DDSV41_K7_DRAFT_FIRST_MARKOV \
    -DDSV41_K7_DRAFT_FRONTIERS -DDSV41_K7_DRAFT_HC640 -DDSV41_K7_DRAFT_MARKOV_PIPE
TARGET_MOE_FLAGS := -DTRACK3_TARGET_MOE_HYBRID -DTRACK3_MOE_E2E_BURST -DTRACK3_MOE_W2_BURST -DTRACK3_MOE_W2_BATCH_ACTIVATION \
    -DTRACK3_MOE_W13_TAIL_PIPE -DTRACK3_MOE_W13_LIVE_ROWS -DTRACK3_MOE_EARLY_W2_STAGE \
    -DTRACK3_MOE_W2_PAIR_RING -DTRACK3_MOE_P5_ROUTE_M -DTRACK3_MOE_P5_COHORTS -DTRACK3_MOE_P5_SMALL_UNION \
    -DTRACK3_MOE_P5_TOKEN_WINDOWS -DTRACK3_MOE_P5_PIPELINE_FRONT -DTRACK3_MOE_P5_GROUP_PIPE -DTRACK3_MOE_P5_W13_PAIR_PREFETCH
TARGET_MOE_HOST_FLAGS := -DTRACK3_MOE_P5_COHORTS -DTRACK3_MOE_P5_SMALL_UNION -DTRACK3_MOE_P5_TOKEN_WINDOWS -DTRACK3_MOE_P5_GROUP_PIPE
ifeq ($(K7_MOE_SCATTER),1)
ifneq ($(K7_ROUTE_C)$(K7_HC80),11)
$(error K7_MOE_SCATTER requires Route C and HC80)
endif
TARGET_MOE_FLAGS += -DTRACK3_MOE_V7 -DTRACK3_MOE_W13_PRIVATE_RESULTS
TARGET_MOE_HOST_FLAGS += -DTRACK3_MOE_V7
HOST_FLAGS_W13 := -DTRACK3_MOE_V7
endif
CANN ?= /usr/local/Ascend/cann-9.3.0
RUNTIME ?= $(HOME)/hw-native/pypto/runtime
SIMPLER ?= $(SCRATCH)/wave6-rebase-prs/repos/simpler
PTO_ISA ?= $(SIMPLER)/build/pto-isa
JSON_INCLUDE ?= $(CANN)/python/site-packages/pypto/lib/framework/3rd/include
TRACK1 := $(ROOT)/track1-engine
TRACK3 := $(ROOT)/track3-moe-mla
MODEL := $(TRACK1)/src/models/deepseek_v4_1_flash_lowlat
STOCK_CYCLE ?= $(SCRATCH)/track1-proj/link/dspark_cycle/_jit_dspark_cycle_20261128_000654_msucgjc2
TP8_ROUTE_KERNELS ?= $(SCRATCH)/track-b-singlecopy/track-b-full-model/cache/v3full/16k/_jit_decode_fwd_lowlat_20261218_174827_c_4np0mg/next_levels/decode_fwd_rank/kernels
PTOAS ?= /usr/local/ptoas/0.80/bin/ptoas
TP8_ROUTE_VPTO := $(abspath $(TP8_ROUTE_KERNELS)/../vpto)
ROUTER_VF_TOP6 := $(addprefix $(BUILD)/router_top6_,$(addsuffix .o,0 1 2))
ROUTER_VF := $(ROUTER_VF_TOP6) $(BUILD)/router_compact_0.o
ROUTER_CACHE := $(ROOT)/build_cache/router-v0
CCEC := $(CANN)/bin/ccec
export TMPDIR := $(TMP)
export PYPTO_BUILD_JOBS := $(JOBS)
export MAX_JOBS := $(JOBS)
export CMAKE_BUILD_PARALLEL_LEVEL := $(JOBS)

INCLUDES := -I$(ROOT)/include -I$(ROOT)/csrc -I$(ROOT)/csrc/runtime -I$(MODEL) -I$(MODEL)/kernels \
    -I$(CANN)/include -I$(CANN)/pkg_inc -I$(CANN)/pkg_inc/runtime -I$(CANN)/pkg_inc/runtime/runtime \
    -I$(PTO_ISA)/include -I$(SIMPLER)/src/a5/runtime/host_build_graph/common \
    -I$(SIMPLER)/src/a5/runtime/host_build_graph/runtime -I$(SIMPLER)/src/common \
    -I$(SIMPLER)/src/common/task_interface -I$(ROOT)/csrc/ascend_kernels/engram
ifeq ($(K7_HC80),1)
ifneq ($(K7_ROUTE_C),1)
$(error K7_HC80 requires K7_ROUTE_C=1)
endif
HC80_FLAGS := -DDSV41_TARGET_HC80
ifeq ($(K7_HC_ASYNC),1)
ifneq ($(filter 1,$(K7_HC80_RMS) $(K7_H0_PROJECT_AHEAD)),)
$(error K7_HC_ASYNC owns the H0 and H1 handoffs)
endif
HC80_FLAGS += -DDSV41_TARGET_HC_ASYNC
endif
ifeq ($(K7_HC80_RMS),1)
HC80_FLAGS += -DDSV41_TARGET_HC80_RMS
endif
ifeq ($(K7_H0_PROJECT_AHEAD),1)
ifeq ($(K7_HC80_RMS),1)
$(error K7_H0_PROJECT_AHEAD needs the early residual store order)
endif
HC80_FLAGS += -DDSV41_TARGET_H0_PROJECT_AHEAD
endif
endif
DEV_FLAGS := $(ROUTE_C_FLAGS) $(HC80_FLAGS) -xcce -O3 -std=c++17 -fno-jump-tables -mllvm -cce-vf-aa-between-iters=true \
    -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
    -mllvm -cce-aicore-record-overflow=false -mllvm -cce-aicore-addr-transform \
    -mllvm -cce-aicore-dcci-insert-for-scalar=false
ifeq ($(K7_T8_WAVE2),1)
ifneq ($(K7_HC_ASYNC)$(K7_MOE_SCATTER)$(K7_SOURCE_DIRECT_PULL),111)
$(error Wave 2 requires HC async, MoE scatter and direct Source)
endif
HC80_FLAGS += -DDSV41_T8_WAVE2
DEV_FLAGS += -DDSV41_T8_WAVE2 -DDSV41_T8 -DDSV41_T8_LAYOUT -DDSV41_T8_SLOTS -DDSV41_T8_FLOW
endif
MIX_FLAGS := -fPIC -Xhost-start -Xhost-end --cce-aicore-arch=dav-c310 -DREGISTER_BASE
ifeq ($(K7_T8_MOE_V6),1)
ifneq ($(K7_T8_WAVE2)$(K7_MOE_SCATTER)$(K7_HC80)$(K7_ROUTE_C),1111)
$(error T8 MoE V6 requires Wave 2, scatter, HC80 and Route C)
endif
TARGET_MOE_FLAGS += -DDSV41_T8_MOE_V6
HC80_FLAGS += -DDSV41_T8_MOE_V6
endif
HOST_FLAGS := $(HC80_FLAGS) $(SOURCE_HOST_FLAGS) -std=c++17 -O2 -fPIC -Wall -Wextra -Werror -MMD -MP -Iinclude -Icsrc -I$(CANN)/include
CANN_LIBS := -L$(CANN)/lib64 -Wl,-rpath,$(CANN)/lib64 -lascendcl -lruntime
CORE_HEADERS := $(wildcard include/dsv41_k7/*.hpp csrc/runtime/*.hpp csrc/comm/*.hpp \
    csrc/ascend_kernels/*/*.hpp csrc/ascend_kernels/*/kernel_support/*.hpp)
MODEL_HEADERS := $(wildcard $(MODEL)/*.hpp $(MODEL)/kernels/*.hpp $(MODEL)/kernels/*.cpp)
modes := A B
profile_A := 0
profile_B := 1
timing_A := 1
timing_B := 0
resident_source_A := $(BUILD)/resident-mode-a
resident_source_B := $(MODEL)
resident_dep_A := $(BUILD)/resident-mode-a/.ready

.PHONY: all test-cpu check-device check-headers dirs help track2-csrc track3-v0 track3-draft-k7 track3-wave3 bench-fused-hc640-8c
.SECONDARY:
all: $(BUILD)/libdsv41_k7_modeA.so $(BUILD)/libdsv41_k7_modeB.so $(BUILD)/e2e_k7_tp8_8c $(BUILD)/moe_vec.elf

dirs: | $(BUILD) $(TMP)

$(BUILD) $(TMP):
	mkdir -p $@

$(BUILD)/resident-mode-a/.ready: tests/prepare_mode_a_resident.py $(MODEL_HEADERS) | $(BUILD) $(TMP)
	python3 -B $< $(MODEL) $(BUILD)/resident-mode-a
	touch $@

$(BUILD)/generated/.ready: $(MODEL)/resident_native_codegen.py $(MODEL_HEADERS) | $(BUILD) $(TMP)
	python3 -B $< $(STOCK_CYCLE) $(BUILD)/generated
	touch $@

define build_mode
$(BUILD)/engine_device_$(1).o: csrc/runtime/engine_device.cpp $$(CORE_HEADERS) | $(BUILD) $(TMP)
	$$(CCEC) $$(DEV_FLAGS) $$(MIX_FLAGS) $$(INCLUDES) -DDSV41_PROFILE_MODE=$$(profile_$(1)) \
	  -DDSV41_LAUNCH=launch_dspark_k7_$(1) -dc $$< -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }

$(BUILD)/resident_$(1).o: csrc/runtime/engine_resident.cpp csrc/runtime/native_k7_layers.cpp csrc/runtime/engine_tail.cpp \
  $(TRACK3)/draft_lm_k7/control_replay.cpp $(TRACK3)/draft_lm_k7/control.cpp \
  $(TRACK3)/draft_lm_k7/head_replay.cpp $$(CORE_HEADERS) $$(MODEL_HEADERS) $(BUILD)/generated/.ready $$(resident_dep_$(1))
	$$(CCEC) $$(DEV_FLAGS) $$(MIX_FLAGS) -I$$(resident_source_$(1)) -I$$(resident_source_$(1))/kernels $$(INCLUDES) -I$(BUILD)/generated -I$(TRACK3)/draft_lm_k7 \
	  -DTRACK3_HEAD_KERNEL=DsparkK7Head -DTRACK3_HEAD_LAUNCH=launch_dspark_k7_head \
	  -DDSV41_PROFILE_MODE=$$(profile_$(1)) -DDSPARK_TIMING_OFF=$$(timing_$(1)) \
	  $(K7_SOURCE_FLAGS) $(K7_DRAFT_FLAGS) -DDSPARK_RESIDENT_TARGET_K7 -DDSPARK_RESIDENT_K7_CONTROL -DDSPARK_RESIDENT_MERGE_ROW_HEAD -DDSPARK_RESIDENT_TP8_EMBED \
	  -dc $$< -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }

$(BUILD)/leaves_$(1).o: csrc/runtime/engine_leaves.cpp $$(CORE_HEADERS) \
    $(TP8_ROUTE_KERNELS)/aic/track_b_gate_n32.cpp $(TP8_ROUTE_KERNELS)/aiv/track_b_top6_s8.cpp \
    $(TP8_ROUTE_KERNELS)/aiv/track_b_compact_s8.cpp | $(BUILD) $(TMP)
	$$(CCEC) $$(DEV_FLAGS) $$(MIX_FLAGS) $$(INCLUDES) -I$(TP8_ROUTE_KERNELS) -DDSV41_PROFILE_MODE=$$(profile_$(1)) \
	  $$(TARGET_MOE_FLAGS) -DDSV41_ONEHOP_W2_WIRE=1 \
	  -dc $$< -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }

$(BUILD)/draft_moe_$(1).o: csrc/runtime/draft_moe_leaf.cpp $$(CORE_HEADERS) | $(BUILD) $(TMP)
	$$(CCEC) $$(DEV_FLAGS) $$(MIX_FLAGS) $$(INCLUDES) -DDSV41_PROFILE_MODE=$$(profile_$(1)) \
	  -dc $$< -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }

$(BUILD)/comm_$(1).o: csrc/comm/comm_device.cpp csrc/comm/comm_950.cpp $$(CORE_HEADERS) Makefile | $(BUILD) $(TMP)
	$$(CCEC) $$(DEV_FLAGS) $$(MIX_FLAGS) $$(INCLUDES) \
	  -I$(HOME)/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat \
	  -I$(SIMPLER)/src/a5/runtime/tensormap_and_ringbuffer/runtime \
	  -I$(SIMPLER)/src/common/platform/include -I$(SIMPLER)/src/a5/platform/include \
	  -DDSV41_HC_DIRECT_ONLY=1 -DDSV41_HC_NO_COUNTERS=1 -DDSV41_HC_SPLIT_GM=1 -DDSV41_HC_TARGET_FP32=1 -DDSV41_HC_TILE_STREAMING=1 -DDSV41_HC_STREAM_CONSUMER=1 \
	  -DDSV41_PROFILE_MODE=$$(profile_$(1)) -dc $$< -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }

$(BUILD)/libdsv41_k7_mode$(1).so: $(addprefix $(BUILD)/,$(addsuffix _$(1).o,engine_device resident leaves draft_moe comm)) $(BUILD)/engine_host.o $(BUILD)/ipc_mesh.o $(BUILD)/engram_window.o $(BUILD)/weights_mmap.o $(BUILD)/w2_compact_loader.o $(BUILD)/stream_expert_weights.o $(BUILD)/w13_loader.o $(BUILD)/draft_binder.o $(BUILD)/draft_assert_compat.o $(BUILD)/target_binder.o $(BUILD)/target_leaf_packets.o $(BUILD)/target_layer_packets.o $(ROUTER_VF)
	$$(CCEC) --cce-fatobj-link -shared $$^ $(CANN_LIBS) -lstdc++ -lgcc_s -lpthread -Wl,-z,defs -o $$@ >$$@.log 2>&1 || { cat $$@.log; exit 1; }
endef
$(foreach mode,$(modes),$(eval $(call build_mode,$(mode))))

ifneq ($(wildcard $(ROUTER_CACHE)/artifacts.sha256),)
$(BUILD)/router-v0.verified: $(ROUTER_CACHE)/artifacts.sha256 $(wildcard $(ROUTER_CACHE)/*.o) | $(BUILD)
	cd $(ROUTER_CACHE) && sha256sum -c artifacts.sha256
	touch $@

$(ROUTER_VF): $(BUILD)/%.o: $(ROUTER_CACHE)/%.o $(BUILD)/router-v0.verified
	cp $< $@
else
$(BUILD)/router_top6_%.o: $(TP8_ROUTE_VPTO)/track_b_top6_s8/__pypto_vf_track_b_top6_s8_%.pto | $(BUILD) $(TMP)
	$(PTOAS) --pto-arch=a5 --pto-backend=vpto --vmi-fastmath=false --vmi-layout-max-frontier-entries=512 \
	  --enable-vecscope-mem-bar=true $< -o $@ >$@.log 2>&1 || { cat $@.log; exit 1; }

$(BUILD)/router_compact_0.o: $(TP8_ROUTE_VPTO)/track_b_compact_s8/__pypto_vf_track_b_compact_s8_0.pto | $(BUILD) $(TMP)
	$(PTOAS) --pto-arch=a5 --pto-backend=vpto --vmi-fastmath=false --vmi-layout-max-frontier-entries=512 \
	  --enable-vecscope-mem-bar=true $< -o $@ >$@.log 2>&1 || { cat $@.log; exit 1; }
endif

$(BUILD)/moe_vec.o: $(TRACK3)/moe_leaf.cpp $(CORE_HEADERS) | $(BUILD) $(TMP)
	$(CCEC) $(DEV_FLAGS) $(INCLUDES) -I$(ROOT)/csrc/ascend_kernels/moe -I$(TRACK3) \
	  --cce-aicore-only --cce-aicore-arch=dav-c310-vec -DMEMORY_BASE -ffunction-sections \
	  -c $< -o $@ >$@.log 2>&1 || { cat $@.log; exit 1; }

$(BUILD)/moe_vec.elf: $(BUILD)/moe_vec.o $(TRACK3)/kernel.order
	$(CANN)/bin/ld.lld --gc-sections --symbol-ordering-file=$(TRACK3)/kernel.order -e kernel_entry -o $@ $<

$(BUILD)/fused_hc_profile_vec.o: HC_AUDIT_FLAGS := -DHC_ENABLE_PHASE_PROFILE=1
$(BUILD)/fused_hc_vec.o $(BUILD)/fused_hc_profile_vec.o: tests/fused_hc_vec_audit.cpp csrc/comm/comm_950.cpp $(CORE_HEADERS) Makefile | $(BUILD) $(TMP)
	$(CCEC) $(DEV_FLAGS) $(INCLUDES) -I$(SIMPLER)/src/common/platform/include \
	  -I$(SIMPLER)/src/a5/platform/include --cce-aicore-only --cce-aicore-arch=dav-c310-vec \
	  -DDSV41_HC_DIRECT_ONLY=1 -DDSV41_HC_NO_COUNTERS=1 -DDSV41_HC_SPLIT_GM=1 $(HC_AUDIT_FLAGS) -DMEMORY_BASE -ffunction-sections \
	  -c $< -o $@ >$@.log 2>&1 || { cat $@.log; exit 1; }

$(BUILD)/fused_hc_vec.elf $(BUILD)/fused_hc_profile_vec.elf: $(BUILD)/%.elf: $(BUILD)/%.o
	$(CANN)/bin/ld.lld --gc-sections -e fused_hc_vec_audit -o $@ $<

check-device: $(BUILD)/libdsv41_k7_modeA.so $(BUILD)/libdsv41_k7_modeB.so $(BUILD)/moe_vec.elf $(BUILD)/fused_hc_vec.elf $(BUILD)/fused_hc_profile_vec.elf
	python3 -B tests/check_device.py $(CANN)/bin/llvm-objdump $(BUILD) --hc640-phase-profile
	python3 -B tests/check_target_hc640_device.py $(CANN)/bin/llvm-objdump $(BUILD)

$(BUILD)/target_leaf_packets.o $(BUILD)/target_moe_packets.o $(BUILD)/test_w2_burst_cpu: private HOST_FLAGS += $(TARGET_MOE_HOST_FLAGS)
$(BUILD)/w13_loader.o: private HOST_FLAGS += $(HOST_FLAGS_W13)

$(BUILD)/engine_agentx.o: private HOST_FLAGS += -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface

$(BUILD)/%.o: csrc/runtime/%.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(JSON_INCLUDE) -I$(RUNTIME)/src/common -c $< -o $@

$(BUILD)/draft_assert_compat.o: $(SIMPLER)/src/common/task_interface/assert_compat.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/draft_rank_packets.o: csrc/runtime/draft_rank_packets.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/draft_binder.o: csrc/runtime/draft_binder.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/target_layer_packets.o: csrc/runtime/target_layer_packets.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/target_prepare_host.o: csrc/runtime/target_prepare_host.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/target_moe_packets.o: csrc/runtime/target_moe_packets.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/target_model_packets.o: csrc/runtime/target_model_packets.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface -c $< -o $@

$(BUILD)/target_rank.o: csrc/runtime/target_rank.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(RUNTIME)/src/common -I$(CANN)/pkg_inc/runtime -I$(CANN)/pkg_inc -c $< -o $@

$(BUILD)/e2e_k7_tp8_8c: benchmarks/e2e_k7_tp8_8c.cpp $(addprefix $(BUILD)/,$(addsuffix .o,engine_host engine_agentx agentx_replay draft_rank_packets ipc_mesh engram_window weights_mmap target_rank target_binder target_cache target_layer_packets target_leaf_packets target_prepare_host target_model_packets target_moe_packets w2_compact_loader w13_loader stream_expert_weights draft_binder draft_assert_compat)) | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(JSON_INCLUDE) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface $(filter %.cpp %.o,$^) $(CANN_LIBS) -lmsprofiler -ldl -pthread -o $@

$(BUILD)/test_cpu: tests/test_cpu.cpp $(BUILD)/weights_mmap.o | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) $(filter %.cpp %.o,$^) -o $@

$(BUILD)/test_target_hc640: tests/test_target_hc640.cpp | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -o $@ $<

$(BUILD)/test_draft_1c: tests/test_draft_1c.cpp $(BUILD)/draft_binder.o $(BUILD)/weights_mmap.o $(BUILD)/libdsv41_k7_modeA.so
	$(CXX) $(HOST_FLAGS) $(filter %.cpp,$^) -L$(BUILD) -ldsv41_k7_modeA $(CANN_LIBS) -Wl,-rpath,'$$ORIGIN' -o $@

.PHONY: draft-smoke-build
draft-smoke-build: $(BUILD)/test_draft_1c

$(BUILD)/test_w2_compact: tests/test_w2_compact.cpp $(BUILD)/w2_compact_loader.o $(BUILD)/stream_expert_weights.o $(BUILD)/weights_mmap.o | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) $(filter %.cpp %.o,$^) $(CANN_LIBS) -pthread -o $@

.PHONY: w2-smoke-build
w2-smoke-build: $(BUILD)/test_w2_compact

$(BUILD)/test_w13_1c: tests/test_w13_1c.cpp $(BUILD)/libdsv41_k7_modeA.so
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface \
	  $(filter %.cpp,$^) -L$(BUILD) -ldsv41_k7_modeA $(CANN_LIBS) -Wl,-rpath,'$$ORIGIN' -o $@

.PHONY: w13-smoke-build
w13-smoke-build: $(BUILD)/test_w13_1c

$(BUILD)/test_w2_burst_cpu: tests/test_w2_burst_cpu.cpp $(addprefix $(BUILD)/,$(addsuffix .o,target_layer_packets target_leaf_packets target_binder w2_compact_loader stream_expert_weights weights_mmap)) | $(BUILD) $(TMP)
	$(CXX) $(HOST_FLAGS) -I$(SIMPLER)/src/common -I$(SIMPLER)/src/common/task_interface \
	  $(filter %.cpp %.o,$^) $(CANN_LIBS) -pthread -o $@

test-cpu: $(BUILD)/test_cpu $(BUILD)/test_target_hc640 $(BUILD)/test_w2_burst_cpu
	$(BUILD)/test_cpu
	$(BUILD)/test_target_hc640
	$(BUILD)/test_w2_burst_cpu $(SPRINT)/track3-moe-mla/moe_silicon_1c/fixture_u38_burst

check-headers: $(BUILD)/test_cpu

track3-v0:
	$(MAKE) -C $(TRACK3) all

track3-draft-k7:
	$(MAKE) -C $(TRACK3)/draft_lm_k7 all

track3-wave3:
	$(MAKE) -C $(TRACK3)/draft_lm_k7 all standalone-control engine-link
	$(MAKE) -C $(TRACK3)/indexer_s8_b1 all

help:
	@echo "make -j16 all test-cpu   Compile B=1, S=8 and validate CPU bindings"
	@echo "make check-device          Audit linked A5 images and the MoE AIV text budget"
	@echo "make -j16 track2-csrc   Build the frozen HCCS and fused HC device objects"
	@echo "make -j16 track3-wave3  CPU-link Target/Draft/control and build the standalone B1 Indexer"

-include $(wildcard $(BUILD)/*.d)

track2-csrc:
	$(MAKE) -C $(ROOT)/track2-comm-hc csrc-comm

bench-fused-hc640-8c:
	$(MAKE) -C $(ROOT)/track2-comm-hc bench-fused-hc640-8c
