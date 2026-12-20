// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>
#include "draft_lm_k7.hpp"

namespace dsv41_k7::draft {
__aicore__ void launch_bound_markov_k7(uint64_t packet) {
    markov7(packet);
}

__aicore__ void launch_bound_accept_k7(uint64_t packet, int cluster, int role) {
    resident::accept_k7(bind<dsv41::aux::AcceptArgs>(packet), cluster, role);
}

__aicore__ void launch_bound_commit_k7(uint64_t packet, int cluster, int role) {
    resident::commit_k7(bind<dsv41::aux::CommitArgs>(packet), cluster, role);
}
}
