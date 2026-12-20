#pragma once

#ifdef DSPARK_RESIDENT_TARGET_K7
#include <dsv41_k7/config.hpp>
#endif

namespace resident {
#ifdef DSPARK_RESIDENT_TARGET_K7
inline constexpr int TargetRows = dsv41_k7::kStepRows;
#else
inline constexpr int TargetRows = 6;
#endif
}
