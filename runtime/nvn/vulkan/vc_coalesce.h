// Smart 64-page vc_flush coalescing policy (LARECOMP_VC_SMART_COALESCE).
// Pure header shared by runtime/nvn/vulkan/exec.c and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

static inline bool vc_smart_coalesce_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

typedef bool (*VcGapHasCooledFn)(uint64_t start_off, uint64_t end_off, void *ctx);

// Returns true when the next pending range starting at next_lo should coalesce into the current
// write-tracking query ending at cur_hi.
//   - Overlapping or directly adjacent ranges (next_lo <= cur_hi) always merge.
//   - When hot_cd is off, merges up to gap_bytes (standard 64-page coalescing).
//   - When hot_cd is on and smart_coalesce is off, enforces legacy gap=0 (no gap merging).
//   - When hot_cd is on and smart_coalesce is on, merges up to gap_bytes unless the gap
//     [cur_hi, next_lo) contains a cooled hot page.
static inline bool vc_coalesce_should_merge(uint64_t cur_hi, uint64_t next_lo, uint64_t gap_bytes, bool hot_cd,
                                            bool smart_coalesce, VcGapHasCooledFn gap_has_cooled, void *ctx) {
    if (next_lo <= cur_hi) return true;
    if (hot_cd && !smart_coalesce) return false;
    if (next_lo - cur_hi > gap_bytes) return false;
    if (hot_cd && gap_has_cooled && gap_has_cooled(cur_hi, next_lo, ctx)) return false;
    return true;
}
