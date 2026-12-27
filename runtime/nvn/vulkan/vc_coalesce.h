// Smart vc_flush coalescing, alias write-tracking reopen cap, and hot-page bypass probe policy.
// Pure header shared by runtime/nvn/vulkan/exec.c, runtime/platform/android.c, and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    VC_COALESCE_GAP_DEFAULT_PAGES = 64,  // full-heap / legacy copy mode: 256 KB coalescing gap
    VC_COALESCE_GAP_ALIAS_PAGES = 4,     // alias-only placed-heap mode: 16 KB gap avoids pulling non-vertex streaming pages into mprotect
    WT_REOPEN_DEFAULT_KB = 1024,         // full-heap write-tracking fault reopen cap each way (256 pages)
    WT_REOPEN_ALIAS_KB = 256,            // alias-only placed-heap fault reopen cap each way (64 pages)
    VC_HOT_BYPASS_DEFAULT_MB = 4,        // whole-entry hot-cooldown / bypass cap (larger pools use draw-start probe)
    VC_HOT_BYPASS_MAX_MB = 64,
    VC_HOT_PROBE_PAGES = 2,              // 8 KB draw-start probe window for large (> hot_bypass_max) pools
};

static inline bool vc_smart_coalesce_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Coalescing gap in bytes for vc_flush write-tracking queries.
// LARECOMP_VC_COALESCE_GAP_PAGES overrides when set and non-empty (0 = merge adjacent/overlapping only).
static inline uint64_t vc_coalesce_gap_bytes(bool alias_only, const char *env_pages_val, uint64_t page_size) {
    if (env_pages_val && *env_pages_val) {
        long p = atol(env_pages_val);
        if (p <= 0) return 0;
        if (p > 1024) p = 1024;
        return (uint64_t)p * page_size;
    }
    return (uint64_t)(alias_only ? VC_COALESCE_GAP_ALIAS_PAGES : VC_COALESCE_GAP_DEFAULT_PAGES) * page_size;
}

// Fault reopen window (in 4 KB pages, each way around the faulting page) for Android mprotect write tracking.
// Precedence: LARECOMP_WT_REOPEN_KB > LARECOMP_WT_FAULT_RUN_KB > default (256 KB alias-only, 1024 KB full-heap).
static inline uint64_t wt_reopen_pages(bool alias_only, const char *reopen_kb_env, const char *legacy_fault_run_kb_env) {
    long kb = alias_only ? WT_REOPEN_ALIAS_KB : WT_REOPEN_DEFAULT_KB;
    if (reopen_kb_env && *reopen_kb_env) kb = atol(reopen_kb_env);
    else if (legacy_fault_run_kb_env && *legacy_fault_run_kb_env) kb = atol(legacy_fault_run_kb_env);
    if (kb < 4) return 1;
    return (uint64_t)kb >> 2;
}

// Maximum range size eligible for whole-entry hot-cooldown / bypass (LARECOMP_VC_HOT_BYPASS_MB, default 4 MB).
static inline uint64_t vc_hot_bypass_max_bytes(const char *env_mb_val) {
    long mb = VC_HOT_BYPASS_DEFAULT_MB;
    if (env_mb_val && *env_mb_val) {
        long v = atol(env_mb_val);
        if (v > 0) mb = v > VC_HOT_BYPASS_MAX_MB ? VC_HOT_BYPASS_MAX_MB : v;
    }
    return (uint64_t)mb << 20;
}

// Selects the sub-range [out_lo, out_lo + out_size) (page-aligned offsets from VC_BASE) to check for cooled hot pages
// during vcache_lookup.
//   - Ranges <= hot_bypass_max check the whole [lo, hi).
//   - Larger pools (> hot_bypass_max, e.g. 8-64 MB shared alias vertex pools) probe only the draw's actual start
//     window (up to VC_HOT_PROBE_PAGES = 8 KB around probe_off, clamped to [lo, hi)) so hot streaming slices inside
//     large pools cleanly bypass via the transient ring without evicting static draws elsewhere in the same pool.
static inline void vc_hot_probe_range(uint64_t lo, uint64_t hi, uint64_t probe_off, uint64_t hot_bypass_max,
                                      uint64_t page_size, uint64_t *out_lo, uint64_t *out_size) {
    if (hi <= lo) {
        *out_lo = lo;
        *out_size = 0;
        return;
    }
    uint64_t span = hi - lo;
    if (span <= hot_bypass_max) {
        *out_lo = lo;
        *out_size = span;
        return;
    }
    uint64_t p = probe_off & ~(page_size - 1);
    if (p < lo || p >= hi) p = lo;
    uint64_t max_sz = (uint64_t)VC_HOT_PROBE_PAGES * page_size;
    uint64_t rem = hi - p;
    *out_lo = p;
    *out_size = rem < max_sz ? rem : max_sz;
}

typedef bool (*VcGapHasCooledFn)(uint64_t start_off, uint64_t end_off, void *ctx);

// Returns true when the next pending range starting at next_lo should coalesce into the current
// write-tracking query ending at cur_hi.
//   - Overlapping or directly adjacent ranges (next_lo <= cur_hi) always merge.
//   - When hot_cd is off, merges up to gap_bytes (standard coalescing).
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
