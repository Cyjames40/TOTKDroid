// Placed-heap alias vertex-cache / direct-bind policy and non-blocking blended async skip policy.
// Pure header shared by runtime/nvn/vulkan/exec.c and tools/test_s22_thermal.c.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    HEAP_VC_BUDGET_PLACED_8GB_MB = 256,   // conservative vcache cap on <10 GB RAM when guest heap is already placed (~2.1 GB)
    HEAP_VC_BUDGET_IMPORT_MB = 512,
    HEAP_VC_BUDGET_DEFAULT_MB = 768,
    HEAP_PLACED_LOW_RAM_THRESH_GB = 10,   // matches alias_memory.c (< 10 GB disables vk_vamm)
    HEAP_PROG_KEEP_DEFAULT = 1000,        // legacy Mali / low-RAM copy-mode program cap
    HEAP_PROG_KEEP_PLACED = 1500,         // placed-heap default: matches pipe_keep (1500) to avoid minute-8 eviction stutters
};

// LARECOMP_HEAP_DIRECT_VB (default 1): enables the placed-heap alias vertex-cache & direct VB/IB fast-path on
// devices where vk_vamm is off (< 10 GB RAM, e.g. Galaxy S22 8 GB). Set 0 to revert to legacy placed-heap behavior.
static inline bool heap_direct_vb_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Whether alias-only page write tracking + device-local vcache should cover [ALIAS_BASE, ALIAS_BASE + ALIAS_SIZE)
// while the guest heap at HEAP_BASE (0x340000000+) is GPU-placed (Turnip VK_EXT_map_memory_placed).
// Strictly gated off when vk_vamm has a non-zero budget (12 GB+ phones or explicit LARECOMP_VK_ALIAS_MB > 0) so
// mprotect write tracking never touches placed alias chunks, and never touches HEAP_BASE.
static inline bool heap_alias_vcache_should_enable(bool direct_vb_on, bool gmem_placed, bool hch_active,
                                                   bool host_import, bool vc_alias, uint64_t vamm_budget_bytes) {
    return direct_vb_on && gmem_placed && !hch_active && !host_import && vc_alias && vamm_budget_bytes == 0;
}

// Device-local vertex-cache byte budget. On < 10 GB RAM devices with a GPU-placed guest heap (~2.1 GB committed up
// front), cap the alias vertex cache to 256 MB (unless LARECOMP_VC_BUDGET_MB overrides it) so MemAvailable stays
// well above Android LMKD / compiler gate thresholds.
static inline uint64_t heap_vc_budget_bytes(bool gmem_placed, bool host_import, bool low_ram,
                                            uint64_t total_ram_bytes, long env_budget_mb) {
    if (env_budget_mb > 0) return (uint64_t)env_budget_mb << 20;
    uint64_t b = host_import ? ((uint64_t)HEAP_VC_BUDGET_IMPORT_MB << 20)
                             : ((uint64_t)HEAP_VC_BUDGET_DEFAULT_MB << 20);
    if (gmem_placed && !host_import && total_ram_bytes > 0 &&
        total_ram_bytes < ((uint64_t)HEAP_PLACED_LOW_RAM_THRESH_GB << 30)) {
        uint64_t cap = (uint64_t)HEAP_VC_BUDGET_PLACED_8GB_MB << 20;
        if (cap < b) b = cap;
    }
    if (low_ram && total_ram_bytes > 0 && total_ram_bytes / 12 < b) {
        b = total_ram_bytes / 12;
    }
    return b;
}

// LARECOMP_ASYNC_SKIP_BLENDED (default 1):
//   0 = off (legacy wait_no_depth blocks render thread on every no-depth / no-ds-test draw)
//   1 = safe default: blended overlays/VFX on every-frame targets skip 1 frame instead of stalling 200-450 ms,
//       while opaque full-screen composites, persistent targets, one-off targets (pause blur/LUT), and small
//       offscreen 3D icon renders still wait synchronously (zero black flashes, zero lost icons).
//   2 = aggressive: skip all non-strict no-depth draws (keeps persistent, one-off, and small offscreen safe).
static inline int async_skip_blended_mode_parse(const char *env_val) {
    if (!env_val || !*env_val) return 1;
    int v = atoi(env_val);
    if (v <= 0) return 0;
    return v >= 2 ? 2 : 1;
}

static inline bool async_skip_nodepth_allow(int mode, bool kkeep_strict, bool nodepth_draw, bool blended) {
    if (mode <= 0 || kkeep_strict || !nodepth_draw) return false;
    if (mode >= 2) return true;
    return blended;
}

// Program cache keep limit (LARECOMP_PROG_KEEP):
//   - Explicit env var overrides (0 = never evict, >0 = exact cap).
//   - When pipe_keep <= 0, program eviction stays disabled (0).
//   - With a GPU-placed guest heap (gmem_placed), raise default from 1000 to 1500 (matching pipe_keep) so hitting
//     1000 programs during extended open-world sprinting does not evict ~200 active programs and trigger re-compile stutters.
static inline int heap_prog_keep_limit(int pipe_keep_val, bool gmem_placed, const char *env_val) {
    if (env_val && *env_val) {
        int v = atoi(env_val);
        return v > 0 ? v : 0;
    }
    if (pipe_keep_val <= 0) return 0;
    return gmem_placed ? HEAP_PROG_KEEP_PLACED : HEAP_PROG_KEEP_DEFAULT;
}
