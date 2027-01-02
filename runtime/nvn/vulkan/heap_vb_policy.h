// Placed-heap alias vertex-cache / direct-bind policy and non-blocking blended async skip policy.
// Pure header shared by runtime/nvn/vulkan/exec.c and tools/test_s22_thermal.c.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

enum {
    HEAP_VC_BUDGET_PLACED_8GB_MB = 48,    // p19: unified 48 MB vcache cap on <=8 GB (down from 64 MB placed / 601 MB copy)
    HEAP_VC_BUDGET_COPY_8GB_MB = 48,      // p19: unified 48 MB vcache cap on <=8 GB GPU-Mem-Off (prevents 114-601 MB climb)
    HEAP_VC_BUDGET_IMPORT_MB = 512,
    HEAP_VC_BUDGET_DEFAULT_MB = 768,
    HEAP_PLACED_LOW_RAM_THRESH_GB = 10,   // matches alias_memory.c (< 10 GB disables vk_vamm)
    HEAP_PROG_KEEP_DEFAULT = 1000,        // unified <=8 GB & low-RAM program cap (1000 in BOTH GPU-Mem-On & Off)
    HEAP_PROG_KEEP_PLACED = 1000,         // p19: unified 1000 program cap on <=8 GB in BOTH GPU-Mem-On & Off
    HEAP_RING_CHUNK_DEFAULT_MB = 64,      // normal transient ring chunk size
    HEAP_RING_CHUNK_TIGHT_MB = 16,        // transient ring chunk size on non-8GB low-RAM (avoids +192 MB bursts)
    HEAP_RING_CHUNK_TIGHT_8GB_MB_P26 = 8, // p26: 8 MB transient ring chunks on <=8 GB (16 MB keep=2 / 24 MB max=3)
    HEAP_RING_KEEP_DEFAULT = 4,           // normal transient ring kept chunk count
    HEAP_RING_KEEP_TIGHT = 2,             // kept chunk count on low-RAM or <=8 GB (32 MB steady state vs 256 MB)
    HEAP_RING_IDLE_FRAMES_DEFAULT = 300,  // ~10 s at 30 fps
    HEAP_RING_IDLE_FRAMES_TIGHT = 150,    // ~5 s at 30 fps (~2.5 s at 60 fps menus) for oversized chunks
    HEAP_RING_OVERFLOW_IDLE_FRAMES_TIGHT = 45, // p19: 45f (~1.5 s at 30 fps) fast-reclaim for chunk #3+ above keep=2
    HEAP_VMA_BLOCK_TIGHT_MB = 2,          // p15/p16: 2 MB VMA blocks on non-8GB low-RAM
    HEAP_VMA_BLOCK_TIGHT_8GB_MB_P23 = 1,  // p23: 1 MB VMA blocks on <=8 GB tight RAM (cuts 70-74 MB VMA slack)
    HEAP_TEX_BUDGET_PLACED_8GB_MB = 285,  // p16/p19: 285 MB GPU texture/RT cap on <=8 GB in BOTH GPU-Mem-On & Off
    HEAP_TEX_EVICT_LOW_WATER_PCT = 82,    // budget eviction low-water target (82% of budget: ~233 MB at 285 MB)
    HEAP_TEX_EMERGENCY_OVER_MB = 16,      // live_bytes > budget + 16 MB uses emergency cooldown (or prealloc ceiling bypass when !low_yield)
    HEAP_TEX_PREALLOC_EVICT_MIN_BYTES = (4 << 20), // >= 4 MB texture/RT alloc while over budget triggers pre-alloc eviction
    HEAP_TEX_EVICT_COOLDOWN_FRAMES = 90,  // minimum frames between non-emergency general texture budget eviction passes
    HEAP_TEX_EMERGENCY_COOLDOWN_FRAMES = 45, // minimum 45-frame (~1.5 s) cooldown between emergency evictions to prevent per-frame microdip storms
    HEAP_TEX_LOW_YIELD_BACKOFF_FRAMES = 90,  // 90-frame (~3 s) backoff whenever an eviction pass frees < 4 MB (prevents 0 MB loops)
    HEAP_TEX_LOW_YIELD_MIN_BYTES = (4 << 20), // < 4 MB freed in an eviction pass triggers 90-frame low-yield backoff
    HEAP_TEX_EVICT_IDLE_FRAMES_DEFAULT = 150,  // ~5 s at 30 fps (~2.5 s at 60 fps menus) before normal general texture eviction
    HEAP_TEX_EMERGENCY_IDLE_FRAMES = 12,  // fallback emergency idle floor (still fence-completed & non-pinned) during Scope/Map spikes
    HEAP_STALE_RT_IDLE_FRAMES_PLACED_8GB = 60, // ~2 s at 30 fps before trimming stale >4 MB menu/map/scope RTs on <=8 GB
    HEAP_STALE_UI_RT_MAX_BYTES = (4 << 20),    // <= 4 MB UI/blur RTs keep warm across D-pad weapon/shield quick-switches
    HEAP_STALE_UI_RT_IDLE_FRAMES = 300,        // ~10 s at 30 fps idle grace for <= 4 MB UI/blur RTs before stale RT trimming
    HEAP_RELOAD_RT_IDLE_FRAMES = 12,      // prompt stale-RT trim idle floor on [synclag] off save-reload transitions
    HEAP_TEX_PRESENTED_HOLD_FRAMES = 120, // protect active swapchain/screen presentation targets presented within the last 120 frames
    HEAP_TEX_DEDICATED_MIN_BYTES = (256 << 10), // >= 256 KB sampled images get dedicated VkDeviceMemory on tight RAM
    HEAP_RT_DEDICATED_MIN_BYTES = (2 << 20),    // > 2 MB RTs get dedicated VkDeviceMemory; <= 2 MB UI/blur RTs stay in VMA blocks
    HEAP_VC_DEDICATED_MIN_BYTES = (256 << 10),  // >= 256 KB vcache buffers get dedicated VkDeviceMemory on tight RAM
    HEAP_TEX_HUGE_PARTIAL_MIN_BYTES = (8 << 20), // >= 8 MB CPU-backed textures (e.g. 5120x5120 fmt 0x49) use partial WriteTexels uploads
    HEAP_WB_SMALL_SLOTS = 256,                  // 256 x 4 KB = 1.0 MB small write-back slots
    HEAP_WB_MED_SLOT_BYTES = (64 << 10),        // 64 KB medium write-back slots (covers 8..64 KB terrain normal/height mips)
    HEAP_WB_MED_SLOTS_TIGHT = 48,               // p20: 48 x 64 KB = 3.0 MB medium tier on <=8 GB (BOTH modes)
    HEAP_WB_MED_SLOTS_DEFAULT = 96,             // 96 x 64 KB = 6.0 MB medium write-back tier on 12 GB+
    HEAP_WB_LARGE_SLOT_BYTES = (320 << 10),     // p17/p20: 320 KB large write-back slots (covers 260x260 terrain tiles)
    HEAP_WB_LARGE_SLOTS_TIGHT = 24,             // p20: 24 x 320 KB = 7.5 MB on <=8 GB (24+8=32 terrain tile slots; 19.5 MB total)
    HEAP_WB_LARGE_SLOTS_DEFAULT = 64,           // p17: 64 x 320 KB = 20.0 MB on 12 GB+
    HEAP_WB_TIER_SMALL = 0,
    HEAP_WB_TIER_MED = 1,
    HEAP_WB_TIER_LARGE = 2,
    HEAP_WB_TIER_BIG = 3,
    HEAP_WB_BIG_SLOTS_DEFAULT = 12,       // p17: 12 x 1 MB big slots (1 + 6 + 20 + 12 = 39.0 MB total on 12 GB+)
    HEAP_WB_BIG_SLOTS_TIGHT = 8,          // p20: 8 x 1 MB big slots (1 + 3 + 7.5 + 8 = 19.5 MB total on <=8 GB; 2x big slots vs p19!)
    HEAP_WB_BIG_SLOTS_MIN = 4,            // minimum tunable LARECOMP_WB_MB slots
    HEAP_WB_BIG_SLOTS_MAX = 64,           // maximum tunable LARECOMP_WB_MB slots
    HEAP_TEX_SMALL_ICON_MAX_DIM = 512,    // protect small offscreen 3D icon renders (e.g. fused weapon icons <= 512x512) from RT eviction
    HEAP_FONT_ATLAS_WIDTH = 2048,         // TotK's primary dynamic CPU-written 2D R8 font glyph atlas width
    HEAP_FONT_ATLAS_HEIGHT = 4096,        // TotK's primary dynamic CPU-written 2D R8 font glyph atlas height
    HEAP_FONT_ATLAS_SLICES = 16,          // 16 slices hashed in parallel on every bound frame
    HEAP_FONT_ATLAS_FULL_UPLOAD_MAX_BYTES = (8 << 20), // <= 8 MB guarded glyph atlases use full verified upload on change
    HEAP_PIPE_KEEP_PLACED_8GB = 1800,     // p19: unified 1800 graphics pipeline cap on <=8 GB in BOTH modes (stops GPU-Mem-Off 1500 thrash)
    HEAP_PIPE_KEEP_LOW_RAM = 1500,        // legacy non-placed low-RAM / non-Adreno graphics pipeline cap
    HEAP_PIPE_BURST_SLACK = 128,          // overshoot above pipe_keep that triggers immediate burst LRU pruning
    HEAP_PIPE_EVICT_SLICE_MAX = 32,       // max unused VkPipelines destroyed per frame during normal time-sliced pruning (0 = uncapped on OOM)
    HEAP_SYNCLAG_MENU_HOLD_FRAMES = 180,  // ~6 s grace hold keeping synclag steady across brief weapon/shield quick-switch & menu pauses
    HEAP_POST_MENU_SETTLE_FRAMES = 45,    // ~1.5 s post-menu settle window deferring normal cooldown texture eviction (emergency >+16 MB still allowed)
    HEAP_TEX_EVICT_SLICE_MAX_COUNT = 48,  // max textures evicted per frame during normal time-sliced cooldown eviction
    HEAP_TEX_EVICT_SLICE_MAX_BYTES = (16 << 20), // max bytes evicted per frame during normal time-sliced cooldown eviction (16 MB)
    HEAP_TEX_EVICT_EMERG_SLICE_MAX_COUNT = 32,   // p13: max textures/frame during soft emergency (>+16 MB / prealloc) to prevent 91-141 ms KGSL free hitches
    HEAP_TEX_EVICT_EMERG_SLICE_MAX_BYTES = (24 << 20), // p13: max bytes/frame during soft emergency (drains 72 MB across 3 smooth frames)
    HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT = 512,    // hard-OOM / reload-trim uncapped-byte eviction cap
    HEAP_TEX_PROACTIVE_HEADROOM_MB = 25,         // p15: soft-watermark headroom below budget (225 MB on 250 MB budget)
    HEAP_TEX_PROACTIVE_TARGET_MB = 40,           // p15: soft-watermark drain target below budget (210 MB on 250 MB budget)
    HEAP_TEX_PROACTIVE_SLICE_MAX_COUNT = 24,     // p13: max non-RT/non-guarded textures evicted per frame in proactive trim
    HEAP_TEX_PROACTIVE_SLICE_MAX_BYTES = (10 << 20), // p13: max bytes evicted per frame in proactive trim (10 MB)
    HEAP_TEX_PROACTIVE_COOLDOWN_FRAMES = 60,     // p13: ~2 s cooldown between completed proactive soft-watermark drains
    HEAP_DRS_RT_TRIM_WINDOW_FRAMES = 90,         // p13: ~3 s window after EcoDrsLatch scale change for orphaned RS_SCENE RT cleanup
    HEAP_DRS_RT_IDLE_FRAMES = 6,                 // p13: minimum idle frames for fence-retired previous-resolution RS_SCENE RTs
    HEAP_DRS_RT_PRE_GRACE_FRAMES = 3,            // p15: covers async 1-frame-ahead + transition-frame old-scale RTs
    HEAP_DRS_RT_SLICE_MAX_COUNT = 8,             // p13: max orphaned DRS RS_SCENE RTs destroyed per frame
    HEAP_SCUDO_PURGE_ALL_MIN_API = 34,           // p16: Android 14+ (API 34+) supports Bionic Scudo M_PURGE_ALL (-104)
    HEAP_SUB_DESC_OVERFLOW_IDLE_REUSES = 64,     // p15: destroy idle Sub::pools[1..npools-1] after 64 consecutive slot reuses without overflow
    HEAP_STALE_RT_SLICE_MAX_COUNT = 16,          // p13: max stale RTs trimmed per frame in Pass 1 (prevents Map/Scope exit burst hitch)
    HEAP_TEX_EVICT_STALE_BUCKET_FRAMES = 60,     // p13: ~2 s age cohort for >=idle stale textures (evicts large textures first -> fewer KGSL frees)
    HEAP_TEX_EVICT_WARM_BUCKET_FRAMES = 16,      // p13: ~0.5 s age cohort for emergency-only (<idle) textures (strictly after all >=idle textures)
    HEAP_TEX_PAGEOUT_NONE = 0,            // do not advise/reclaim guest texture pages
    HEAP_TEX_PAGEOUT_KEEP = 1,            // MADV_PAGEOUT (fallback MADV_COLD): move to swap/zram, contents preserved
    HEAP_TEX_PAGEOUT_ZERO = 2,            // MADV_DONTNEED: zero pages (never permitted for ALIAS_BASE or placed HEAP_BASE)
};

// True on <= 8 GB class Android devices (< 10 GB total RAM, e.g. 6-8 GB phones reporting ~5.5-7.6 GB)
// across BOTH GPU-Mem-On (placed-heap) and GPU-Mem-Off (copy) modes so Samsung Game Hub survives lmkd.
static inline bool heap_tight_ram_8gb(uint64_t total_ram_bytes) {
    return total_ram_bytes > 0 &&
           total_ram_bytes < ((uint64_t)HEAP_PLACED_LOW_RAM_THRESH_GB << 30);
}

// Optional diagnostic override LARECOMP_TIGHT_8GB=0 (default 1 on < 10 GB devices).
static inline bool heap_tight_ram_8gb_env(uint64_t total_ram_bytes, const char *env_val) {
    if (env_val && *env_val) return atoi(env_val) != 0;
    return heap_tight_ram_8gb(total_ram_bytes);
}

// True when a GPU-placed guest heap (~2.1 GB pinned up front) runs on < 10 GB RAM (e.g. 8 GB devices reporting ~7.4 GB).
static inline bool heap_placed_tight_ram(bool gmem_placed, uint64_t total_ram_bytes) {
    return gmem_placed && heap_tight_ram_8gb(total_ram_bytes);
}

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

// Device-local vertex-cache byte budget:
//   - Explicit LARECOMP_VC_BUDGET_MB > 0 always overrides.
//   - < 10 GB RAM (<= 8 GB class, unified across BOTH modes in p19):
//       * GPU-Mem-On (gmem_placed): 64 MB (caches ALIAS_BASE only; HEAP_BASE is zero-copy placed).
//       * GPU-Mem-Off (!gmem_placed, !host_import): 128 MB (caches HEAP_BASE + ALIAS_BASE without thrashing, -640 MB vs 768 MB).
//   - low_ram (<= 4 GB or Video > RAM saving On): further bounded by total_ram / 12.
//   - 12 GB+ devices: 768 MB (512 MB host_import).
static inline uint64_t heap_vc_budget_bytes(bool gmem_placed, bool host_import, bool low_ram,
                                            uint64_t total_ram_bytes, long env_budget_mb) {
    if (env_budget_mb > 0) return (uint64_t)env_budget_mb << 20;
    uint64_t b = host_import ? ((uint64_t)HEAP_VC_BUDGET_IMPORT_MB << 20)
                             : ((uint64_t)HEAP_VC_BUDGET_DEFAULT_MB << 20);
    if (!host_import && heap_tight_ram_8gb(total_ram_bytes)) {
        uint64_t cap = (uint64_t)(gmem_placed ? HEAP_VC_BUDGET_PLACED_8GB_MB : HEAP_VC_BUDGET_COPY_8GB_MB) << 20;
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

// Guarded variant for draw_: ONLY allows async-skipping blended no-depth-test draws when a depth target IS bound on an
// in-world 3D scene pass (RS_SCENE = 1). Pure 2D passes (!has_depth_rt), final composition / UI / HUD targets
// (RS_OUT = 2), and save-load / title transitions (!in_world) always wait synchronously so UI text never drops and
// loading screens never flicker across double-buffered targets.
static inline bool async_skip_nodepth_allow_ex(int mode, bool kkeep_strict, bool has_depth_rt, uint8_t rs_group,
                                               bool in_world, bool nodepth_draw, bool blended) {
    if (!has_depth_rt || rs_group != 1u || !in_world) return false;
    return async_skip_nodepth_allow(mode, kkeep_strict, nodepth_draw, blended);
}

// LARECOMP_HEAP_DIRECT_UBO (default 1): enables zero-copy placed-heap UBO binding (where safe against CPU-write and
// sync_lag hazards), placed-heap cbwin snapshot+patch sharing, and active-chunk cross-submission UBO deduplication.
static inline bool heap_direct_ubo_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Zero-corruption direct placed-heap UBO eligibility:
//   - Requires LARECOMP_HEAP_DIRECT_UBO=1 (or explicit force_all_direct), gmem_placed, non-empty size <= max_ubo_range,
//     [addr, addr + size) inside [heap_base, heap_base + gmem_size), and (addr - heap_base) aligned to min_ubo_align.
//   - Rejects ranges touched by mid-command-list UpdateUniformBuffer (inline_marked), pending GPU buffer copies
//     (bcopy_pend), or CPU-side widescreen/upsample constant patching (needs_cpu_patch).
//   - sync_lag safety: immutable shader compiler constant banks (is_const_bank, cb1) are always safe to bind directly
//     even while sync_lag lets the CPU run 1 frame ahead; mutable game constant buffers (cb3+) bind directly only when
//     sync_lag is inactive (!sync_lag_active) or LARECOMP_UBO_DIRECT=1 explicitly forces direct game UBOs.
static inline bool heap_ubo_direct_eligible(bool direct_ubo_on, bool gmem_placed, uint64_t addr, uint64_t size,
                                            uint64_t heap_base, uint64_t gmem_size, uint64_t min_ubo_align,
                                            uint64_t max_ubo_range, bool is_const_bank, bool sync_lag_active,
                                            bool force_all_direct, bool inline_marked, bool bcopy_pend,
                                            bool needs_cpu_patch) {
    if ((!direct_ubo_on && !force_all_direct) || !gmem_placed || !size || size > max_ubo_range) return false;
    if (inline_marked || bcopy_pend || needs_cpu_patch) return false;
    if (addr < heap_base || addr - heap_base > gmem_size || size > gmem_size - (addr - heap_base)) return false;
    uint64_t off = addr - heap_base;
    if (min_ubo_align > 1) {
        if ((min_ubo_align & (min_ubo_align - 1ull)) == 0ull) {
            if ((off & (min_ubo_align - 1ull)) != 0ull) return false;
        } else if ((off % min_ubo_align) != 0ull) {
            return false;
        }
    }
    if (!is_const_bank && sync_lag_active && !force_all_direct) return false;
    return true;
}

// Whether cbwin (submission-scoped 64 KB UBO snapshot + tiny per-draw row patch buffer) should be active:
//   - Explicit LARECOMP_CB_WINDOW (cbwin_env == 0 or 1) wins when gmem_placed or gcopy_mode is active.
//   - Otherwise enabled ONLY on Mali proprietary copy-mode (NEVER auto-enabled on Turnip placed-heap when
//     LARECOMP_HEAP_DIRECT_UBO=1, because flipping MW_TF_CB_WINDOW invalidates all .smeta shader caches).
static inline bool heap_cbwin_placed_should_enable(int cbwin_env, bool direct_ubo_on, bool gmem_placed,
                                                   bool gcopy_mode, bool mali_prop) {
    (void)direct_ubo_on;
    if (cbwin_env >= 0) return cbwin_env != 0 && (gmem_placed || gcopy_mode);
    return !gmem_placed && gcopy_mode && mali_prop;
}

// Graphics pipeline keep limit (LARECOMP_PIPE_KEEP):
//   - Explicit env var overrides (0 = never evict, >0 = exact cap).
//   - Mali with >= 7 GB RAM (or RAM saving off): 3800.
//   - <= 8 GB unified tight RAM (placed_tight_ram, >= 6 GB even if RAM saving toggled): 1800 (stops 1500 thrash).
//   - Non-Adreno or <= 4 GB low-RAM: 1500.
//   - 12 GB+ Adreno: 0 (unlimited).
static inline int heap_pipe_keep_limit(bool is_mali, bool is_adreno, bool low_ram, bool placed_tight_ram,
                                       long total_mb, const char *env_val) {
    if (env_val && *env_val) {
        int v = atoi(env_val);
        return v > 0 ? v : 0;
    }
    if (is_mali && (!low_ram || total_mb >= 7000)) return 3800;
    if (placed_tight_ram && (!low_ram || total_mb >= 6000)) return HEAP_PIPE_KEEP_PLACED_8GB;
    if (!is_adreno || low_ram) return HEAP_PIPE_KEEP_LOW_RAM;
    return 0;
}

// True when pipe_evict() should run now: immediately on OOM or when live pipelines burst past keep + 128 (so Scope/Map
// compile bursts cannot overshoot LARECOMP_PIPE_KEEP by +400-500 while waiting for the 10 s periodic timer), or at the
// 10 s periodic check whenever live > keep.
static inline bool heap_pipe_should_evict(int live_pipes, int keep, bool oom, uint32_t now_s, uint32_t next_s,
                                          bool *out_burst) {
    bool burst = keep > 0 && live_pipes > keep + HEAP_PIPE_BURST_SLACK;
    if (out_burst) *out_burst = burst;
    if (oom) return live_pipes > 0;
    if (keep <= 0 || live_pipes <= keep) return false;
    if (burst) return true;
    return now_s >= next_s;
}

// Adaptive per-frame pipeline destruction cap for time-sliced pipe_evict():
//   - 0 (uncapped) on OOM
//   - strictly capped at 32/frame (HEAP_PIPE_EVICT_SLICE_MAX) for all non-OOM pruning so pipeline destruction
//     never spikes frame times or contends with background shader/pipeline compilers.
static inline int heap_pipe_evict_slice_cap_ex(bool oom, int live_pipes, int keep_limit) {
    (void)live_pipes;
    (void)keep_limit;
    if (oom) return 0;
    return HEAP_PIPE_EVICT_SLICE_MAX;
}

static inline int heap_pipe_evict_target_count(int keep, bool burst) {
    if (keep <= 0) return 0;
    (void)burst;
    return (keep * 92) / 100;
}

static inline int heap_pipe_evict_slice_cap(bool oom) {
    return heap_pipe_evict_slice_cap_ex(oom, 0, 0);
}

// Time-sliced trigger for pipe_evict() (called on each submission, ~12x/frame):
//   - OOM: runs immediately, uncapped.
//   - Active multi-frame drain (draining == true): runs at most ONE 32-pipeline slice per frame across consecutive
//     frames until live_pipes <= drain_target.
//   - Idle (!draining): starts a new drain when live_pipes > keep + 128 (burst) or live_pipes > keep && now_s >= next_s.
static inline bool heap_pipe_should_evict_slice(int live_pipes, int keep, bool oom, uint32_t now_s, uint32_t next_s,
                                                uint64_t now_frame, uint64_t last_slice_frame, bool draining,
                                                int drain_target, bool *out_burst, bool *out_continue_drain) {
    if (out_burst) *out_burst = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (oom) return live_pipes > 0;
    if (keep <= 0) return false;
    bool burst = live_pipes > keep + HEAP_PIPE_BURST_SLACK;
    if (out_burst) *out_burst = burst;
    if (draining) {
        if (live_pipes <= drain_target) return false;
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    if (live_pipes <= keep) return false;
    return burst || now_s >= next_s;
}

// LARECOMP_SYNCLAG_MENU_HOLD (default 1): keeps synclag active across brief (<180 frames / ~6 s) D-Pad weapon/shield
// quick-switch strips and brief menu pauses so gameplay resumption never stalls on a 49-159 ms synchronous GPU wait,
// while still allowing immediate [synclag] off on title screens, save reloads, or full loading screens (>= 180 frames).
static inline bool heap_synclag_menu_hold_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_synclag_hold_allow(bool menu_hold_on, bool on_title, uint64_t world_since, uint64_t now_frame,
                                           uint64_t scene_frame, uint64_t lag_settle, bool world) {
    if (!world_since || now_frame < world_since || now_frame - world_since < lag_settle) return false;
    if (world) return true;
    if (!menu_hold_on || on_title || !scene_frame) return false;
    if (now_frame < scene_frame) return (scene_frame - now_frame) <= 4ull;
    return (now_frame - scene_frame) < (uint64_t)HEAP_SYNCLAG_MENU_HOLD_FRAMES;
}

// LARECOMP_UBO_FRAME_DEDUP (default 1 on placed-heap, 0 otherwise unless opted in): zero-hash same-frame
// cross-submission UBO deduplication for gcopy (keeps 4-way gcopy entries alive across all ~12 submissions of a frame,
// invalidating overlapping ranges on CMD_UPDATE_UNIFORM_BUFFER / GPU writebacks / buffer copies, and clearing at frame end).
static inline bool heap_ubo_frame_dedup_env_on(const char *env_val, bool gmem_placed) {
    if (env_val && *env_val) return atoi(env_val) != 0;
    return gmem_placed;
}

// Overflow-safe half-open range overlap test: [addr, addr + size) intersects [lo, hi).
static inline bool heap_ubo_range_overlaps(uint64_t addr, uint64_t size, uint64_t lo, uint64_t hi) {
    if (!size || hi <= lo) return false;
    uint64_t end = (UINT64_MAX - addr < size) ? UINT64_MAX : (addr + size);
    return addr < hi && lo < end;
}

// Active cache key for gcopy: frame-scoped when frame_dedup is enabled, submission-scoped otherwise.
static inline uint64_t heap_ubo_dedup_key(bool frame_dedup, uint64_t frame_id, uint64_t pending_seq, uint64_t gen) {
    uint64_t base = frame_dedup ? (frame_id ? frame_id : 1ull) : pending_seq;
    return (base & ((1ull << 40) - 1ull)) | (gen << 40);
}

// Validates a 4-way gcopy entry hit:
//   - Vertex/index copies (is_vtx) stay strictly submission-scoped (entry_sub_seq == pending_seq).
//   - UBO/const copies stay valid across submissions within the same frame when frame_dedup is active.
static inline bool heap_ubo_dedup_entry_valid(bool frame_dedup, bool is_vtx, uint64_t entry_key, uint64_t active_key,
                                              uint64_t entry_sub_seq, uint64_t pending_seq, uint64_t entry_addr,
                                              uint64_t entry_size, uint64_t want_addr, uint64_t want_size,
                                              bool allow_larger) {
    if (entry_key != active_key || entry_addr != want_addr) return false;
    if ((is_vtx || !frame_dedup) && entry_sub_seq != pending_seq) return false;
    return entry_size == want_size || (allow_larger && entry_size > want_size);
}

// True while a transient ring chunk is pinned by same-frame gcopy entries and must not be reused or retired until frame end.
static inline bool heap_ring_chunk_pinned_for_frame(uint64_t chunk_frame_pin, uint64_t cur_frame_id) {
    return chunk_frame_pin != 0 && chunk_frame_pin == cur_frame_id;
}

// Program cache keep limit (LARECOMP_PROG_KEEP):
//   - Explicit env var overrides (0 = never evict, >0 = exact cap).
//   - When pipe_keep <= 0, program eviction stays disabled (0).
//   - With a GPU-placed guest heap (gmem_placed), use 1250 so extended open-world traversal & Ultrahand sessions
//     avoid hitting the 1000-program cap every minute while adding only ~12-15 MB host RAM.
static inline int heap_prog_keep_limit(int pipe_keep_val, bool gmem_placed, const char *env_val) {
    if (env_val && *env_val) {
        int v = atoi(env_val);
        return v > 0 ? v : 0;
    }
    if (pipe_keep_val <= 0) return 0;
    return gmem_placed ? HEAP_PROG_KEEP_PLACED : HEAP_PROG_KEEP_DEFAULT;
}

// Gentle program eviction target (90% of keep, matching pipe_evict's 92% instead of dumping 20% in one burst).
static inline int heap_prog_evict_target_count(int keep) {
    if (keep <= 0) return 0;
    return (keep * 90) / 100;
}

// Transient ring chunk size (LARECOMP_RING_CHUNK_MB overrides when > 0, clamped to 4..256 MB).
// p26: On <= 8 GB tight RAM (placed_tight_ram), use 8 MB chunks (16 MB steady keep=2, 24 MB burst max=3);
// on non-8GB low-RAM (<= 4 GB), keep 16 MB; on 12 GB+, keep 64 MB.
static inline uint64_t heap_ring_chunk_size_bytes(bool low_ram, bool placed_tight_ram, long env_chunk_mb) {
    if (env_chunk_mb > 0) {
        long mb = env_chunk_mb < 4 ? 4 : (env_chunk_mb > 256 ? 256 : env_chunk_mb);
        return (uint64_t)mb << 20;
    }
    if (placed_tight_ram) return (uint64_t)HEAP_RING_CHUNK_TIGHT_8GB_MB_P26 << 20;
    return (uint64_t)(low_ram ? HEAP_RING_CHUNK_TIGHT_MB : HEAP_RING_CHUNK_DEFAULT_MB) << 20;
}

// Transient ring kept chunk count (LARECOMP_RING_KEEP overrides when > 0, clamped to 1..16).
// On low-RAM or < 10 GB RAM with GPU-placed guest heap, keep 2 chunks (32 MB steady state) instead of 4 (256 MB).
static inline int heap_ring_keep_count(bool low_ram, bool placed_tight_ram, long env_keep) {
    if (env_keep > 0) {
        long k = env_keep < 1 ? 1 : (env_keep > 16 ? 16 : env_keep);
        return (int)k;
    }
    return (low_ram || placed_tight_ram) ? HEAP_RING_KEEP_TIGHT : HEAP_RING_KEEP_DEFAULT;
}

// Idle frame threshold before retiring extra / oversized transient ring chunks (LARECOMP_RING_IDLE_FRAMES overrides).
static inline uint64_t heap_ring_idle_frames(bool low_ram, bool placed_tight_ram, long env_idle_frames) {
    if (env_idle_frames > 0) {
        long f = env_idle_frames < 30 ? 30 : (env_idle_frames > 3600 ? 3600 : env_idle_frames);
        return (uint64_t)f;
    }
    return (low_ram || placed_tight_ram) ? (uint64_t)HEAP_RING_IDLE_FRAMES_TIGHT : (uint64_t)HEAP_RING_IDLE_FRAMES_DEFAULT;
}

// p15: Fast-reclaim chunk #3+ (nchunks > keep) after 60 frames (~2 s at 30 fps) on tight RAM instead of holding burst
// ring allocations for 150 frames, while keeping the full idle window for oversized chunks within keep.
static inline uint64_t heap_ring_effective_idle_frames(int nchunks, int keep, uint64_t idle_frames, bool tight) {
    if (tight && nchunks > keep && idle_frames > (uint64_t)HEAP_RING_OVERFLOW_IDLE_FRAMES_TIGHT)
        return (uint64_t)HEAP_RING_OVERFLOW_IDLE_FRAMES_TIGHT;
    return idle_frames;
}

// Use dedicated VMA allocations for transient ring chunks on low-RAM or < 10 GB GPU-placed heap so destroying idle
// burst chunks immediately returns VkDeviceMemory to the driver/OS instead of remaining pinned in shared VMA blocks.
static inline bool heap_ring_dedicated_alloc(bool low_ram, bool placed_tight_ram) {
    return low_ram || placed_tight_ram;
}

// VMA preferredLargeHeapBlockSize (LARECOMP_VMA_BLOCK_MB overrides when > 0, clamped to 1..256 MB; 0 = VMA default 256 MB).
// p23: On <= 8 GB tight RAM (placed_tight_ram), cap VMA blocks at 1 MB (down from 2 MB) to cut 70-74 MB of VMA
// fragmentation slack while keeping < 256 KB textures pooled; non-8GB low-RAM keeps 2 MB; 12 GB+ keeps VMA default.
static inline uint64_t heap_vma_block_size_bytes(bool low_ram, bool placed_tight_ram, long env_block_mb) {
    if (env_block_mb > 0) {
        long mb = env_block_mb < 1 ? 1 : (env_block_mb > 256 ? 256 : env_block_mb);
        return (uint64_t)mb << 20;
    }
    if (placed_tight_ram) return (uint64_t)HEAP_VMA_BLOCK_TIGHT_8GB_MB_P23 << 20;
    return low_ram ? ((uint64_t)HEAP_VMA_BLOCK_TIGHT_MB << 20) : 0ull;
}

// Whether a non-active, completed transient ring chunk should be destroyed and returned to Vulkan.
// Retires chunks above `keep` OR any oversized chunk (> target_chunk_bytes) once idle for `idle_frames`
// (or immediately if the frame counter reset on reboot).
static inline bool heap_ring_should_retire_chunk(int nchunks, int keep, uint64_t chunk_bytes,
                                                 uint64_t target_chunk_bytes, bool is_active,
                                                 uint64_t chunk_seq, uint64_t done_seq,
                                                 uint64_t chunk_frame, uint64_t now_frame,
                                                 uint64_t idle_frames) {
    if (is_active || chunk_seq > done_seq) return false;
    bool over_keep = nchunks > keep;
    bool oversized = chunk_bytes > target_chunk_bytes;
    if (!over_keep && !oversized) return false;
    if (now_frame >= chunk_frame && now_frame - chunk_frame < idle_frames) return false;
    return true;
}

// Selects an existing reusable chunk index for a transient allocation of `size` bytes, or -1 to allocate a new chunk.
// Prefers normal-sized chunks (<= target_chunk_bytes) for normal allocations so oversized burst chunks remain unpicked
// and age out via retirement. When only an oversized free chunk exists and `nchunks <= keep`, returns -1 so a normal
// chunk is allocated instead of keeping the oversized burst chunk permanently hot.
static inline int heap_ring_pick_chunk(int nchunks, int active, int keep, uint64_t size,
                                       uint64_t target_chunk_bytes, uint64_t done_seq,
                                       const uint64_t *chunk_sizes, const uint64_t *chunk_seqs) {
    int fallback_oversized = -1;
    for (int i = 0; i < nchunks; i++) {
        if (i == active || chunk_seqs[i] > done_seq || chunk_sizes[i] < size) continue;
        if (size <= target_chunk_bytes && chunk_sizes[i] > target_chunk_bytes) {
            if (fallback_oversized < 0) fallback_oversized = i;
            continue;
        }
        return i;
    }
    if (fallback_oversized >= 0 && nchunks > keep) return fallback_oversized;
    return -1;
}

// LARECOMP_ALIAS_TEX_PAGEOUT (default 1): enables MADV_PAGEOUT (contents kept in swap, never MADV_DONTNEED) for
// write-tracked CPU-uploaded guest textures in ALIAS_BASE ([ALIAS_BASE, ALIAS_BASE + ALIAS_SIZE), outside the
// GPU-placed heap at HEAP_BASE so shaders never access them by pointer).
static inline bool heap_alias_tex_pageout_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_tex_addr_in_region(uint64_t addr, uint64_t size, uint64_t base, uint64_t region_size) {
    return size > 0 && addr >= base && addr - base <= region_size && size <= region_size - (addr - base);
}

// Decides which guest-RAM reclamation advice (HEAP_TEX_PAGEOUT_*) is safe after uploading a static sampled texture:
//   - ALIAS_BASE ([alias_base, alias_base + alias_size)): anonymous private CPU RAM outside HEAP_BASE (shaders never
//     access it by BDA pointer). Eligible for MADV_PAGEOUT (HEAP_TEX_PAGEOUT_KEEP, NEVER MADV_DONTNEED) when
//     LARECOMP_ALIAS_TEX_PAGEOUT=1, not inside a GPU-placed vk_vamm chunk, not explicitly disabled by
//     LARECOMP_TEX_DISCARD=0, and either placed-heap mode or tex_discard_mode > 0 is active.
//   - HEAP_BASE ([heap_base, heap_base + heap_max)):
//       * When heap_placed == true (VK_EXT_map_memory_placed / shared-file / AHB GPU heap): ALWAYS skipped (NONE)
//         because KGSL/Vulkan GPU pages are device-mapped, accessed by shader BDA pointers, and not write-tracked.
//       * When heap_placed == false (copy mode): preserves legacy tex_discard_mode (0/1/2).
//   - Any address outside both regions: NONE.
static inline int heap_tex_pageout_kind(uint64_t addr, uint64_t size, uint64_t alias_base, uint64_t alias_size,
                                        uint64_t heap_base, uint64_t heap_max, bool heap_placed, bool vamm_placed,
                                        bool alias_pageout_on, int tex_discard_mode_val, bool tex_discard_explicit_off) {
    if (!size || tex_discard_explicit_off) return HEAP_TEX_PAGEOUT_NONE;
    if (heap_tex_addr_in_region(addr, size, alias_base, alias_size)) {
        if (vamm_placed || !alias_pageout_on) return HEAP_TEX_PAGEOUT_NONE;
        if (heap_placed || tex_discard_mode_val > 0) return HEAP_TEX_PAGEOUT_KEEP;
        return HEAP_TEX_PAGEOUT_NONE;
    }
    if (heap_tex_addr_in_region(addr, size, heap_base, heap_max)) {
        if (heap_placed) return HEAP_TEX_PAGEOUT_NONE;
        if (tex_discard_mode_val == 2) return HEAP_TEX_PAGEOUT_ZERO;
        if (tex_discard_mode_val == 1) return HEAP_TEX_PAGEOUT_KEEP;
        return HEAP_TEX_PAGEOUT_NONE;
    }
    return HEAP_TEX_PAGEOUT_NONE;
}

// GPU texture/RT residency budget (LARECOMP_TEX_BUDGET_MB):
//   - Unset/empty: 360 MB on < 10 GB GPU-placed heap (matches true VmaAllocationInfo.size with UBWC padding; 82% target
//     ~295 MB, emergency ceiling 376 MB); 0 (disabled) on 12 GB+ or non-placed mode.
//   - Explicit "0" (or <= 0): disabled.
//   - Explicit > 0: cap in MB (clamped to 64..2048 MB), with 82% low-water hysteresis, 90-frame normal cooldown,
//     45-frame minimum emergency cooldown, and 90-frame low-yield (< 4 MB freed) backoff.
static inline uint64_t heap_tex_budget_bytes(bool placed_tight_ram, const char *env_val) {
    if (env_val && *env_val) {
        long mb = atol(env_val);
        if (mb <= 0) return 0ull;
        if (mb < 64) mb = 64;
        if (mb > 2048) mb = 2048;
        return (uint64_t)mb << 20;
    }
    return placed_tight_ram ? ((uint64_t)HEAP_TEX_BUDGET_PLACED_8GB_MB << 20) : 0ull;
}

// 82% low-water target for general texture budget eviction (~295 MB at 360 MB budget) so residency drops cleanly below cap.
static inline uint64_t heap_tex_evict_low_water_bytes(uint64_t budget_bytes) {
    return (budget_bytes * (uint64_t)HEAP_TEX_EVICT_LOW_WATER_PCT) / 100ull;
}

// Emergency ceiling (budget + 16 MB): crossing this shortens the cooldown from 90 to 45 frames (unless previous pass
// was low-yield < 4 MB, which enforces a 90-frame backoff so eviction never spins in a 0 MB per-frame loop).
static inline uint64_t heap_tex_emergency_ceiling_bytes(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_EMERGENCY_OVER_MB << 20) : 0ull;
}

// Progressive low-yield backoff: 1st low-yield pass -> 90f (~3 s), 2nd -> 180f (~6 s), 3rd+ -> 300f (~10 s).
// Prevents repeated 1-5 MB eviction churn on drivers (e.g. faux123) where active working set sits right at budget.
static inline uint64_t heap_tex_low_yield_backoff_frames(uint32_t low_yield_streak) {
    if (low_yield_streak == 0u) return 0ull;
    if (low_yield_streak == 1u) return (uint64_t)HEAP_TEX_LOW_YIELD_BACKOFF_FRAMES;
    if (low_yield_streak == 2u) return (uint64_t)HEAP_TEX_LOW_YIELD_BACKOFF_FRAMES * 2ull;
    return 300ull;
}

// Cooldown in frames required before the next general/emergency texture budget eviction pass:
//   - Progressive low-yield backoff (90f -> 180f -> 300f) for normal passes; capped at 90f for emergency (> +16 MB)
//     so real memory climbs still trigger promptly.
//   - 45 frames minimum between emergency (> budget + 16 MB) evictions.
//   - 90 frames between normal (> budget) evictions.
static inline uint64_t heap_tex_evict_cooldown_frames_ex(bool emergency, uint32_t low_yield_streak) {
    if (low_yield_streak > 0u) {
        uint64_t b = heap_tex_low_yield_backoff_frames(low_yield_streak);
        if (emergency && b > (uint64_t)HEAP_TEX_LOW_YIELD_BACKOFF_FRAMES)
            b = (uint64_t)HEAP_TEX_LOW_YIELD_BACKOFF_FRAMES;
        return b;
    }
    return emergency ? (uint64_t)HEAP_TEX_EMERGENCY_COOLDOWN_FRAMES
                     : (uint64_t)HEAP_TEX_EVICT_COOLDOWN_FRAMES;
}

static inline uint64_t heap_tex_evict_cooldown_frames(bool emergency, bool prev_low_yield) {
    return heap_tex_evict_cooldown_frames_ex(emergency, prev_low_yield ? 1u : 0u);
}

// True when general texture budget eviction should run, respecting both the 45-frame emergency cooldown and the
// 90-frame low-yield (< 4 MB freed) backoff.
static inline bool heap_tex_budget_should_evict_cooldown(uint64_t live_bytes, uint64_t budget_bytes,
                                                         uint64_t now_frame, uint64_t last_evict_frame,
                                                         bool prev_low_yield, bool *out_emergency) {
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || live_bytes <= budget_bytes) return false;
    bool emergency = live_bytes > heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (out_emergency) *out_emergency = emergency;
    uint64_t cooldown = heap_tex_evict_cooldown_frames(emergency, prev_low_yield);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < cooldown)
        return false;
    return true;
}

static inline bool heap_tex_budget_should_evict_ex(uint64_t live_bytes, uint64_t budget_bytes,
                                                   uint64_t now_frame, uint64_t last_evict_frame,
                                                   bool *out_emergency) {
    return heap_tex_budget_should_evict_cooldown(live_bytes, budget_bytes, now_frame, last_evict_frame,
                                                 false, out_emergency);
}

static inline bool heap_tex_budget_should_evict(uint64_t live_bytes, uint64_t budget_bytes,
                                                uint64_t now_frame, uint64_t last_evict_frame) {
    return heap_tex_budget_should_evict_cooldown(live_bytes, budget_bytes, now_frame, last_evict_frame,
                                                 false, NULL);
}

// 45-frame (~1.5 s) post-menu settle window: defers normal cooldown texture eviction right after closing a menu or
// weapon/shield quick-switch strip so resuming gameplay never stalls on texture eviction (emergency >+16 MB still allowed).
static inline bool heap_tex_in_post_menu_settle(uint64_t now_frame, uint64_t menu_exit_frame) {
    return menu_exit_frame != 0 && now_frame >= menu_exit_frame &&
           now_frame - menu_exit_frame < (uint64_t)HEAP_POST_MENU_SETTLE_FRAMES;
}

// Per-frame limits for texture budget eviction:
//   - Normal cooldown eviction: time-sliced to at most 48 textures or 16 MB per frame across consecutive frames.
//   - Emergency (>+16 MB) / prealloc / reload eviction: uncapped bytes (up to 512 textures) for OOM safety.
static inline void heap_tex_evict_slice_limits(bool emergency, int *out_max_count, uint64_t *out_max_bytes) {
    if (out_max_count) *out_max_count = emergency ? HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT : HEAP_TEX_EVICT_SLICE_MAX_COUNT;
    if (out_max_bytes) *out_max_bytes = emergency ? UINT64_MAX : (uint64_t)HEAP_TEX_EVICT_SLICE_MAX_BYTES;
}

static inline bool heap_tex_evict_slice_should_stop(bool emergency, int evicted, uint64_t freed_bytes) {
    if (emergency) return evicted >= HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT;
    return evicted >= HEAP_TEX_EVICT_SLICE_MAX_COUNT || freed_bytes >= (uint64_t)HEAP_TEX_EVICT_SLICE_MAX_BYTES;
}

// p13 bounded slice limits distinguishing soft emergency (live_bytes > budget + 16 MB or prealloc >= 4 MB) from
// true hard OOM (actual vmaCreateImage allocation failure or loading-screen reload trim):
//   - hard_oom: up to 512 textures, uncapped bytes (crash/OOM safety).
//   - soft emergency: <= 24 textures AND <= 24 MB per frame (eliminates 91-141 ms single-frame KGSL free hitches
//     while draining spikes smoothly across consecutive frames via g_tex_evict_draining).
//   - normal cooldown: <= 48 textures AND <= 16 MB per frame.
static inline void heap_tex_evict_slice_limits_ex(bool emergency, bool hard_oom,
                                                  int *out_max_count, uint64_t *out_max_bytes) {
    if (hard_oom) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT;
        if (out_max_bytes) *out_max_bytes = UINT64_MAX;
        return;
    }
    if (emergency) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_EMERG_SLICE_MAX_COUNT;
        if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_EMERG_SLICE_MAX_BYTES;
        return;
    }
    if (out_max_count) *out_max_count = HEAP_TEX_EVICT_SLICE_MAX_COUNT;
    if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_SLICE_MAX_BYTES;
}

static inline bool heap_tex_evict_slice_should_stop_ex(bool emergency, bool hard_oom,
                                                       int evicted, uint64_t freed_bytes) {
    int max_cnt = 0;
    uint64_t max_bytes = 0ull;
    heap_tex_evict_slice_limits_ex(emergency, hard_oom, &max_cnt, &max_bytes);
    return evicted >= max_cnt || (max_bytes != UINT64_MAX && freed_bytes >= max_bytes);
}

// p13 age-bucketed eviction priority:
//   - Tier 0 (idle >= normal_idle, e.g. >= 150 frames): bucketed by 60 frames (~2 s) so large stale textures
//     (4-16 MB) evict before hundreds of tiny 32-64 KB textures of nearly identical age (5-20x fewer KGSL frees/MB).
//   - Tier 1 (emergency-only < normal_idle, 12..149 frames): strictly sorted AFTER all Tier 0 textures, bucketed by
//     16 frames (~0.5 s).
static inline uint64_t heap_tex_evict_age_bucket(uint64_t last_frame, uint64_t now_frame,
                                                 uint64_t normal_idle, uint8_t *out_tier) {
    bool warm = now_frame >= last_frame && (now_frame - last_frame) < normal_idle;
    if (out_tier) *out_tier = warm ? 1u : 0u;
    uint64_t div = warm ? (uint64_t)HEAP_TEX_EVICT_WARM_BUCKET_FRAMES
                        : (uint64_t)HEAP_TEX_EVICT_STALE_BUCKET_FRAMES;
    return last_frame / div;
}

// p13 warm-texture eviction stop floor:
//   - hard_oom: allow Tier-1 (< normal_idle) textures all the way to low-water target for OOM safety.
//   - soft emergency: allow Tier-1 textures ONLY while live_bytes > budget_bytes (once back under budget, only
//     truly stale >= normal_idle textures drain down to 82% low-water, preventing warm scene-texture thrashing).
//   - normal eviction: never evicts Tier-1 textures.
static inline bool heap_tex_evict_allow_warm_cand(bool emergency, bool hard_oom,
                                                  uint64_t live_bytes, uint64_t budget_bytes) {
    if (hard_oom) return true;
    if (!emergency) return false;
    return budget_bytes > 0ull && live_bytes > budget_bytes;
}

// p13 same-frame-guarded time-sliced gate for both normal and soft-emergency texture budget eviction:
//   - Enforces at most ONE eviction slice per presented frame (last_slice_frame == now_frame -> false) so prealloc
//     and post-submit housekeeping never stack two destruction batches in one frame.
//   - Active multi-frame drain (draining == true): continues on consecutive frames (including across soft emergency
//     > budget + 16 MB without waiting 45f between slices) until live_bytes <= target_bytes.
static inline bool heap_tex_budget_should_evict_slice_v2(uint64_t live_bytes, uint64_t budget_bytes, uint64_t target_bytes,
                                                         uint64_t now_frame, uint64_t last_evict_frame,
                                                         uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                         uint32_t low_yield_streak, bool draining,
                                                         bool *out_emergency, bool *out_continue_drain) {
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    bool emergency = live_bytes > heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (emergency) {
        if (draining) {
            if (out_emergency) *out_emergency = true;
            if (out_continue_drain) *out_continue_drain = true;
            return true;
        }
        uint64_t ecd = heap_tex_evict_cooldown_frames_ex(true, low_yield_streak);
        bool ecd_ok = !last_evict_frame || now_frame < last_evict_frame || now_frame - last_evict_frame >= ecd;
        if (ecd_ok) {
            if (out_emergency) *out_emergency = true;
            return true;
        }
        return false;
    }
    if (draining) {
        if (live_bytes <= target_bytes) return false;
        if (heap_tex_in_post_menu_settle(now_frame, menu_exit_frame)) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    if (live_bytes <= budget_bytes) return false;
    if (heap_tex_in_post_menu_settle(now_frame, menu_exit_frame)) return false;
    uint64_t ncd = heap_tex_evict_cooldown_frames_ex(false, low_yield_streak);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < ncd)
        return false;
    return true;
}

// p13 pre-allocation sliced guard for >= 4 MB textures/RTs:
//   - Strictly enforces same-frame dedup against BOTH last_evict_frame and last_slice_frame.
//   - Outputs *out_emergency = (projected > budget + 16 MB) so allocations only slightly over budget (<= +16 MB)
//     use gentle >= 150f stale-only slicing instead of pulling 12..149f warm textures mid-frame.
static inline bool heap_tex_prealloc_should_evict_v3(uint64_t live_bytes, uint64_t budget_bytes,
                                                     uint64_t req_bytes, uint64_t now_frame,
                                                     uint64_t last_evict_frame, uint64_t last_slice_frame,
                                                     uint32_t low_yield_streak, bool *out_emergency) {
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || req_bytes < (uint64_t)HEAP_TEX_PREALLOC_EVICT_MIN_BYTES)
        return false;
    if ((last_slice_frame && now_frame == last_slice_frame) ||
        (last_evict_frame && now_frame == last_evict_frame))
        return false;
    uint64_t projected = (UINT64_MAX - live_bytes < req_bytes) ? UINT64_MAX : (live_bytes + req_bytes);
    uint64_t emerg_ceil = heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (live_bytes <= budget_bytes && projected <= emerg_ceil) return false;
    if (projected <= budget_bytes) return false;
    bool emerg = projected > emerg_ceil;
    if (low_yield_streak == 0u && emerg) {
        if (out_emergency) *out_emergency = true;
        return true;
    }
    uint64_t cooldown = heap_tex_evict_cooldown_frames_ex(emerg, low_yield_streak);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < cooldown)
        return false;
    if (out_emergency) *out_emergency = emerg;
    return true;
}

// p13 gentle proactive soft-watermark sliced trim:
//   - Starts when live_bytes > budget - 22 MB (~308 MB on 330 MB budget) and drains <= 24 oldest non-RT /
//     non-guarded stale textures (<= 10 MB/frame) toward max(low_water, budget - 40 MB) (~290 MB), keeping
//     VRAM comfortably below 330 MB so emergency >+16 MB / prealloc >=4 MB rarely fire.
static inline uint64_t heap_tex_proactive_watermark_bytes(uint64_t budget_bytes) {
    uint64_t margin = (uint64_t)HEAP_TEX_PROACTIVE_HEADROOM_MB << 20;
    if (budget_bytes <= margin) return 0ull;
    return budget_bytes - margin;
}

static inline uint64_t heap_tex_proactive_target_bytes(uint64_t budget_bytes) {
    if (!budget_bytes) return 0ull;
    uint64_t lw = heap_tex_evict_low_water_bytes(budget_bytes);
    uint64_t drop = (uint64_t)HEAP_TEX_PROACTIVE_TARGET_MB << 20;
    uint64_t want = budget_bytes > drop ? budget_bytes - drop : lw;
    return want > lw ? want : lw;
}

static inline bool heap_tex_proactive_slice_should_stop(int evicted, uint64_t freed_bytes) {
    return evicted >= HEAP_TEX_PROACTIVE_SLICE_MAX_COUNT ||
           freed_bytes >= (uint64_t)HEAP_TEX_PROACTIVE_SLICE_MAX_BYTES;
}

static inline bool heap_tex_proactive_should_trim(uint64_t live_bytes, uint64_t budget_bytes,
                                                  uint64_t now_frame, uint64_t last_proactive_frame,
                                                  uint64_t last_evict_frame, uint64_t last_slice_frame,
                                                  uint64_t menu_exit_frame, uint32_t proactive_low_yield_streak,
                                                  bool budget_draining, bool proactive_draining,
                                                  bool *out_continue_drain) {
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes || budget_draining || live_bytes > budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    if (heap_tex_in_post_menu_settle(now_frame, menu_exit_frame)) return false;
    uint64_t target = heap_tex_proactive_target_bytes(budget_bytes);
    if (proactive_draining) {
        if (live_bytes <= target) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    uint64_t wm = heap_tex_proactive_watermark_bytes(budget_bytes);
    if (!wm || live_bytes <= wm) return false;
    uint64_t cd = proactive_low_yield_streak > 0u
                      ? heap_tex_low_yield_backoff_frames(proactive_low_yield_streak)
                      : (uint64_t)HEAP_TEX_PROACTIVE_COOLDOWN_FRAMES;
    if (last_proactive_frame && now_frame >= last_proactive_frame && now_frame - last_proactive_frame < cd)
        return false;
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < cd)
        return false;
    return true;
}

static inline bool heap_drs_rt_trim_window_active(uint64_t now_frame, uint64_t drs_change_frame) {
    return drs_change_frame != 0ull && now_frame >= drs_change_frame &&
           (now_frame - drs_change_frame) < (uint64_t)HEAP_DRS_RT_TRIM_WINDOW_FRAMES;
}

// Time-sliced + post-menu-settle gate for general texture budget eviction (called per submission, ~12x/frame):
//   - Emergency (> budget + 16 MB): bypasses post-menu settle window, respects 45f emergency / 90f low-yield cooldown,
//     runs uncapped for OOM safety.
//   - Active multi-frame normal drain (draining == true): pauses during post-menu settle, runs at most ONE 48-tex /
//     16-MB slice per frame across consecutive frames until live_bytes <= target_bytes.
//   - New normal trigger (!draining): requires live_bytes > budget_bytes, outside 45-frame post-menu settle window,
//     and 90-frame cooldown elapsed.
static inline bool heap_tex_budget_should_evict_slice_ex(uint64_t live_bytes, uint64_t budget_bytes, uint64_t target_bytes,
                                                         uint64_t now_frame, uint64_t last_evict_frame,
                                                         uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                         uint32_t low_yield_streak, bool draining,
                                                         bool *out_emergency, bool *out_continue_drain) {
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    bool emergency = live_bytes > heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (emergency) {
        uint64_t ecd = heap_tex_evict_cooldown_frames_ex(true, low_yield_streak);
        bool ecd_ok = !last_evict_frame || now_frame < last_evict_frame || now_frame - last_evict_frame >= ecd;
        if (ecd_ok) {
            if (out_emergency) *out_emergency = true;
            return true;
        }
        if (!draining) return false;
    }
    if (draining) {
        if (live_bytes <= target_bytes) return false;
        if (heap_tex_in_post_menu_settle(now_frame, menu_exit_frame)) return false;
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    if (live_bytes <= budget_bytes) return false;
    if (heap_tex_in_post_menu_settle(now_frame, menu_exit_frame)) return false;
    uint64_t ncd = heap_tex_evict_cooldown_frames_ex(false, low_yield_streak);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < ncd)
        return false;
    return true;
}

static inline bool heap_tex_budget_should_evict_slice(uint64_t live_bytes, uint64_t budget_bytes, uint64_t target_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                      bool prev_low_yield, bool draining,
                                                      bool *out_emergency, bool *out_continue_drain) {
    return heap_tex_budget_should_evict_slice_ex(live_bytes, budget_bytes, target_bytes, now_frame, last_evict_frame,
                                                 last_slice_frame, menu_exit_frame, prev_low_yield ? 1u : 0u, draining,
                                                 out_emergency, out_continue_drain);
}

// Pre-allocation emergency guard for >= 4 MB textures/RTs:
//   - Only triggers when live_bytes is ALREADY over budget OR projected exceeds the emergency ceiling (budget + 16 MB),
//     so an active working set sitting just under budget (e.g. 325/330 MB on faux123) doesn't trigger emergency churn
//     every time a single 4-8 MB texture is allocated.
static inline bool heap_tex_prealloc_should_evict_v2(uint64_t live_bytes, uint64_t budget_bytes,
                                                     uint64_t req_bytes, uint64_t now_frame,
                                                     uint64_t last_evict_frame, uint32_t low_yield_streak) {
    if (!budget_bytes || req_bytes < (uint64_t)HEAP_TEX_PREALLOC_EVICT_MIN_BYTES)
        return false;
    uint64_t projected = (UINT64_MAX - live_bytes < req_bytes) ? UINT64_MAX : (live_bytes + req_bytes);
    uint64_t emerg_ceil = heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (live_bytes <= budget_bytes && projected <= emerg_ceil) return false;
    if (projected <= budget_bytes) return false;
    if (last_evict_frame && now_frame == last_evict_frame) return false;
    if (low_yield_streak == 0u && projected > emerg_ceil)
        return true;
    uint64_t cooldown = heap_tex_evict_cooldown_frames_ex(projected > emerg_ceil, low_yield_streak);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < cooldown)
        return false;
    return true;
}

// True before allocating a >= 1 MB texture/RT when live_bytes + req_bytes exceeds budget:
//   - Avoids redundant scans within the same frame (now_frame == last_evict_frame).
//   - Always enforces the 90-frame backoff when prev_low_yield is true (prevents 0 MB spin loops).
//   - When !prev_low_yield and live_bytes + req_bytes > emergency ceiling (budget + 16 MB), bypasses the 45-frame
//     normal cooldown so burst scene loads evict stale textures before vmaCreateImage allocates new KGSL slabs.
static inline bool heap_tex_prealloc_should_evict_ex(uint64_t live_bytes, uint64_t budget_bytes,
                                                     uint64_t req_bytes, uint64_t now_frame,
                                                     uint64_t last_evict_frame, bool prev_low_yield) {
    if (!budget_bytes || req_bytes < (uint64_t)HEAP_TEX_PREALLOC_EVICT_MIN_BYTES)
        return false;
    uint64_t projected = (UINT64_MAX - live_bytes < req_bytes) ? UINT64_MAX : (live_bytes + req_bytes);
    if (projected <= budget_bytes) return false;
    if (last_evict_frame && now_frame == last_evict_frame) return false;
    if (!prev_low_yield && projected > heap_tex_emergency_ceiling_bytes(budget_bytes))
        return true;
    uint64_t cooldown = heap_tex_evict_cooldown_frames(true, prev_low_yield);
    if (last_evict_frame && now_frame >= last_evict_frame && now_frame - last_evict_frame < cooldown)
        return false;
    return true;
}

static inline bool heap_tex_prealloc_should_evict(uint64_t live_bytes, uint64_t budget_bytes, uint64_t req_bytes) {
    if (!budget_bytes || req_bytes < (uint64_t)HEAP_TEX_PREALLOC_EVICT_MIN_BYTES) return false;
    uint64_t projected = (UINT64_MAX - live_bytes < req_bytes) ? UINT64_MAX : (live_bytes + req_bytes);
    return projected > budget_bytes;
}

// LARECOMP_FONT_ATLAS_HASH (default 1): enables same-frame 16-slice parallel hashing + coalesced dirty-row partial
// upload and GPU eviction/pageout protection for dynamic CPU-written glyph caches in placed-heap memory.
static inline bool heap_font_atlas_hash_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_tex_is_r8_or_rg8(uint32_t nvn_fmt) {
    return (nvn_fmt >= 0x01u && nvn_fmt <= 0x04u) || (nvn_fmt >= 0x0Du && nvn_fmt <= 0x10u);
}

// Broadened glyph-atlas matcher: covers all non-RT single-mip 2D CPU-written glyph caches:
//   - R8/RG8 2D textures >= 512x512 (block-linear or linear)
//   - Pitch-linear (NVN_TEXTURE_FLAGS_LINEAR = 0x10) 2D textures >= 256x256
// Strictly excludes GPU-owned RTs, depth targets, RS_SCENE/RS_OUT scaled RTs, DISPLAY (0x01) / LINEAR_RT (0x40),
// mipmapped (levels > 1), multi-layer (layers > 1), and non-2D targets.
static inline bool heap_is_pow2_u32(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

static inline bool heap_tex_is_font_atlas_ex(uint32_t nvn_fmt, uint8_t target, uint32_t flags,
                                             uint32_t levels, uint32_t layers, bool gpu_owned,
                                             bool is_depth, uint8_t rs_group,
                                             uint32_t width, uint32_t height) {
    if (gpu_owned || is_depth || target != 1u || rs_group != 0u) return false;
    if (levels > 1u || layers > 1u) return false;
    if (flags & (0x01u | 0x40u)) return false;
    // p15: non-linear R8/RG8 glyph caches are power-of-two (512..4096); reject non-POT 16:9 screen-space R8 buffers
    // (e.g. 1280x720 / 1440x808 flags=0x0 seen in totkrecomp-log_8.txt) so they don't stay permanently pinned.
    if (heap_tex_is_r8_or_rg8(nvn_fmt) && width >= 512u && height >= 512u &&
        ((flags & 0x10u) != 0u || (heap_is_pow2_u32(width) && heap_is_pow2_u32(height))))
        return true;
    if ((flags & 0x10u) != 0u && width >= 256u && height >= 256u) return true;
    return false;
}

static inline bool heap_tex_is_font_atlas(uint32_t nvn_fmt, uint8_t target, bool gpu_owned,
                                          uint32_t width, uint32_t height) {
    return heap_tex_is_font_atlas_ex(nvn_fmt, target, 0u, 1u, 1u, gpu_owned, false, 0u, width, height);
}

// Computes the byte range [off, off + len) of slice `slice_idx` (0..15) for 16-slice font atlas hashing.
static inline void heap_font_atlas_slice_range(uint64_t total_bytes, uint8_t slice_idx,
                                               uint64_t *out_off, uint64_t *out_len) {
    uint64_t n = (uint64_t)HEAP_FONT_ATLAS_SLICES;
    uint64_t idx = (uint64_t)(slice_idx % HEAP_FONT_ATLAS_SLICES);
    uint64_t chunk = total_bytes / n;
    uint64_t off = idx * chunk;
    uint64_t end = (idx + 1u == n) ? total_bytes : (off + chunk);
    if (out_off) *out_off = off;
    if (out_len) *out_len = end > off ? end - off : 0ull;
}

// Deterministically folds the 16 per-slice hashes into the combined 64-bit atlas hash (identical across parallel/serial).
static inline uint64_t heap_font_atlas_fold_slices(uint64_t total_bytes,
                                                   const uint64_t slices[HEAP_FONT_ATLAS_SLICES]) {
    uint64_t acc = 0x9E3779B97F4A7C15ull ^ total_bytes;
    for (uint8_t s = 0; s < (uint8_t)HEAP_FONT_ATLAS_SLICES; s++) {
        uint64_t sh = slices ? slices[s] : 0ull;
        acc = (acc ^ sh) * 0x100000001B3ull;
        acc ^= acc >> 29;
    }
    return acc ^ (acc >> 31);
}

// Returns a 16-bit dirty mask with bit `s` set iff old_slices[s] != new_slices[s].
static inline uint16_t heap_font_atlas_dirty_mask(const uint64_t old_slices[HEAP_FONT_ATLAS_SLICES],
                                                  const uint64_t new_slices[HEAP_FONT_ATLAS_SLICES]) {
    if (!old_slices || !new_slices) return 0xFFFFu;
    uint16_t mask = 0;
    for (uint8_t s = 0; s < (uint8_t)HEAP_FONT_ATLAS_SLICES; s++) {
        if (old_slices[s] != new_slices[s]) mask |= (uint16_t)(1u << s);
    }
    return mask;
}

// Maps dirty font-atlas slice bits to coalesced contiguous Y-row bands [out_y0[k], out_y0[k] + out_h[k]).
static inline int heap_font_atlas_dirty_rows(uint16_t dirty_mask, uint64_t total_bytes, uint64_t stride_bytes,
                                             uint32_t height, uint32_t out_y0[HEAP_FONT_ATLAS_SLICES],
                                             uint32_t out_h[HEAP_FONT_ATLAS_SLICES]) {
    if (!dirty_mask || !total_bytes || !stride_bytes || !height || !out_y0 || !out_h) return 0;
    int n = 0;
    for (uint8_t s = 0; s < (uint8_t)HEAP_FONT_ATLAS_SLICES; s++) {
        if (!(dirty_mask & (uint16_t)(1u << s))) continue;
        uint64_t soff = 0, slen = 0;
        heap_font_atlas_slice_range(total_bytes, s, &soff, &slen);
        if (!slen) continue;
        uint64_t r0 = soff / stride_bytes;
        uint64_t r1 = (soff + slen + stride_bytes - 1ull) / stride_bytes;
        if (r0 > height) r0 = height;
        if (r1 > height) r1 = height;
        if (r0 >= r1) continue;
        if (n > 0 && (uint32_t)r0 <= out_y0[n - 1] + out_h[n - 1]) {
            uint32_t end = (uint32_t)r1;
            if (end > out_y0[n - 1] + out_h[n - 1]) out_h[n - 1] = end - out_y0[n - 1];
        } else {
            out_y0[n] = (uint32_t)r0;
            out_h[n] = (uint32_t)(r1 - r0);
            n++;
        }
    }
    return n;
}

// Guarded glyph atlases <= 8 MB (e.g. TotK's 2048x4096 R8 flags=0x14 linear+image atlas, or R8/RG8 block-linear
// glyph caches) change rarely (only when new unseen glyphs are rasterized). Routing any slice-hash change through
// the verified full-texture deswizzle/upload path avoids partial sub-rect/GOB mismatches that can scramble dynamic
// pop-up text ("Your shield is badly damaged" / broken shield) while unchanged frames still fast-skip via parallel hash.
static inline bool heap_font_atlas_use_full_upload(uint64_t total_bytes) {
    return total_bytes > 0ull && total_bytes <= (uint64_t)HEAP_FONT_ATLAS_FULL_UPLOAD_MAX_BYTES;
}

// Maps dirty font-atlas slice bits for a Tegra block-linear 2D surface to coalesced block-row-aligned Y-row bands
// [out_y0[k], out_y0[k] + out_h[k]), guaranteeing every GOB block touching a dirty byte slice is deswizzled whole.
static inline int heap_font_atlas_dirty_rows_bl(uint16_t dirty_mask, uint64_t total_bytes, uint32_t width_gobs,
                                                uint32_t bh_log2, uint32_t height,
                                                uint32_t out_y0[HEAP_FONT_ATLAS_SLICES],
                                                uint32_t out_h[HEAP_FONT_ATLAS_SLICES]) {
    if (!dirty_mask || !total_bytes || !width_gobs || !height || bh_log2 > 5u || !out_y0 || !out_h) return 0;
    uint32_t gob_rows = 8u << bh_log2;
    uint64_t block_row_bytes = (uint64_t)width_gobs * (512ull << bh_log2);
    if (!block_row_bytes) return 0;
    int n = 0;
    for (uint8_t s = 0; s < (uint8_t)HEAP_FONT_ATLAS_SLICES; s++) {
        if (!(dirty_mask & (uint16_t)(1u << s))) continue;
        uint64_t soff = 0, slen = 0;
        heap_font_atlas_slice_range(total_bytes, s, &soff, &slen);
        if (!slen) continue;
        uint64_t by0 = soff / block_row_bytes;
        uint64_t by1 = (soff + slen + block_row_bytes - 1ull) / block_row_bytes;
        uint64_t r0 = by0 * (uint64_t)gob_rows;
        uint64_t r1 = by1 * (uint64_t)gob_rows;
        if (r0 > height) r0 = height;
        if (r1 > height) r1 = height;
        if (r0 >= r1) continue;
        if (n > 0 && (uint32_t)r0 <= out_y0[n - 1] + out_h[n - 1]) {
            uint32_t end = (uint32_t)r1;
            if (end > out_y0[n - 1] + out_h[n - 1]) out_h[n - 1] = end - out_y0[n - 1];
        } else {
            out_y0[n] = (uint32_t)r0;
            out_h[n] = (uint32_t)(r1 - r0);
            n++;
        }
    }
    return n;
}

// Minimum idle frames before an unused texture can be evicted under opt-in general budget eviction
// (LARECOMP_TEX_EVICT_IDLE_FRAMES overrides, clamped to 30..3600; default 150 frames ~5 s at 30 fps).
static inline uint64_t heap_tex_evict_idle_frames(const char *env_val) {
    if (env_val && *env_val) {
        long f = atol(env_val);
        if (f < 30) f = 30;
        if (f > 3600) f = 3600;
        return (uint64_t)f;
    }
    return (uint64_t)HEAP_TEX_EVICT_IDLE_FRAMES_DEFAULT;
}

// Idle frame threshold for the lightweight stale menu/map/scope render-target trimmer (LARECOMP_STALE_RT_IDLE_FRAMES):
//   - Unset/empty: 60 frames (~2 s at 30 fps) on < 10 GB placed-heap; 0 (disabled) on 12 GB+ or non-placed mode.
//   - Explicit "0" (or <= 0): disabled on any device.
//   - Explicit > 0: enabled on any device, clamped to 30..3600 frames.
static inline uint64_t heap_stale_rt_idle_frames(bool placed_tight_ram, const char *env_val) {
    if (env_val && *env_val) {
        long f = atol(env_val);
        if (f <= 0) return 0ull;
        if (f < 30) f = 30;
        if (f > 3600) f = 3600;
        return (uint64_t)f;
    }
    return placed_tight_ram ? (uint64_t)HEAP_STALE_RT_IDLE_FRAMES_PLACED_8GB : 0ull;
}

// Use dedicated VMA allocations for >= 256 KB sampled textures and > 2 MB color/depth render targets on low-RAM or
// < 10 GB GPU-placed heap; keep <= 2 MB transient UI/blur RTs in VMA blocks to avoid KGSL alloc/free hitches during
// D-pad equipment quick-switches while still freeing large Scope/Map/menu RTs directly to KGSL.
static inline bool heap_tex_dedicated_alloc_ex(bool low_ram, bool placed_tight_ram, bool is_rt, uint64_t est_bytes) {
    if (!(low_ram || placed_tight_ram)) return false;
    if (is_rt) return est_bytes > (uint64_t)HEAP_RT_DEDICATED_MIN_BYTES;
    return est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES;
}

static inline bool heap_tex_dedicated_alloc(bool low_ram, bool placed_tight_ram, uint64_t est_bytes) {
    return heap_tex_dedicated_alloc_ex(low_ram, placed_tight_ram, false, est_bytes);
}

// Use dedicated VMA allocations for >= 2 MB vcache buffers on low-RAM or < 10 GB GPU-placed heap so buffer-cache
// allocations never pin shared 16 MB texture slabs.
static inline bool heap_vc_dedicated_alloc(bool low_ram, bool placed_tight_ram, uint64_t buf_bytes) {
    return (low_ram || placed_tight_ram) && buf_bytes >= (uint64_t)HEAP_VC_DEDICATED_MIN_BYTES;
}

// Number of 1 MB write-back slots in wb_buf (LARECOMP_WB_MB overrides when > 0, clamped to 4..64):
//   - p17 tight (< 10 GB GPU-placed): 6 x 1 MB + 48 x 320 KB + 96 x 64 KB + 256 x 4 KB = 28.0 MB exact.
//   - p17 default (12 GB+ / non-placed): 12 x 1 MB + 64 x 320 KB + 96 x 64 KB + 256 x 4 KB = 39.0 MB exact.
static inline int heap_wb_big_slots(bool placed_tight_ram, const char *env_val) {
    if (env_val && *env_val) {
        long mb = atol(env_val);
        if (mb < HEAP_WB_BIG_SLOTS_MIN) mb = HEAP_WB_BIG_SLOTS_MIN;
        if (mb > HEAP_WB_BIG_SLOTS_MAX) mb = HEAP_WB_BIG_SLOTS_MAX;
        return (int)mb;
    }
    return placed_tight_ram ? HEAP_WB_BIG_SLOTS_TIGHT : HEAP_WB_BIG_SLOTS_DEFAULT;
}

// p19: Number of 64 KB medium write-back slots (64 = 4.0 MB on <=8 GB tight RAM; 96 = 6.0 MB on 12 GB+).
static inline int heap_wb_med_slots(bool placed_tight_ram) {
    return placed_tight_ram ? HEAP_WB_MED_SLOTS_TIGHT : HEAP_WB_MED_SLOTS_DEFAULT;
}

// p17/p19: Number of 320 KB large write-back slots (36 = 11.5 MB on <=8 GB tight RAM -> 20.5 MB total w/ 40 tile slots).
static inline int heap_wb_large_slots(bool placed_tight_ram) {
    return placed_tight_ram ? HEAP_WB_LARGE_SLOTS_TIGHT : HEAP_WB_LARGE_SLOTS_DEFAULT;
}

// Selects write-back slot tier (legacy 3-tier helper kept for callers/tests): small, med, or big.
static inline int heap_wb_select_tier(uint64_t copy_bytes, uint64_t small_max, uint64_t med_max) {
    if (copy_bytes <= small_max) return HEAP_WB_TIER_SMALL;
    if (med_max > small_max && copy_bytes <= med_max) return HEAP_WB_TIER_MED;
    return HEAP_WB_TIER_BIG;
}

// p17: 4-tier write-back slot selection: small (<= small_max), med (<= med_max), large (<= large_max), or big.
static inline int heap_wb_select_tier4(uint64_t copy_bytes, uint64_t small_max, uint64_t med_max, uint64_t large_max) {
    if (copy_bytes <= small_max) return HEAP_WB_TIER_SMALL;
    if (med_max > small_max && copy_bytes <= med_max) return HEAP_WB_TIER_MED;
    if (large_max > med_max && copy_bytes <= large_max) return HEAP_WB_TIER_LARGE;
    return HEAP_WB_TIER_BIG;
}

// Per-submission VkDescriptorPool capacities (16 Sub slots x pool pre-allocation on Mesa Turnip).
// Tight mode shrinks each pool 8x (~80-95 MB saved across 16 Sub slots) while still chaining up to 16 pools/Sub.
typedef struct {
    uint32_t max_sets;
    uint32_t ubo;
    uint32_t sbuf;
    uint32_t cis;
    uint32_t sampled;
    uint32_t sampler;
    uint32_t ubo_dyn;
    uint32_t input_att;
    uint32_t storage_img;
} HeapDescPoolCaps;

static inline HeapDescPoolCaps heap_desc_pool_caps(bool low_ram, bool placed_tight_ram) {
    if (low_ram || placed_tight_ram) {
        return (HeapDescPoolCaps){
            .max_sets = 1024u, .ubo = 4096u, .sbuf = 1024u, .cis = 4096u,
            .sampled = 256u, .sampler = 256u, .ubo_dyn = 4096u,
            .input_att = 256u, .storage_img = 64u,
        };
    }
    return (HeapDescPoolCaps){
        .max_sets = 8192u, .ubo = 32768u, .sbuf = 4096u, .cis = 32768u,
        .sampled = 1024u, .sampler = 1024u, .ubo_dyn = 32768u,
        .input_att = 1024u, .storage_img = 256u,
    };
}

// Maximum per-buffer size retained in async.c snap_pool[8] (2 MB tight -> 16 MB cap vs 64 MB default).
static inline uint64_t heap_snap_keep_max_bytes(bool low_ram, bool placed_tight_ram) {
    return (low_ram || placed_tight_ram) ? (2ull << 20) : (8ull << 20);
}

// Pipeline cache size (MB) above which background autosaves throttle small deltas (< 1 MB) to every 150 s.
static inline unsigned heap_pcache_big_mb(bool low_ram, bool placed_tight_ram, const char *env_mb) {
    if (env_mb && *env_mb) return (unsigned)strtoul(env_mb, NULL, 10);
    return (low_ram || placed_tight_ram) ? 12u : 32u;
}

// p14 Pipeline cache file limit (vk_pipelines.bin binary format unchanged):
//   - <= 6 GB RAM (or unknown): 64 MiB (legacy cap)
//   - > 6 GB .. <= 8 GB RAM (e.g. Galaxy S22 7220 MB): 160 MiB (prevents 64 MiB save-skip after ~12 min)
//   - > 8 GB RAM: 192 MiB
//   - LARECOMP_PCACHE_MAX_MB overrides (> 0, clamped to 16..512 MiB).
enum {
    HEAP_PCACHE_MAX_LOW_MB = 64u,
    HEAP_PCACHE_MAX_8GB_MB = 160u,
    HEAP_PCACHE_MAX_HIGH_MB = 192u,
    HEAP_PCACHE_SAVE_MIN_AVAIL_MB = 600u,
    HEAP_PCACHE_BG_DIRTY_BYTES = 65536u,
    HEAP_SCUDO_PURGE_PERIOD_MS = 60000u,
    HEAP_SCUDO_PURGE_LOW_MEM_MB = 1100u,
    HEAP_SCUDO_PURGE_LOW_MEM_GAP_MS = 20000u,
    HEAP_SCUDO_PURGE_EVICT_GAP_MS = 15000u,
    HEAP_SCUDO_PURGE_FORCE_GAP_MS = 2000u,
};

static inline size_t heap_pcache_max_bytes(uint64_t total_ram_bytes, const char *env_max_mb) {
    if (env_max_mb && *env_max_mb) {
        long mb = atol(env_max_mb);
        if (mb > 0) {
            if (mb < 16L) mb = 16L;
            if (mb > 512L) mb = 512L;
            return (size_t)mb << 20;
        }
    }
    if (total_ram_bytes > (8ull << 30)) return (size_t)HEAP_PCACHE_MAX_HIGH_MB << 20;
    if (total_ram_bytes > (6ull << 30)) return (size_t)HEAP_PCACHE_MAX_8GB_MB << 20;
    return (size_t)HEAP_PCACHE_MAX_LOW_MB << 20;
}

// Guard vk_pipeline_cache_save() against triggering Android lmkd under acute low memory (< 600 MB MemAvailable).
// avail_mb == 0 means /proc/meminfo could not be read -> allow save.
static inline bool heap_pcache_save_mem_ok(uint64_t avail_mb) {
    return avail_mb == 0ull || avail_mb >= (uint64_t)HEAP_PCACHE_SAVE_MIN_AVAIL_MB;
}

// True when a background transition (SDL_EVENT_WILL_ENTER_BACKGROUND) has enough new compiled pipelines (> 64 KB)
// to justify persisting vk_pipelines.bin immediately (bypassing the 150 s periodic big-cache throttle).
static inline bool heap_pcache_bg_save_dirty(size_t cur_bytes, size_t saved_bytes) {
    return cur_bytes > saved_bytes && (cur_bytes - saved_bytes) > (size_t)HEAP_PCACHE_BG_DIRTY_BYTES;
}

// Rate-limiting for Android Scudo allocator purging (M_PURGE_ALL with M_PURGE fallback):
//   - Forced purges (after vk-cache save, backgrounding, prog_evict, emergency eviction): >= 2 s gap.
//   - Normal eviction purges: >= 15 s gap.
static inline bool heap_scudo_purge_allowed(uint64_t now_ms, uint64_t last_purge_ms, bool force) {
    uint64_t min_gap = force ? (uint64_t)HEAP_SCUDO_PURGE_FORCE_GAP_MS : (uint64_t)HEAP_SCUDO_PURGE_EVICT_GAP_MS;
    if (!last_purge_ms || now_ms < last_purge_ms) return true;
    return (now_ms - last_purge_ms) >= min_gap;
}

// Periodic background Scudo purge cadence:
//   - Every ~60 s during normal gameplay to return freed scudo:secondary large blocks back to the OS.
//   - Every ~20 s whenever MemAvailable drops below 1100 MB to keep RSS safely away from Android lmkd.
static inline bool heap_scudo_periodic_purge_due(uint64_t now_ms, uint64_t last_purge_ms, uint64_t avail_mb) {
    uint64_t period = (avail_mb > 0ull && avail_mb < (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_MB)
                          ? (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_GAP_MS
                          : (uint64_t)HEAP_SCUDO_PURGE_PERIOD_MS;
    if (!last_purge_ms || now_ms < last_purge_ms) return now_ms >= period;
    return (now_ms - last_purge_ms) >= period;
}

// Async submission cadence on tight RAM: 4.5 ms pass-boundary chunks / 7.5 ms mid-pass splits keep CPU+GPU
// overlapped while cutting 15-flush frames down to ~4-6 flushes (preserving ds_cache, DEDUPE_*, subs[16], and GMEM).
static inline long heap_vk_chunk_us(bool is_qualcomm, bool low_ram, bool placed_tight_ram, const char *env_us) {
    if (env_us && *env_us) return atol(env_us);
    if (is_qualcomm) return 0;
    return (low_ram || placed_tight_ram) ? 4500L : 2000L;
}

static inline long heap_vk_split_us(bool is_qualcomm, bool low_ram, bool placed_tight_ram, const char *env_us) {
    if (env_us && *env_us) return atol(env_us);
    if (is_qualcomm) return 0;
    return (low_ram || placed_tight_ram) ? 7500L : 3000L;
}

typedef struct {
    uint64_t alloc_bytes;
    uint64_t last_seq;
    uint64_t last_frame;
    uint64_t presented_frame; // last frame presented (0 = never timestamped; protects active targets within 120 frames)
    uint32_t width;
    uint32_t height;
    uint32_t levels;
    uint32_t layers;
    uint8_t target;        // NVN target (1 = 2D)
    uint8_t rs_group;      // 0 = RS_NONE, 1 = RS_SCENE, 2 = RS_OUT
    bool has_image;
    bool gpu_owned;
    bool uploaded;
    bool discarded;        // guest bytes zero-discarded (MADV_DONTNEED; cannot safely re-upload)
    bool has_guest_addr;
    bool is_depth;
    bool presented;        // marked as a presented target (protected while recently presented within 120 frames)
    bool pinned;           // currently bound RT, copy-alias, feedback, band, keep_screen_rt, or writeback
    bool has_pending_cpu;  // pending_rgba, WriteTexels rect, or bc_shadow
    bool is_font_atlas;    // CPU-written 2D R8 2048x4096 font glyph atlas (strictly protected from eviction)
    bool in_world;         // true during active 3D gameplay; false on loading/title screens (protects RS_OUT backdrops)
} HeapTexEvictInfo;

static inline bool heap_tex_recently_presented(const HeapTexEvictInfo *t, uint64_t now_frame) {
    if (!t || !t->presented) return false;
    if (!t->presented_frame || now_frame < t->presented_frame) return true;
    return now_frame - t->presented_frame <= (uint64_t)HEAP_TEX_PRESENTED_HOLD_FRAMES;
}

// Effective idle grace for stale RT trimming: <= 4 MB non-depth UI/blur RTs keep warm for 300 frames (~10 s) so
// D-pad weapon/shield quick-switches reuse warm RTs, while > 4 MB Map/Scope RTs and depth RTs trim at base_idle (60f).
// Save-reload / emergency trims (base_idle <= HEAP_RELOAD_RT_IDLE_FRAMES) retain their prompt 12-frame floor.
static inline uint64_t heap_stale_rt_effective_idle(uint64_t alloc_bytes, bool is_depth, uint64_t base_idle) {
    if (!base_idle) return 0ull;
    if (base_idle <= (uint64_t)HEAP_RELOAD_RT_IDLE_FRAMES) return base_idle;
    if (!is_depth && alloc_bytes <= (uint64_t)HEAP_STALE_UI_RT_MAX_BYTES &&
        base_idle < (uint64_t)HEAP_STALE_UI_RT_IDLE_FRAMES)
        return (uint64_t)HEAP_STALE_UI_RT_IDLE_FRAMES;
    return base_idle;
}

// Lightweight stale menu/map/scope render-target eligibility (LARECOMP_STALE_RT_IDLE_FRAMES):
//   - ONLY evicts GPU-owned render targets (never touches sampled CPU-uploaded textures -> zero open-world thrashing).
//   - Strictly requires non-pinned (including keep_screen_rt), not recently presented (within 120 frames),
//     non-font-atlas, no pending CPU work, last_seq <= done_seq, idle >= effective idle_frames (300f for <= 4 MB UI/blur RTs).
//   - Narrowed RS_OUT protection: RS_OUT (rs_group == 2) is protected while !in_world (loading/title screens) or when
//     pinned (keep_screen_rt) or recently presented (<= 120 frames), while idle (>60 frames) Scope/Map/menu RS_OUT RTs
//     trim cleanly during in-world gameplay.
//   - Strictly protects persistent targets (arrays/layers>1, mipmapped/levels>1, 3D/cubemaps/target!=1, unscaled
//     non-depth RS_NONE targets) and small offscreen 3D renders (fused weapon icons <= 512x512).
static inline bool heap_stale_rt_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                                uint64_t now_frame, uint64_t idle_frames) {
    if (!t || !idle_frames || !t->has_image || !t->alloc_bytes || !t->gpu_owned) return false;
    if (t->pinned || heap_tex_recently_presented(t, now_frame) || t->has_pending_cpu || t->is_font_atlas) return false;
    if (t->last_seq > done_seq) return false;
    uint64_t req_idle = heap_stale_rt_effective_idle(t->alloc_bytes, t->is_depth, idle_frames);
    if (t->target != 1 || t->layers > 1) return false;
    // Orphaned dynamic-resolution mipmapped RS_SCENE chains (e.g. 1600x900/1280x720 bloom/Hi-Z pyramids) may be
    // evicted during in-world gameplay after >= 150 frames (~5 s) of complete non-use; non-world and persistent
    // RS_NONE/RS_OUT mipmapped targets stay strictly protected.
    if (t->levels > 1) {
        if (t->rs_group != 1 || !t->in_world) return false;
        if (req_idle < (uint64_t)HEAP_TEX_EVICT_IDLE_FRAMES_DEFAULT)
            req_idle = (uint64_t)HEAP_TEX_EVICT_IDLE_FRAMES_DEFAULT;
    }
    if (now_frame >= t->last_frame && now_frame - t->last_frame < req_idle) return false;
    if (t->rs_group == 2 && !t->in_world) return false;  // protect RS_OUT loading/title backdrops while !in_world
    if (t->rs_group == 0 && !t->is_depth) return false;
    if (t->width <= HEAP_TEX_SMALL_ICON_MAX_DIM && t->height <= HEAP_TEX_SMALL_ICON_MAX_DIM) return false;
    return true;
}

// Strictly safe eligibility check for LRU texture/RT budget eviction:
//   - Never evicts protected CPU-written glyph atlases (t->is_font_atlas).
//   - GPU-owned render targets delegate to heap_stale_rt_evict_eligible (same strict icon/screen/persistent protections).
//   - Sampled CPU-uploaded textures (!gpu_owned): eligible when uploaded, backed by guest RAM, not zero-discarded,
//     non-pinned, not recently presented, fence-completed (last_seq <= done_seq), and idle >= idle_frames.
static inline bool heap_tex_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                           uint64_t now_frame, uint64_t idle_frames) {
    if (!t || !t->has_image || !t->alloc_bytes || t->is_font_atlas) return false;
    if (t->gpu_owned) return heap_stale_rt_evict_eligible(t, done_seq, now_frame, idle_frames);
    if (t->pinned || heap_tex_recently_presented(t, now_frame) || t->has_pending_cpu) return false;
    if (t->last_seq > done_seq) return false;
    if (now_frame >= t->last_frame && now_frame - t->last_frame < idle_frames) return false;
    return t->uploaded && t->has_guest_addr && !t->discarded;
}

// p13 proactive soft-watermark eligibility: strictly non-RT (!gpu_owned), non-guarded (!is_font_atlas),
// non-pinned, fence-completed, >= idle_frames stale sampled textures only. Live RTs & glyph atlas are 100% immune.
static inline bool heap_tex_proactive_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                                     uint64_t now_frame, uint64_t idle_frames) {
    if (!t || t->gpu_owned || t->is_font_atlas) return false;
    return heap_tex_evict_eligible(t, done_seq, now_frame, idle_frames);
}

// p13 accelerated DRS scale-change orphaned RS_SCENE RT eligibility:
//   - Active ONLY during the 90-frame window after EcoDrsLatch changes scale (1.00x -> 0.90x -> 0.80x).
//   - Targets ONLY orphaned previous-resolution RS_SCENE (rs_group == 1) 2D RTs (including mipmapped bloom/Hi-Z
//     chains and <= 4 MB half/quarter-res scene RTs that otherwise waited 60-300f and stacked onto new-scale RTs).
//   - Strictly requires GPU fence retirement (last_seq <= done_seq), !pinned, !recently_presented, !is_font_atlas,
//     last_frame <= drs_change_frame + 1 (proven pre-switch RT), and >= 6 frames idle.
static inline bool heap_drs_stale_rt_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                                    uint64_t now_frame, uint64_t drs_change_frame) {
    if (!t || !heap_drs_rt_trim_window_active(now_frame, drs_change_frame)) return false;
    if (!t->has_image || !t->alloc_bytes || !t->gpu_owned || !t->in_world) return false;
    if (t->rs_group != 1u || t->target != 1u || t->layers > 1u) return false;
    if (t->pinned || heap_tex_recently_presented(t, now_frame) || t->has_pending_cpu || t->is_font_atlas) return false;
    if (t->last_seq > done_seq) return false;
    if (t->width <= HEAP_TEX_SMALL_ICON_MAX_DIM && t->height <= HEAP_TEX_SMALL_ICON_MAX_DIM) return false;
    if (t->last_frame > drs_change_frame + (uint64_t)HEAP_DRS_RT_PRE_GRACE_FRAMES) return false;
    if (now_frame < t->last_frame || (now_frame - t->last_frame) < (uint64_t)HEAP_DRS_RT_IDLE_FRAMES) return false;
    return true;
}

// p16 Scudo M_PURGE_ALL (-104) API >= 34 gate & fallback selector (Android 14+/16).
static inline bool heap_scudo_should_use_purge_all(int api_level) {
    return api_level >= (int)HEAP_SCUDO_PURGE_ALL_MIN_API;
}

static inline int heap_scudo_purge_select_op(int api_level, bool purge_all_ok) {
    if (heap_scudo_should_use_purge_all(api_level) && purge_all_ok) return -104;  // M_PURGE_ALL
    return -101;  // M_PURGE fallback
}

// p15 Idle Sub overflow VkDescriptorPool reclamation: keeps pools[0] warm and frees burst overflow pools[1..npools-1]
// once a submission slot has been reused HEAP_SUB_DESC_OVERFLOW_IDLE_REUSES consecutive times without overflowing.
static inline bool heap_sub_overflow_pool_should_trim(bool low_ram, bool placed_tight_ram, int npools,
                                                      uint32_t idle_reuses) {
    if (!(low_ram || placed_tight_ram) || npools <= 1) return false;
    return idle_reuses >= (uint32_t)HEAP_SUB_DESC_OVERFLOW_IDLE_REUSES;
}

// p16/p17 Crash-fix helpers:
// 1. Validate a GPU write-back landing range stays strictly within [heap_base, heap_base + heap_max) without overflow.
static inline bool heap_wb_range_in_guest_heap(uint64_t addr, uint64_t len, uint64_t heap_base, uint64_t heap_max) {
    if (!len || addr < heap_base) return false;
    uint64_t off = addr - heap_base;
    return off <= heap_max && len <= heap_max - off;
}

// 1b. p17 SIGSEGV-fix: exact guest byte footprint touched by wb_apply_locked() (matches tegra.c level_size / copy_surface).
//     Linear surfaces write hb rows at stride >= wb * bpb; block-linear surfaces swizzle into 64-byte-wide GOBs
//     stacked (8 << bh) rows tall per block (fixes p16's 8x-256x underestimate in vk_wb_forget & bounds checks).
static inline uint64_t heap_wb_surface_bytes(uint32_t wb, uint32_t hb, uint32_t bpb, uint32_t bh, uint64_t pitch) {
    if (!wb || !hb || !bpb) return 0ull;
    uint64_t row_bytes = (uint64_t)wb * (uint64_t)bpb;
    if (pitch) {
        uint64_t stride = pitch >= row_bytes ? pitch : row_bytes;
        return (uint64_t)(hb - 1u) * stride + row_bytes;
    }
    uint32_t bh_c = bh < 6u ? bh : 5u;
    uint64_t width_gobs = (row_bytes + 63ull) / 64ull;
    uint64_t gob_rows = 8ull << bh_c;
    uint64_t blocks_rows = ((uint64_t)hb + gob_rows - 1ull) / gob_rows;
    return width_gobs * (512ull << bh_c) * blocks_rows;
}

// 1c. p17 SIGSEGV-fix: validate a write-back stays strictly inside its owning NvnPool [pool_storage, pool_storage + pool_size).
static inline bool heap_wb_range_in_pool(uint64_t addr, uint64_t len, uint64_t pool_storage, uint64_t pool_size) {
    if (!len || !pool_size || addr < pool_storage) return false;
    uint64_t off = addr - pool_storage;
    return off <= pool_size && len <= pool_size - off;
}

// 2. When nvnMemoryPoolFinalize frees [pool_lo, pool_hi) under synclag=1, find the highest incomplete GPU buffer copy
//    sequence overlapping that pool so the caller can wait for it before guest heap memory is reused.
static inline uint64_t heap_wb_pool_finalize_wait_seq(uint64_t pool_lo, uint64_t pool_hi,
                                                      const uint64_t *copy_lo, const uint64_t *copy_hi,
                                                      const uint64_t *copy_seq, int ncopies, uint64_t done_seq) {
    if (pool_hi <= pool_lo || !copy_lo || !copy_hi || !copy_seq || ncopies <= 0) return 0ull;
    uint64_t wait_seq = 0ull;
    for (int i = 0; i < ncopies; i++) {
        if (copy_seq[i] <= done_seq) continue;
        if (copy_lo[i] < pool_hi && copy_hi[i] > pool_lo && copy_seq[i] > wait_seq)
            wait_seq = copy_seq[i];
    }
    return wait_seq;
}

// 3. p16 Ultrahand/RS_SCENE scaled depth readback coordinate fallback when a driver lacks depth blit support:
//    maps guest [off, off + ext) into physical [0, phys_dim) without out-of-bounds Vulkan image copy coordinates.
static inline void heap_readback_scaled_coord(int32_t off, uint32_t ext, uint32_t guest_dim, uint32_t phys_dim,
                                              int32_t *out_off, uint32_t *out_ext) {
    if (!phys_dim) {
        if (out_off) *out_off = 0;
        if (out_ext) *out_ext = 0;
        return;
    }
    if (!guest_dim || guest_dim == phys_dim) {
        int32_t o = off < 0 ? 0 : ((uint32_t)off >= phys_dim ? (int32_t)(phys_dim - 1u) : off);
        uint32_t max_e = phys_dim - (uint32_t)o;
        uint32_t e = ext > max_e ? max_e : (ext ? ext : 1u);
        if (out_off) *out_off = o;
        if (out_ext) *out_ext = e;
        return;
    }
    int64_t scaled_off = off <= 0 ? 0 : ((int64_t)off * (int64_t)phys_dim) / (int64_t)guest_dim;
    if (scaled_off >= (int64_t)phys_dim) scaled_off = (int64_t)phys_dim - 1;
    uint64_t scaled_ext = ((uint64_t)ext * (uint64_t)phys_dim + (uint64_t)guest_dim / 2u) / (uint64_t)guest_dim;
    if (scaled_ext < 1u) scaled_ext = 1u;
    uint64_t max_e = (uint64_t)phys_dim - (uint64_t)scaled_off;
    if (scaled_ext > max_e) scaled_ext = max_e;
    if (out_off) *out_off = (int32_t)scaled_off;
    if (out_ext) *out_ext = (uint32_t)scaled_ext;
}

// Sharp post-quick-switch draw rebound detector: detects > 2x draw rebounds after a < 180-frame low-draw dip
// (e.g. closing D-pad weapon/shield quick-switch where RS_SCENE never stopped) to trigger vk_note_menu_exit().
enum {
    HEAP_DRAW_REBOUND_MIN_BASE = 200,
    HEAP_DRAW_REBOUND_MIN_REBOUND = 200,
    HEAP_DRAW_REBOUND_MAX_DIP_FRAMES = HEAP_SYNCLAG_MENU_HOLD_FRAMES,
};

typedef struct {
    uint32_t baseline;
    uint32_t dip_draws;
    uint32_t dip_frames;
    bool in_dip;
    bool triggered_midframe;
} HeapDrawReboundTracker;

static inline bool heap_draw_rebound_midframe(HeapDrawReboundTracker *t, uint32_t cur_frame_draws) {
    if (!t || !t->in_dip || t->triggered_midframe) return false;
    if (t->dip_frames == 0 || t->dip_frames >= (uint32_t)HEAP_DRAW_REBOUND_MAX_DIP_FRAMES) return false;
    uint32_t ref = t->dip_draws ? t->dip_draws : 1u;
    if (cur_frame_draws >= (uint32_t)HEAP_DRAW_REBOUND_MIN_REBOUND && cur_frame_draws > ref * 2u) {
        t->triggered_midframe = true;
        return true;
    }
    return false;
}

static inline bool heap_draw_rebound_frame_end(HeapDrawReboundTracker *t, uint32_t frame_draws) {
    if (!t) return false;
    bool triggered = false;
    if (t->in_dip) {
        uint32_t ref = t->dip_draws ? t->dip_draws : 1u;
        bool rebound = frame_draws >= (uint32_t)HEAP_DRAW_REBOUND_MIN_REBOUND && frame_draws > ref * 2u;
        if (rebound) {
            if (!t->triggered_midframe && t->dip_frames > 0 &&
                t->dip_frames < (uint32_t)HEAP_DRAW_REBOUND_MAX_DIP_FRAMES)
                triggered = true;
            t->in_dip = false;
            t->dip_frames = 0;
            t->dip_draws = 0;
            t->triggered_midframe = false;
            t->baseline = t->baseline ? (t->baseline * 3u + frame_draws) / 4u : frame_draws;
            return triggered;
        }
        t->triggered_midframe = false;
        t->dip_frames++;
        if (frame_draws > 0 && (t->dip_draws == 0 || frame_draws < t->dip_draws))
            t->dip_draws = frame_draws;
        else if (frame_draws > 0)
            t->dip_draws = (t->dip_draws * 3u + frame_draws) / 4u;
        if (t->dip_frames >= (uint32_t)HEAP_DRAW_REBOUND_MAX_DIP_FRAMES) {
            t->in_dip = false;
            t->dip_frames = 0;
            t->dip_draws = 0;
            t->baseline = frame_draws;
        }
        return false;
    }
    if (t->baseline >= (uint32_t)HEAP_DRAW_REBOUND_MIN_BASE && frame_draws * 2u < t->baseline) {
        t->in_dip = true;
        t->dip_frames = 1;
        t->dip_draws = frame_draws;
        t->triggered_midframe = false;
        return false;
    }
    if (!t->baseline) t->baseline = frame_draws;
    else t->baseline = (t->baseline * 7u + frame_draws) / 8u;
    return false;
}

// Optional LARECOMP_FAR_PLANE_M override (integer meters, clamped to 1000..25000; 0 or unset leaves Video setting intact).
enum {
    HEAP_FAR_PLANE_MIN_M = 1000,
    HEAP_FAR_PLANE_MAX_M = 25000,
};

static inline int heap_far_plane_override_m(const char *env_val) {
    if (!env_val || !*env_val) return 0;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val || v <= 0) return 0;
    if (v < HEAP_FAR_PLANE_MIN_M) v = HEAP_FAR_PLANE_MIN_M;
    if (v > HEAP_FAR_PLANE_MAX_M) v = HEAP_FAR_PLANE_MAX_M;
    return (int)v;
}

// SGSR 1 HDR reversible tonemap gate (LARECOMP_SGSR1_HDR_TM, default 1) and float HDR VkFormat detector.
enum {
    HEAP_VK_FMT_R16G16B16A16_SFLOAT = 97,
    HEAP_VK_FMT_R32G32B32A32_SFLOAT = 109,
    HEAP_VK_FMT_B10G11R11_UFLOAT_PACK32 = 122,
};

static inline bool heap_sgsr1_hdr_tm_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_vk_format_is_hdr_float(int vk_fmt) {
    return vk_fmt == HEAP_VK_FMT_B10G11R11_UFLOAT_PACK32 ||
           vk_fmt == HEAP_VK_FMT_R16G16B16A16_SFLOAT ||
           vk_fmt == HEAP_VK_FMT_R32G32B32A32_SFLOAT;
}

static inline bool heap_sgsr1_hdr_tm_active(int vk_fmt, const char *env_val) {
    return heap_sgsr1_hdr_tm_env_on(env_val) && heap_vk_format_is_hdr_float(vk_fmt);
}

// SGSR 1 perceptual-gamma + shoulder-only smooth invertible HDR transform (knee = 0.85):
//   - Linear values <= 0.85 pass through shoulder untouched and map via sqrt(max(v, 0)) into perceptual space
//     so SGSR 1's sRGB-tuned EdgeThreshold (8/255) and sharpening see real terrain/snow contrast instead of tiny
//     linear deltas on format 122 (B10G11R11_UFLOAT).
//   - Highlights > 0.85 compress smoothly (C1 continuous, slope 1.0 at knee) into (0.85, 1.0) before sqrt.
//   - Inverse squares back to linear BEFORE HDR shoulder expansion (clamped <= 0.9995 to prevent singularity).
#define HEAP_SGSR1_HDR_KNEE      0.85f
#define HEAP_SGSR1_HDR_SHOULDER  0.15f
#define HEAP_SGSR1_HDR_MAX_TM    0.9995f
#define HEAP_SGSR1_MIDTONE_RELAX 0.15f
#define HEAP_SGSR1_NEAR_NATIVE_RATIO 0.98f

static inline float heap_sgsr1_knee_tm(float v) {
    float p = v > 0.0f ? v : 0.0f;
    if (p <= HEAP_SGSR1_HDR_KNEE) return p;
    float d = p - HEAP_SGSR1_HDR_KNEE;
    return HEAP_SGSR1_HDR_KNEE + d / (1.0f + d / HEAP_SGSR1_HDR_SHOULDER);
}

static inline float heap_sgsr1_knee_inv(float v) {
    float p = v > 0.0f ? v : 0.0f;
    if (p <= HEAP_SGSR1_HDR_KNEE) return p;
    float mc = p < HEAP_SGSR1_HDR_MAX_TM ? p : HEAP_SGSR1_HDR_MAX_TM;
    float d = mc - HEAP_SGSR1_HDR_KNEE;
    float denom = 1.0f - d / HEAP_SGSR1_HDR_SHOULDER;
    if (denom < 1e-4f) denom = 1e-4f;
    return HEAP_SGSR1_HDR_KNEE + d / denom;
}

static inline float heap_sgsr1_perceptual_tm(float v) {
    float c = heap_sgsr1_knee_tm(v);
    return sqrtf(c > 0.0f ? c : 0.0f);
}

static inline float heap_sgsr1_perceptual_inv(float v) {
    float p = v > 0.0f ? v : 0.0f;
    return heap_sgsr1_knee_inv(p * p);
}

static inline void heap_sgsr1_knee_tm_rgb(const float in[3], float out[3]) {
    float r = in[0] > 0.0f ? in[0] : 0.0f;
    float g = in[1] > 0.0f ? in[1] : 0.0f;
    float b = in[2] > 0.0f ? in[2] : 0.0f;
    float m = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (m <= HEAP_SGSR1_HDR_KNEE) {
        out[0] = r; out[1] = g; out[2] = b;
        return;
    }
    float mt = heap_sgsr1_knee_tm(m);
    float s = mt / m;
    out[0] = r * s; out[1] = g * s; out[2] = b * s;
}

static inline void heap_sgsr1_knee_inv_rgb(const float in[3], float out[3]) {
    float r = in[0] > 0.0f ? in[0] : 0.0f;
    float g = in[1] > 0.0f ? in[1] : 0.0f;
    float b = in[2] > 0.0f ? in[2] : 0.0f;
    float m = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (m <= HEAP_SGSR1_HDR_KNEE) {
        out[0] = r; out[1] = g; out[2] = b;
        return;
    }
    float ml = heap_sgsr1_knee_inv(m);
    float s = ml / m;
    out[0] = r * s; out[1] = g * s; out[2] = b * s;
}

static inline void heap_sgsr1_perceptual_tm_rgb(const float in[3], float out[3]) {
    float k[3];
    heap_sgsr1_knee_tm_rgb(in, k);
    out[0] = sqrtf(k[0] > 0.0f ? k[0] : 0.0f);
    out[1] = sqrtf(k[1] > 0.0f ? k[1] : 0.0f);
    out[2] = sqrtf(k[2] > 0.0f ? k[2] : 0.0f);
}

static inline void heap_sgsr1_perceptual_inv_rgb(const float in[3], float out[3]) {
    float sq[3];
    for (int i = 0; i < 3; i++) {
        float p = in[i] > 0.0f ? in[i] : 0.0f;
        sq[i] = p * p;
    }
    heap_sgsr1_knee_inv_rgb(sq, out);
}

// True when SGSR 1 scale ratio is near-1:1 (e.g. 1280x717 -> 1280x720) where 12-tap directional blur softens detail.
static inline bool heap_sgsr1_is_near_native(float src_w, float src_h, float dst_w, float dst_h) {
    return src_w >= dst_w * HEAP_SGSR1_NEAR_NATIVE_RATIO &&
           src_h >= dst_h * HEAP_SGSR1_NEAR_NATIVE_RATIO;
}

// Anti-ringing clamp relaxation factor for SGSR 1 HDR mode:
//   - Returns 0.15 on pure midtones (max_2x2 <= 0.85) so normal sharpening overshoot is preserved.
//   - Smoothly tightens to 0.0 (strict 2x2 min/max clamp) as max_2x2 reaches 1.0+ on bright sky/sun/cloud edges.
static inline float heap_sgsr1_hdr_clamp_relax(float max_2x2) {
    float t = (max_2x2 - HEAP_SGSR1_HDR_KNEE) / HEAP_SGSR1_HDR_SHOULDER;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return HEAP_SGSR1_MIDTONE_RELAX * (1.0f - t);
}

// Low-RAM half-size mip-0 skip threshold (LARECOMP_HALF_TEX_MIN_DIM):
//   - Unset/empty/invalid: default 256 px (GameHub-safe 1X + 512-shadow VRAM headroom; 1024+ halve cleanly).
//   - "0" (or <= 0): disables mip-1 halving completely for A/B testing.
//   - Positive integer: clamped to 128..16384 px.
//   - Normal/terrain formats stay at full mip 0 up to 512 px (max(w, h) <= 512).
enum {
    HEAP_HALF_TEX_MIN_DIM_DEFAULT = 256,
    HEAP_HALF_TEX_MIN_DIM_FLOOR = 128,
    HEAP_HALF_TEX_MIN_DIM_CEIL = 16384,
    HEAP_HALF_TEX_NORMAL_PROTECT_MAX_DIM = 512,
};

static inline uint32_t heap_half_tex_min_dim(const char *env_val) {
    if (!env_val || !*env_val) return (uint32_t)HEAP_HALF_TEX_MIN_DIM_DEFAULT;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val) return (uint32_t)HEAP_HALF_TEX_MIN_DIM_DEFAULT;
    if (v <= 0) return 0u;
    if (v < HEAP_HALF_TEX_MIN_DIM_FLOOR) v = HEAP_HALF_TEX_MIN_DIM_FLOOR;
    if (v > HEAP_HALF_TEX_MIN_DIM_CEIL) v = HEAP_HALF_TEX_MIN_DIM_CEIL;
    return (uint32_t)v;
}

// Normal-map / terrain height / splat formats kept at full mip 0 (up to 1024 px) under RAM saving so
// tangent-space lighting and terrain blending do not smear into a muddy/paper-filtered look.
static inline bool heap_tex_is_normal_or_terrain_fmt(uint32_t nvn_fmt) {
    switch (nvn_fmt) {
    case 0x02u: // R8_SNORM
    case 0x06u: // R16_UNORM (terrain height)
    case 0x07u: // R16_SNORM
    case 0x0Du: // R8G8_UNORM
    case 0x0Eu: // R8G8_SNORM
    case 0x0Fu: // R8G8_UINT
    case 0x10u: // R8G8_SINT
    case 0x12u: // R16G16_UNORM
    case 0x13u: // R16G16_SNORM
    case 0x26u: // R8G8B8A8_SNORM
    case 0x2Bu: // R16G16B16A16_SNORM
    case 0x49u: // BC4_UNORM (terrain height/splat/mask)
    case 0x4Au: // BC4_SNORM (signed height/normal mask)
    case 0x4Bu: // BC5_UNORM (2-channel normal/splat)
    case 0x4Cu: // BC5_SNORM (signed tangent-space normal map)
        return true;
    default:
        return false;
    }
}

static inline bool heap_tex_should_half_skip(bool half_enabled, uint32_t min_dim, uint32_t nvn_fmt,
                                             bool compressed, bool is_depth, uint8_t rs_group, uint32_t flags,
                                             bool is_2d, uint32_t samples, uint32_t levels, uint32_t layout_levels,
                                             uint32_t tw, uint32_t th) {
    if (!half_enabled || min_dim == 0u || !compressed || is_depth || rs_group != 0u) return false;
    if ((flags & (8u | 0x50u)) != 0u || !is_2d || samples != 1u || levels < 2u || layout_levels < 2u) return false;
    if (tw < 128u || th < 128u) return false;
    uint32_t max_dim = tw > th ? tw : th;
    if (max_dim < min_dim) return false;
    if (heap_tex_is_normal_or_terrain_fmt(nvn_fmt) && max_dim <= (uint32_t)HEAP_HALF_TEX_NORMAL_PROTECT_MAX_DIM)
        return false;
    return true;
}

// Preserves game maxAnisotropy (clamped only to device limit / 16.0; never degraded under low RAM).
static inline float heap_sampler_max_anisotropy(float game_aniso, float dev_limit) {
    if (game_aniso <= 1.0f) return 1.0f;
    float cap = dev_limit >= 1.0f ? (dev_limit < 16.0f ? dev_limit : 16.0f) : 16.0f;
    return game_aniso < cap ? game_aniso : cap;
}

// Optional LARECOMP_SHADOW_MAP_SIZE override (integer pixels, clamped 256..1024; 0 or unset leaves Video setting intact).
enum {
    HEAP_SHADOW_MAP_SIZE_MIN = 256,
    HEAP_SHADOW_MAP_SIZE_MAX = 1024,
};

static inline int heap_shadow_map_size_override(const char *env_val) {
    if (!env_val || !*env_val) return 0;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val || v <= 0) return 0;
    if (v < HEAP_SHADOW_MAP_SIZE_MIN) v = HEAP_SHADOW_MAP_SIZE_MIN;
    if (v > HEAP_SHADOW_MAP_SIZE_MAX) v = HEAP_SHADOW_MAP_SIZE_MAX;
    return (int)v;
}

// Optional S2NFG output frame-rate cap (LARECOMP_S2NFG_TARGET_FPS: 0/unset = existing behavior; >0 clamped 20..120).
// When target_fps <= 30, enters true 30 FPS fill-mode with an output-rate cadence gate tracked across BOTH real game
// presents and generated presents:
//   - Requires real game frame interval dt_ns >= 38.0 ms (real FPS <= ~26.3 FPS), smoothing 22-26 FPS dips earlier
//     while emitting ZERO generated frames at 27-30 FPS.
//   - Requires (now_ns - last_present_ns) >= (target_interval_ns - 2 ms) (~31.33 ms for 30 FPS) AND cumulative
//     output-rate pacing budget so total presents/sec NEVER exceeds target_fps (e.g. 30 FPS).
//   - Keeps max 1 generated frame per real frame and clamped extrapolation alpha <= 0.50.
enum {
    HEAP_S2NFG_TARGET_FPS_MIN = 20,
    HEAP_S2NFG_TARGET_FPS_MAX = 120,
    HEAP_S2NFG_FILL30_MAX_FPS = 30,
    HEAP_S2NFG_NATIVE_MAX_W = 1280,
    HEAP_S2NFG_NATIVE_MAX_H = 544,
    HEAP_S2NFG_MAX_WORK_W_PLACED_8GB = 640,
    HEAP_S2NFG_MAX_WORK_W_MIN = 128,
    HEAP_S2NFG_MAX_WORK_W_MAX = 1280,
    HEAP_S2NFG_WORK_ALIGN = 16,
};
#define HEAP_S2NFG_FILL30_SKIP_DT_NS        38000000.0
#define HEAP_S2NFG_FILL30_CADENCE_MARGIN_NS 2000000ull
#define HEAP_S2NFG_FILL30_MAX_ALPHA         0.50
#define HEAP_S2NFG_FILL30_MIN_ALPHA         0.25

// Env-overridable S2NFG internal motion/work grid width cap (LARECOMP_S2NFG_MAX_WORK_W):
//   - Unset/empty/invalid: 640 px on placed-8GB / low-RAM devices; 0 (uncapped upstream behavior) otherwise.
//   - "0" (or <= 0): uncapped upstream behavior (up to 1280x544, 8-px aligned).
//   - Positive integer: clamped to 128..1280 and aligned down to 16 px.
static inline uint32_t heap_s2nfg_max_work_w(bool placed_tight_ram, bool low_ram, const char *env_val) {
    if (env_val && *env_val) {
        char *end = NULL;
        long v = strtol(env_val, &end, 10);
        if (end != env_val) {
            if (v <= 0) return 0u;
            if (v < HEAP_S2NFG_MAX_WORK_W_MIN) v = HEAP_S2NFG_MAX_WORK_W_MIN;
            if (v > HEAP_S2NFG_MAX_WORK_W_MAX) v = HEAP_S2NFG_MAX_WORK_W_MAX;
            uint32_t w = (uint32_t)v & ~(uint32_t)(HEAP_S2NFG_WORK_ALIGN - 1);
            return w < (uint32_t)HEAP_S2NFG_MAX_WORK_W_MIN ? (uint32_t)HEAP_S2NFG_MAX_WORK_W_MIN : w;
        }
    }
    return (placed_tight_ram || low_ram) ? (uint32_t)HEAP_S2NFG_MAX_WORK_W_PLACED_8GB : 0u;
}

// Computes S2NFG internal motion/work grid dimensions from scene depth size (iw x ih) and max_work_w:
//   - max_work_w == 0: preserves exact upstream behavior (fit inside 1280x544, 8-px aligned).
//   - max_work_w > 0: fits inside min(1280, max_work_w) x 544 and aligns both width and height to 16 px
//     (strictly <= cap_w and <= 544, >= 16), reducing 1X (1280x717) from 976x544 to 640x352 (~2.36x less GPU compute).
static inline void heap_s2nfg_work_grid(uint32_t iw, uint32_t ih, uint32_t max_work_w,
                                        uint32_t *out_w, uint32_t *out_h) {
    if (!iw || !ih) {
        if (out_w) *out_w = (uint32_t)HEAP_S2NFG_WORK_ALIGN;
        if (out_h) *out_h = (uint32_t)HEAP_S2NFG_WORK_ALIGN;
        return;
    }
    if (max_work_w == 0u) {
        double k = fmin(1.0, fmin((double)HEAP_S2NFG_NATIVE_MAX_W / (double)iw,
                                  (double)HEAP_S2NFG_NATIVE_MAX_H / (double)ih));
        uint32_t ww = ((uint32_t)(iw * k) + 7u) & ~7u;
        uint32_t wh = ((uint32_t)(ih * k) + 7u) & ~7u;
        if (ww < 8u) ww = 8u;
        if (wh < 8u) wh = 8u;
        if (out_w) *out_w = ww;
        if (out_h) *out_h = wh;
        return;
    }
    uint32_t cap_w = max_work_w < (uint32_t)HEAP_S2NFG_NATIVE_MAX_W ? max_work_w : (uint32_t)HEAP_S2NFG_NATIVE_MAX_W;
    cap_w &= ~(uint32_t)(HEAP_S2NFG_WORK_ALIGN - 1);
    if (cap_w < (uint32_t)HEAP_S2NFG_WORK_ALIGN) cap_w = (uint32_t)HEAP_S2NFG_WORK_ALIGN;
    double k = fmin(1.0, fmin((double)cap_w / (double)iw, (double)HEAP_S2NFG_NATIVE_MAX_H / (double)ih));
    uint32_t rw = (uint32_t)(iw * k + 0.5);
    uint32_t rh = (uint32_t)(ih * k + 0.5);
    uint32_t ww = ((rw + (uint32_t)(HEAP_S2NFG_WORK_ALIGN / 2)) / (uint32_t)HEAP_S2NFG_WORK_ALIGN) *
                  (uint32_t)HEAP_S2NFG_WORK_ALIGN;
    uint32_t wh = ((rh + (uint32_t)(HEAP_S2NFG_WORK_ALIGN / 2)) / (uint32_t)HEAP_S2NFG_WORK_ALIGN) *
                  (uint32_t)HEAP_S2NFG_WORK_ALIGN;
    if (ww > cap_w) ww = cap_w;
    if (ww < (uint32_t)HEAP_S2NFG_WORK_ALIGN) ww = (uint32_t)HEAP_S2NFG_WORK_ALIGN;
    if (wh > (uint32_t)HEAP_S2NFG_NATIVE_MAX_H) wh = (uint32_t)HEAP_S2NFG_NATIVE_MAX_H;
    if (wh < (uint32_t)HEAP_S2NFG_WORK_ALIGN) wh = (uint32_t)HEAP_S2NFG_WORK_ALIGN;
    if (out_w) *out_w = ww;
    if (out_h) *out_h = wh;
}

typedef struct {
    uint64_t last_present_ns;  // timestamp of most recent present (real game OR generated)
    uint64_t pace_next_ns;     // cumulative output-rate deadline (advances by target_interval_ns per present)
} HeapS2nfgCadence;

static inline int heap_s2nfg_target_fps(const char *env_val) {
    if (!env_val || !*env_val) return 0;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val || v <= 0) return 0;
    if (v < HEAP_S2NFG_TARGET_FPS_MIN) v = HEAP_S2NFG_TARGET_FPS_MIN;
    if (v > HEAP_S2NFG_TARGET_FPS_MAX) v = HEAP_S2NFG_TARGET_FPS_MAX;
    return (int)v;
}

static inline double heap_s2nfg_target_interval_ns(int target_fps) {
    return target_fps > 0 ? (1e9 / (double)target_fps) : 0.0;
}

static inline float heap_s2nfg_window_want_fps(int target_fps, int default_want_fps) {
    if (target_fps <= 0) return (float)default_want_fps;
    if (target_fps <= HEAP_S2NFG_FILL30_MAX_FPS) return 0.0f;  // let Android stay on default refresh instead of forcing 60 fps
    return (float)target_fps;
}

static inline void heap_s2nfg_cadence_note_present(HeapS2nfgCadence *c, uint64_t now_ns, int target_fps) {
    if (!c || !now_ns) return;
    if (now_ns > c->last_present_ns) c->last_present_ns = now_ns;
    if (target_fps > 0 && target_fps <= HEAP_S2NFG_FILL30_MAX_FPS) {
        uint64_t target_ns = (uint64_t)heap_s2nfg_target_interval_ns(target_fps);
        uint64_t base = c->pace_next_ns;
        if (!base || now_ns > base) base = now_ns;
        uint64_t next = base + target_ns;
        if (next > now_ns + 2ull * target_ns) next = now_ns + 2ull * target_ns;
        c->pace_next_ns = next;
    }
}

static inline bool heap_s2nfg_should_generate_paced(double dt_ns, uint64_t vsync_ns, int target_fps, bool after,
                                                    uint64_t now_ns, const HeapS2nfgCadence *cadence,
                                                    double *out_alpha, uint64_t *out_hold_ns, bool *out_no_room) {
    if (out_no_room) *out_no_room = false;
    if (dt_ns <= 0.0) return false;
    double target_ns = heap_s2nfg_target_interval_ns(target_fps);
    if (target_fps > 0 && target_fps <= HEAP_S2NFG_FILL30_MAX_FPS) {
        if (dt_ns < HEAP_S2NFG_FILL30_SKIP_DT_NS) {
            if (out_no_room) *out_no_room = true;
            return false;
        }
        if (cadence && now_ns) {
            uint64_t target_u = (uint64_t)target_ns;
            uint64_t min_gap = target_u > HEAP_S2NFG_FILL30_CADENCE_MARGIN_NS
                                   ? target_u - HEAP_S2NFG_FILL30_CADENCE_MARGIN_NS
                                   : 0ull;
            if (cadence->last_present_ns &&
                (now_ns < cadence->last_present_ns || now_ns - cadence->last_present_ns < min_gap)) {
                if (out_no_room) *out_no_room = true;
                return false;
            }
            if (cadence->pace_next_ns && now_ns + HEAP_S2NFG_FILL30_CADENCE_MARGIN_NS < cadence->pace_next_ns) {
                if (out_no_room) *out_no_room = true;
                return false;
            }
        }
        if (vsync_ns && dt_ns / (double)vsync_ns < 1.9) {
            if (out_no_room) *out_no_room = true;
            return false;
        }
        double alpha = after ? (target_ns / dt_ns) : 0.5;
        if (after) {
            if (alpha > HEAP_S2NFG_FILL30_MAX_ALPHA) alpha = HEAP_S2NFG_FILL30_MAX_ALPHA;
            if (alpha < HEAP_S2NFG_FILL30_MIN_ALPHA) alpha = HEAP_S2NFG_FILL30_MIN_ALPHA;
        }
        if (out_alpha) *out_alpha = alpha;
        if (out_hold_ns) *out_hold_ns = (uint64_t)(dt_ns * alpha);
        return true;
    }
    double pace_ns = (double)vsync_ns;
    if (target_ns > pace_ns) pace_ns = target_ns;
    if (pace_ns > 0.0 && dt_ns / pace_ns < 1.9) {
        if (out_no_room) *out_no_room = true;
        return false;
    }
    if (out_alpha) *out_alpha = 0.5;
    if (out_hold_ns) *out_hold_ns = (uint64_t)(dt_ns * 0.5);
    return true;
}

static inline bool heap_s2nfg_should_generate(double dt_ns, uint64_t vsync_ns, int target_fps, bool after,
                                              double *out_alpha, uint64_t *out_hold_ns, bool *out_no_room) {
    return heap_s2nfg_should_generate_paced(dt_ns, vsync_ns, target_fps, after, 0ull, NULL,
                                            out_alpha, out_hold_ns, out_no_room);
}

// Launcher Display-scaling swapchain / pointer coordinate override (Android "Scaling to the screen: Display"):
// When the Vulkan swapchain extent (sc_w x sc_h, e.g. 1560x720) is smaller than physical window pixels
// (pix_w x pix_h, e.g. 2340x1080), ImGui must render at DisplaySize=(sc_w, sc_h), FramebufferScale=(1, 1) and
// SDL window pointer coordinates (0..win_w, 0..win_h) must scale by (sc_w/win_w, sc_h/win_h).
static inline bool heap_launcher_swapchain_override(int win_w, int win_h, int pix_w, int pix_h,
                                                    int sc_w, int sc_h,
                                                    float *out_disp_w, float *out_disp_h,
                                                    float *out_fb_sx, float *out_fb_sy,
                                                    float *out_ptr_sx, float *out_ptr_sy) {
    if (sc_w > 0 && sc_h > 0 && pix_w > 0 && pix_h > 0 && (sc_w != pix_w || sc_h != pix_h)) {
        if (out_disp_w) *out_disp_w = (float)sc_w;
        if (out_disp_h) *out_disp_h = (float)sc_h;
        if (out_fb_sx) *out_fb_sx = 1.0f;
        if (out_fb_sy) *out_fb_sy = 1.0f;
        if (out_ptr_sx) *out_ptr_sx = win_w > 0 ? ((float)sc_w / (float)win_w) : 1.0f;
        if (out_ptr_sy) *out_ptr_sy = win_h > 0 ? ((float)sc_h / (float)win_h) : 1.0f;
        return true;
    }
    if (out_disp_w) *out_disp_w = (float)win_w;
    if (out_disp_h) *out_disp_h = (float)win_h;
    if (out_fb_sx) *out_fb_sx = (win_w > 0 && pix_w > 0) ? ((float)pix_w / (float)win_w) : 1.0f;
    if (out_fb_sy) *out_fb_sy = (win_h > 0 && pix_h > 0) ? ((float)pix_h / (float)win_h) : 1.0f;
    if (out_ptr_sx) *out_ptr_sx = 1.0f;
    if (out_ptr_sy) *out_ptr_sy = 1.0f;
    return false;
}

// GOB-aligned horizontal band partitioning for huge >= 8 MB block-linear CPU-written textures (e.g. 5120x5120 fmt 0x49).
enum {
    HEAP_HUGE_BANDS_MAX = 32,
    HEAP_HUGE_MIPS_MAX = 16,
};

static inline uint32_t heap_huge_band_count(uint32_t num_block_rows) {
    if (num_block_rows <= 1u) return num_block_rows;
    return num_block_rows <= (uint32_t)HEAP_HUGE_BANDS_MAX ? num_block_rows : (uint32_t)HEAP_HUGE_BANDS_MAX;
}

static inline void heap_huge_band_block_rows(uint32_t band_idx, uint32_t nbands, uint32_t num_block_rows,
                                             uint32_t *out_by0, uint32_t *out_by1) {
    uint32_t by0 = (uint32_t)(((uint64_t)band_idx * num_block_rows) / nbands);
    uint32_t by1 = (uint32_t)(((uint64_t)(band_idx + 1u) * num_block_rows) / nbands);
    if (out_by0) *out_by0 = by0;
    if (out_by1) *out_by1 = by1;
}

static inline int heap_huge_bands_coalesce_dirty(uint32_t dirty_mask, uint32_t nbands, uint32_t num_block_rows,
                                                 uint32_t gob_rows, uint32_t hb,
                                                 uint32_t out_y0[HEAP_HUGE_BANDS_MAX],
                                                 uint32_t out_rh[HEAP_HUGE_BANDS_MAX]) {
    if (!dirty_mask || !nbands || !num_block_rows || !gob_rows || !hb || !out_y0 || !out_rh) return 0;
    if (nbands > (uint32_t)HEAP_HUGE_BANDS_MAX) nbands = (uint32_t)HEAP_HUGE_BANDS_MAX;
    int n = 0;
    for (uint32_t k = 0; k < nbands; k++) {
        if (!(dirty_mask & (1u << k))) continue;
        uint32_t by0 = 0, by1 = 0;
        heap_huge_band_block_rows(k, nbands, num_block_rows, &by0, &by1);
        uint32_t y0 = by0 * gob_rows;
        uint32_t y1 = by1 * gob_rows;
        if (y0 >= hb) continue;
        if (y1 > hb) y1 = hb;
        if (y0 >= y1) continue;
        if (n > 0 && y0 <= out_y0[n - 1] + out_rh[n - 1]) {
            if (y1 > out_y0[n - 1] + out_rh[n - 1]) out_rh[n - 1] = y1 - out_y0[n - 1];
        } else {
            out_y0[n] = y0;
            out_rh[n] = y1 - y0;
            n++;
        }
    }
    return n;
}

// ================================================================== Per-command-buffer redundant state filter
// Tracks last-bound graphics/compute pipelines, descriptor sets (layout + dynamic offsets), index/vertex buffers
// (buffer + offset + stride/type), and hot dynamic states on the active command buffer so duplicate vkCmdBind* /
// vkCmdSet* calls are elided. Strictly reset on every vkBeginCommandBuffer and pass / external CB boundary.
enum {
    HEAP_CS_GPIPE   = 1u << 0,
    HEAP_CS_DT      = 1u << 1,
    HEAP_CS_DW      = 1u << 2,
    HEAP_CS_DOP     = 1u << 3,
    HEAP_CS_STEN    = 1u << 4,
    HEAP_CS_SFACE0  = 1u << 5,
    HEAP_CS_SFACE1  = 1u << 6,
    HEAP_CS_BC      = 1u << 7,
    HEAP_CS_CULL    = 1u << 8,
    HEAP_CS_FF      = 1u << 9,
    HEAP_CS_TOPO    = 1u << 10,
    HEAP_CS_PRE     = 1u << 11,
    HEAP_CS_DBE     = 1u << 12,
    HEAP_CS_DB      = 1u << 13,
    HEAP_CS_VP      = 1u << 14,
    HEAP_CS_SC      = 1u << 15,
    HEAP_CS_IB      = 1u << 16,
    HEAP_CS_GSETS   = 1u << 17,
    HEAP_CS_VI      = 1u << 18,
    HEAP_CS_CPIPE   = 1u << 19,
    HEAP_CS_CSET    = 1u << 20,
    HEAP_CS_VB_SLOTS = 17,
    HEAP_CS_DYN_MAX  = 64,
};

typedef struct {
    uint32_t known;
    uint32_t vb_known;
    uint8_t set_known;
    uint64_t gpipe, cpipe;
    uint32_t dt, dw, dop, sten, cull, ff, topo, pre, dbe;
    uint32_t sface[2][7];
    float bc[4], db[3];
    float vp[6];
    int32_t sc_x, sc_y;
    uint32_t sc_w, sc_h;
    uint64_t ib_buf, ib_off;
    uint32_t ib_type;
    uint64_t vb_buf[HEAP_CS_VB_SLOTS];
    uint64_t vb_off[HEAP_CS_VB_SLOTS];
    uint32_t vb_stride[HEAP_CS_VB_SLOTS];
    uint64_t glayout, gsets[2];
    uint32_t ndyn[2];
    uint32_t dyn[2][HEAP_CS_DYN_MAX];
    uint64_t clayout, cset;
    uint64_t vi_gen;
    uint32_t vi_mask;
} HeapCmdStateFilter;

static inline void heap_cmd_state_reset(HeapCmdStateFilter *s) {
    if (!s) return;
    s->known = 0u;
    s->vb_known = 0u;
    s->set_known = 0u;
}

static inline void heap_cmd_state_invalidate_bits(HeapCmdStateFilter *s, uint32_t bits) {
    if (s) s->known &= ~bits;
}

static inline bool heap_cmd_state_bind_gpipe(HeapCmdStateFilter *s, bool enabled, uint64_t pipe) {
    if (enabled && (s->known & HEAP_CS_GPIPE) && s->gpipe == pipe) return false;
    s->known |= HEAP_CS_GPIPE;
    s->gpipe = pipe;
    return true;
}

static inline bool heap_cmd_state_bind_cpipe(HeapCmdStateFilter *s, bool enabled, uint64_t pipe) {
    if (enabled && (s->known & HEAP_CS_CPIPE) && s->cpipe == pipe) return false;
    s->known |= HEAP_CS_CPIPE;
    s->cpipe = pipe;
    return true;
}

static inline bool heap_cmd_state_bind_ib(HeapCmdStateFilter *s, bool enabled,
                                          uint64_t buf, uint64_t off, uint32_t itype) {
    if (enabled && (s->known & HEAP_CS_IB) &&
        s->ib_buf == buf && s->ib_off == off && s->ib_type == itype)
        return false;
    s->known |= HEAP_CS_IB;
    s->ib_buf = buf;
    s->ib_off = off;
    s->ib_type = itype;
    return true;
}

static inline bool heap_cmd_state_bind_vb(HeapCmdStateFilter *s, bool enabled, uint32_t slot,
                                          uint64_t buf, uint64_t off, uint32_t stride) {
    if (slot >= (uint32_t)HEAP_CS_VB_SLOTS) return true;
    uint32_t bit = 1u << slot;
    if (enabled && (s->vb_known & bit) &&
        s->vb_buf[slot] == buf && s->vb_off[slot] == off && s->vb_stride[slot] == stride)
        return false;
    s->vb_known |= bit;
    s->vb_buf[slot] = buf;
    s->vb_off[slot] = off;
    s->vb_stride[slot] = stride;
    return true;
}

// Returns bitmask of graphics descriptor set slots that must be bound:
//   0 = skip both, 1 = bind set 0 only, 2 = bind set 1 only, 3 = bind sets 0..1 together.
static inline uint8_t heap_cmd_state_bind_gsets(HeapCmdStateFilter *s, bool enabled, uint64_t layout,
                                                uint64_t set0, uint32_t ndyn0, const uint32_t *dyn0,
                                                uint64_t set1, uint32_t ndyn1, const uint32_t *dyn1) {
    if (!enabled) return 3u;
    if (ndyn0 > (uint32_t)HEAP_CS_DYN_MAX || ndyn1 > (uint32_t)HEAP_CS_DYN_MAX) {
        s->set_known = 0u;
        return 3u;
    }
    if (!(s->known & HEAP_CS_GSETS) || s->glayout != layout) {
        s->known |= HEAP_CS_GSETS;
        s->glayout = layout;
        s->set_known = 0u;
    }
    bool same0 = (s->set_known & 1u) != 0u && s->gsets[0] == set0 && s->ndyn[0] == ndyn0;
    for (uint32_t i = 0; same0 && i < ndyn0; i++) same0 = (s->dyn[0][i] == dyn0[i]);
    bool same1 = (s->set_known & 2u) != 0u && s->gsets[1] == set1 && s->ndyn[1] == ndyn1;
    for (uint32_t i = 0; same1 && i < ndyn1; i++) same1 = (s->dyn[1][i] == dyn1[i]);
    uint8_t dirty = (uint8_t)((same0 ? 0u : 1u) | (same1 ? 0u : 2u));
    if (dirty & 1u) {
        s->gsets[0] = set0;
        s->ndyn[0] = ndyn0;
        for (uint32_t i = 0; i < ndyn0; i++) s->dyn[0][i] = dyn0[i];
        s->set_known |= 1u;
    }
    if (dirty & 2u) {
        s->gsets[1] = set1;
        s->ndyn[1] = ndyn1;
        for (uint32_t i = 0; i < ndyn1; i++) s->dyn[1][i] = dyn1[i];
        s->set_known |= 2u;
    }
    return dirty;
}

static inline bool heap_cmd_state_bind_cset(HeapCmdStateFilter *s, bool enabled, uint64_t layout, uint64_t set0) {
    if (enabled && (s->known & HEAP_CS_CSET) && s->clayout == layout && s->cset == set0) return false;
    s->known |= HEAP_CS_CSET;
    s->clayout = layout;
    s->cset = set0;
    return true;
}

static inline bool heap_cmd_state_set_vp(HeapCmdStateFilter *s, bool enabled,
                                         float x, float y, float w, float h, float min_d, float max_d) {
    if (enabled && (s->known & HEAP_CS_VP) &&
        s->vp[0] == x && s->vp[1] == y && s->vp[2] == w && s->vp[3] == h &&
        s->vp[4] == min_d && s->vp[5] == max_d)
        return false;
    s->known |= HEAP_CS_VP;
    s->vp[0] = x; s->vp[1] = y; s->vp[2] = w; s->vp[3] = h; s->vp[4] = min_d; s->vp[5] = max_d;
    return true;
}

static inline bool heap_cmd_state_set_sc(HeapCmdStateFilter *s, bool enabled,
                                         int32_t x, int32_t y, uint32_t w, uint32_t h) {
    if (enabled && (s->known & HEAP_CS_SC) &&
        s->sc_x == x && s->sc_y == y && s->sc_w == w && s->sc_h == h)
        return false;
    s->known |= HEAP_CS_SC;
    s->sc_x = x; s->sc_y = y; s->sc_w = w; s->sc_h = h;
    return true;
}

static inline bool heap_cmd_state_need_u32(HeapCmdStateFilter *s, bool enabled, uint32_t bit,
                                           uint32_t *field, uint32_t val) {
    if (enabled && (s->known & bit) && *field == val) return false;
    s->known |= bit;
    *field = val;
    return true;
}

// ================================================================== Low-FPS quick-press input latching
// Latches physical button rising edges (bits 0..15: A..DOWN) between guest GetNpadState polls so rapid
// dodge/parry/jump taps released before a 16-24 FPS frame finishes are still observed by the next guest poll.
// Stale latched presses expire after 500 ms so freezes/stalls never replay old taps.
enum {
    HEAP_INPUT_LATCH_BITS = 16,
    HEAP_INPUT_LATCH_EXPIRE_MS = 500,
};
#define HEAP_INPUT_LATCH_EXPIRE_NS 500000000ull

typedef struct {
    uint64_t prev_raw;
    uint64_t latched_mask;
    uint64_t latched_at_ns[HEAP_INPUT_LATCH_BITS];
} HeapInputLatch;

// LARECOMP_INPUT_LATCH (default 1): enables quick-press rising-edge input latching.
static inline bool heap_input_latch_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline void heap_input_latch_reset(HeapInputLatch *l, uint64_t cur_raw) {
    if (!l) return;
    l->prev_raw = cur_raw & ((1ull << HEAP_INPUT_LATCH_BITS) - 1ull);
    l->latched_mask = 0ull;
}

static inline void heap_input_latch_update(HeapInputLatch *l, uint64_t raw_buttons, uint64_t now_ns) {
    if (!l) return;
    uint64_t cur = raw_buttons & ((1ull << HEAP_INPUT_LATCH_BITS) - 1ull);
    uint64_t rising = cur & ~l->prev_raw;
    l->prev_raw = cur;
    while (rising) {
        int bit = __builtin_ctzll(rising);
        rising &= rising - 1ull;
        l->latched_mask |= (1ull << bit);
        l->latched_at_ns[bit] = now_ns;
    }
}

// Consumes any non-expired (<= 500 ms) latched quick-presses into `live_buttons` for the current guest poll.
static inline uint64_t heap_input_latch_consume(HeapInputLatch *l, uint64_t live_buttons, uint64_t now_ns) {
    if (!l) return live_buttons;
    heap_input_latch_update(l, live_buttons, now_ns);
    uint64_t out = live_buttons;
    uint64_t pending = l->latched_mask;
    l->latched_mask = 0ull;
    while (pending) {
        int bit = __builtin_ctzll(pending);
        pending &= pending - 1ull;
        uint64_t t0 = l->latched_at_ns[bit];
        if (now_ns >= t0 && (now_ns - t0) <= HEAP_INPUT_LATCH_EXPIRE_NS)
            out |= (1ull << bit);
    }
    return out;
}

// ================================================================== Render-thread CPU throughput helpers
// 1. O(1) 64 KB-block-bucketed invalidation index for same-frame gcopy (avoids O(N_active) random scans on every
//    CMD_UPDATE_UNIFORM_BUFFER when LARECOMP_UBO_FRAME_DEDUP=1 keeps 2000-5000 UBO entries live per frame).
enum {
    HEAP_GCOPY_IDX_BUCKETS = 1024,
    HEAP_GCOPY_IDX_NODES = 16384,
    HEAP_GCOPY_IDX_HUGE = 256,
    HEAP_GCOPY_IDX_MAX_INV_BLOCKS = 4,
    HEAP_GCOPY_IDX_SMALL_MAX_CHAIN = 8,
    HEAP_GCOPY_IDX_SMALL_NODE_HEADROOM = 1024,
};

typedef struct {
    uint16_t slot;
    uint16_t next;  // 1-based index into nodes[], 0 = end
} HeapGcopyIdxNode;

typedef struct {
    uint16_t head[HEAP_GCOPY_IDX_BUCKETS];  // 1-based index into nodes[], 0 = empty
    uint8_t depth[HEAP_GCOPY_IDX_BUCKETS];  // saturating chain depth per bucket (O(1) busy-bucket check)
    HeapGcopyIdxNode nodes[HEAP_GCOPY_IDX_NODES];
    uint16_t huge[HEAP_GCOPY_IDX_HUGE];
    uint32_t nnodes;
    uint16_t nhuge;
    bool overflow;
} HeapGcopyBlockIndex;

static inline uint32_t heap_gcopy_idx_bucket(uint64_t blk64k) {
    return (uint32_t)((blk64k * 0x9E3779B97F4A7C15ull) >> 54) & (uint32_t)(HEAP_GCOPY_IDX_BUCKETS - 1);
}

static inline void heap_gcopy_idx_reset(HeapGcopyBlockIndex *idx) {
    if (!idx) return;
    for (uint32_t i = 0; i < (uint32_t)HEAP_GCOPY_IDX_BUCKETS; i++) {
        idx->head[i] = 0u;
        idx->depth[i] = 0u;
    }
    idx->nnodes = 0u;
    idx->nhuge = 0u;
    idx->overflow = false;
}

static inline bool heap_gcopy_idx_same_blocks(uint64_t a0, uint64_t s0, uint64_t a1, uint64_t s1) {
    if (!s0 || !s1) return false;
    uint64_t e0 = (UINT64_MAX - a0 < s0) ? UINT64_MAX : (a0 + s0);
    uint64_t e1 = (UINT64_MAX - a1 < s1) ? UINT64_MAX : (a1 + s1);
    return (a0 >> 16) == (a1 >> 16) && ((e0 - 1ull) >> 16) == ((e1 - 1ull) >> 16);
}

// Fast O(1) check whether a small (<= 512 B) UBO can safely insert into g_gcopy_idx without
// creating heavy bucket chains or pushing nnodes toward overflow.
static inline bool heap_gcopy_idx_allow_small_insert(const HeapGcopyBlockIndex *idx, uint64_t addr, uint64_t size) {
    if (!idx || !size || idx->overflow) return false;
    if (idx->nnodes + (uint32_t)HEAP_GCOPY_IDX_SMALL_NODE_HEADROOM >= (uint32_t)HEAP_GCOPY_IDX_NODES)
        return false;
    uint64_t end = (UINT64_MAX - addr < size) ? UINT64_MAX : (addr + size);
    uint64_t b0 = addr >> 16;
    uint64_t b1 = (end - 1ull) >> 16;
    if (b1 - b0 > 1ull) return false;
    if (idx->depth[heap_gcopy_idx_bucket(b0)] >= (uint8_t)HEAP_GCOPY_IDX_SMALL_MAX_CHAIN) return false;
    if (b1 != b0 && idx->depth[heap_gcopy_idx_bucket(b1)] >= (uint8_t)HEAP_GCOPY_IDX_SMALL_MAX_CHAIN) return false;
    return true;
}

static inline void heap_gcopy_idx_insert(HeapGcopyBlockIndex *idx, uint16_t slot, uint64_t addr, uint64_t size) {
    if (!idx || !size || idx->overflow) return;
    uint64_t end = (UINT64_MAX - addr < size) ? UINT64_MAX : (addr + size);
    uint64_t b0 = addr >> 16;
    uint64_t b1 = (end - 1ull) >> 16;
    if (b1 - b0 <= 1ull) {
        uint32_t need = (b1 == b0) ? 1u : 2u;
        if (idx->nnodes + need > (uint32_t)HEAP_GCOPY_IDX_NODES) {
            idx->overflow = true;
            return;
        }
        uint32_t h0 = heap_gcopy_idx_bucket(b0);
        uint16_t n0 = (uint16_t)(++idx->nnodes);
        idx->nodes[n0 - 1u] = (HeapGcopyIdxNode){.slot = slot, .next = idx->head[h0]};
        idx->head[h0] = n0;
        if (idx->depth[h0] < 255u) idx->depth[h0]++;
        if (b1 != b0) {
            uint32_t h1 = heap_gcopy_idx_bucket(b1);
            uint16_t n1 = (uint16_t)(++idx->nnodes);
            idx->nodes[n1 - 1u] = (HeapGcopyIdxNode){.slot = slot, .next = idx->head[h1]};
            idx->head[h1] = n1;
            if (idx->depth[h1] < 255u) idx->depth[h1]++;
        }
        return;
    }
    if (idx->nhuge < (uint16_t)HEAP_GCOPY_IDX_HUGE) {
        idx->huge[idx->nhuge++] = slot;
    } else {
        idx->overflow = true;
    }
}

// Visits only slots whose 64 KB block(s) intersect [lo, hi) plus any huge (> 2-block) entries.
// Returns true if handled via O(1) buckets; returns false if caller must fall back to full linear scan
// (e.g. index overflowed or invalidation spans > 4 aligned 64 KB blocks).
// Callback `drop_fn(slot, lo, hi, ctx)` returns true if `slot` was invalidated (or already dead) and can be unlinked.
static inline bool heap_gcopy_idx_invalidate(HeapGcopyBlockIndex *idx, uint64_t lo, uint64_t hi,
                                             bool (*drop_fn)(uint16_t slot, uint64_t lo, uint64_t hi, void *ctx),
                                             void *ctx) {
    if (!idx || !drop_fn || hi <= lo) return true;
    if (idx->overflow) return false;
    uint64_t b0 = lo >> 16;
    uint64_t b1 = (hi - 1ull) >> 16;
    if (b1 - b0 > (uint64_t)HEAP_GCOPY_IDX_MAX_INV_BLOCKS) return false;
    for (uint64_t b = b0; b <= b1; b++) {
        uint32_t h = heap_gcopy_idx_bucket(b);
        uint16_t *pp = &idx->head[h];
        uint32_t live = 0u;
        while (*pp) {
            uint16_t ni = *pp;
            HeapGcopyIdxNode *node = &idx->nodes[ni - 1u];
            if (drop_fn(node->slot, lo, hi, ctx)) *pp = node->next;
            else {
                pp = &node->next;
                live++;
            }
        }
        idx->depth[h] = live > 255u ? 255u : (uint8_t)live;
    }
    for (int i = (int)idx->nhuge - 1; i >= 0; i--) {
        if (drop_fn(idx->huge[i], lo, hi, ctx))
            idx->huge[i] = idx->huge[--idx->nhuge];
    }
    return true;
}

// 64-bit 64 KB block bloom filter for gcopy_big[]: rejects non-overlapping addresses in 1 cycle
// instead of walking all 32 entries on every gcopy miss.
static inline uint64_t heap_gcopy_big_blk_bit(uint64_t blk64k) {
    return 1ull << ((blk64k * 0x9E3779B97F4A7C15ull) >> 58);
}

static inline uint64_t heap_gcopy_big_bloom_mask(uint64_t addr, uint64_t size) {
    if (!size) return 0ull;
    uint64_t end = (UINT64_MAX - addr < size) ? UINT64_MAX : (addr + size);
    uint64_t b0 = addr >> 16;
    uint64_t b1 = (end - 1ull) >> 16;
    if (b1 - b0 > 8ull) return ~0ull;
    uint64_t m = 0ull;
    for (uint64_t b = b0; b <= b1; b++) m |= heap_gcopy_big_blk_bit(b);
    return m;
}

static inline uint64_t heap_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Vectorized ARM64 NEON (with exact 64-bit word unrolled portable C fallback) fast content hash for
// copy_dedupe / gmap_copy (in-memory only; never touches vk_pipelines.bin or .smeta hashes).
static inline uint64_t heap_ubo_fast_hash(const void *data, uint64_t size) {
    const uint8_t *p = (const uint8_t *)data;
    if (!p || !size) return 0x9E3779B97F4A7C15ull;
    uint64_t off = 0ull;
    uint64_t h0 = 0x9E3779B97F4A7C15ull ^ size;
    uint64_t h1 = 0xBF58476D1CE4E5B9ull ^ (size * 0x100000001B3ull);
#if defined(__aarch64__)
    if (size >= 64ull) {
        uint64x2_t a0 = {h0, 0x94D049BB133111EBull ^ size};
        uint64x2_t a1 = {h1, 0xC2B2AE3D27D4EB4Full + size};
        uint64x2_t a2 = {0xD6E8FEB86659FD93ull ^ h0, 0xA0761D6478BD642Full ^ h1};
        uint64x2_t a3 = {0xE7037ED1A0B428DBull + h0, 0x8EBC6AF09C88C6E3ull + h1};
        uint64x2_t pos = {0x9E3779B97F4A7C15ull ^ size, 0xBF58476D1CE4E5B9ull + size};
        const uint64x2_t step = {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull};
        for (; off + 64ull <= size; off += 64ull) {
            uint64x2_t v0 = vld1q_u64((const uint64_t *)(p + off + 0));
            uint64x2_t v1 = vld1q_u64((const uint64_t *)(p + off + 16));
            uint64x2_t v2 = vld1q_u64((const uint64_t *)(p + off + 32));
            uint64x2_t v3 = vld1q_u64((const uint64_t *)(p + off + 48));
            a0 = vaddq_u64(veorq_u64(a0, v0), pos);
            a1 = vaddq_u64(veorq_u64(a1, v1), pos);
            a2 = vaddq_u64(veorq_u64(a2, v2), pos);
            a3 = vaddq_u64(veorq_u64(a3, v3), pos);
            pos = vaddq_u64(pos, step);
        }
        h0 = heap_mix64(vgetq_lane_u64(a0, 0) ^ 0x9E3779B97F4A7C15ull) ^
             heap_mix64(vgetq_lane_u64(a0, 1) + 0xBF58476D1CE4E5B9ull) ^
             heap_mix64(vgetq_lane_u64(a2, 0) ^ 0xD6E8FEB86659FD93ull) ^
             heap_mix64(vgetq_lane_u64(a2, 1) + 0xA0761D6478BD642Full);
        h1 = heap_mix64(vgetq_lane_u64(a1, 0) ^ 0x94D049BB133111EBull) ^
             heap_mix64(vgetq_lane_u64(a1, 1) + 0xC2B2AE3D27D4EB4Full) ^
             heap_mix64(vgetq_lane_u64(a3, 0) ^ 0xE7037ED1A0B428DBull) ^
             heap_mix64(vgetq_lane_u64(a3, 1) + 0x8EBC6AF09C88C6E3ull);
    }
#else
    if (size >= 64ull) {
        uint64_t a0_0 = h0, a0_1 = 0x94D049BB133111EBull ^ size;
        uint64_t a1_0 = h1, a1_1 = 0xC2B2AE3D27D4EB4Full + size;
        uint64_t a2_0 = 0xD6E8FEB86659FD93ull ^ h0, a2_1 = 0xA0761D6478BD642Full ^ h1;
        uint64_t a3_0 = 0xE7037ED1A0B428DBull + h0, a3_1 = 0x8EBC6AF09C88C6E3ull + h1;
        uint64_t pos_0 = 0x9E3779B97F4A7C15ull ^ size, pos_1 = 0xBF58476D1CE4E5B9ull + size;
        for (; off + 64ull <= size; off += 64ull) {
            uint64_t v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
            __builtin_memcpy(&v0_0, p + off + 0, 8);
            __builtin_memcpy(&v0_1, p + off + 8, 8);
            __builtin_memcpy(&v1_0, p + off + 16, 8);
            __builtin_memcpy(&v1_1, p + off + 24, 8);
            __builtin_memcpy(&v2_0, p + off + 32, 8);
            __builtin_memcpy(&v2_1, p + off + 40, 8);
            __builtin_memcpy(&v3_0, p + off + 48, 8);
            __builtin_memcpy(&v3_1, p + off + 56, 8);
            a0_0 = (a0_0 ^ v0_0) + pos_0; a0_1 = (a0_1 ^ v0_1) + pos_1;
            a1_0 = (a1_0 ^ v1_0) + pos_0; a1_1 = (a1_1 ^ v1_1) + pos_1;
            a2_0 = (a2_0 ^ v2_0) + pos_0; a2_1 = (a2_1 ^ v2_1) + pos_1;
            a3_0 = (a3_0 ^ v3_0) + pos_0; a3_1 = (a3_1 ^ v3_1) + pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            pos_1 += 0xBF58476D1CE4E5B9ull;
        }
        h0 = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
             heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
             heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
             heap_mix64(a2_1 + 0xA0761D6478BD642Full);
        h1 = heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
             heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
             heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
             heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    }
#endif
    while (off + 8ull <= size) {
        uint64_t w = 0ull;
        __builtin_memcpy(&w, p + off, 8);
        h0 = (h0 ^ w) * 0x9E3779B97F4A7C15ull;
        h1 = (h1 + w) * 0xBF58476D1CE4E5B9ull;
        off += 8ull;
    }
    if (off < size) {
        uint64_t tail = 0ull;
        uint32_t shift = 0u;
        while (off < size) {
            tail |= (uint64_t)p[off++] << shift;
            shift += 8u;
        }
        h0 = (h0 ^ tail) * 0x9E3779B97F4A7C15ull;
        h1 = (h1 + tail) * 0xBF58476D1CE4E5B9ull;
    }
    return heap_mix64(h0 ^ heap_mix64(h1 + 0x9E3779B97F4A7C15ull));
}

// Per-(stage, slot) ephemeral/streaming small-UBO detector + 8-slot L1 recent-copy ring.
// Detects per-draw streaming transform UBOs (<= 512 B advancing monotonically through a per-frame ring buffer)
// so they bypass the 384 KB gcopy[] table, 32-entry gcopy_big[] scan, and g_gcopy_idx bucket chaining, while
// still deduplicating immediate same-draw VS+FS or adjacent-draw sharing in a 256-byte L1 ring.
enum {
    HEAP_UBO_SMALL_MAX_BYTES = 512,
    HEAP_UBO_EPHEMERAL_MAX_BYTES = 2048,
    HEAP_UBO_STREAM_MAX_STEP = 2048,
    HEAP_UBO_EPHEMERAL_MAX_STEP = 8192,
    HEAP_UBO_STREAM_STREAK_TRIG = 2,
    HEAP_UBO_RECENT_SETS = 8,
    HEAP_UBO_RECENT_WAYS = 2,
    HEAP_UBO_RECENT_SLOTS = HEAP_UBO_RECENT_SETS * HEAP_UBO_RECENT_WAYS,
};

typedef struct {
    uint64_t last_addr[2][18];
    uint8_t streak[2][18];
} HeapUboStreamTracker;

static inline void heap_ubo_stream_reset(HeapUboStreamTracker *t) {
    if (!t) return;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 18; i++) {
            t->last_addr[s][i] = 0ull;
            t->streak[s][i] = 0u;
        }
    }
}

// Returns true when (stage, slot) exhibits streaming per-draw ring-buffer UBO behavior up to max_bytes.
static inline bool heap_ubo_stream_observe_ex(HeapUboStreamTracker *t, int stage, int slot, uint64_t addr,
                                              uint64_t size, uint64_t max_bytes, uint64_t max_step) {
    if (!t || (unsigned)stage >= 2u || (unsigned)slot >= 18u || size == 0ull || size > max_bytes)
        return false;
    uint64_t prev = t->last_addr[stage][slot];
    t->last_addr[stage][slot] = addr;
    if (!prev || addr == prev) {
        t->streak[stage][slot] = 0u;
        return false;
    }
    if (addr > prev && (addr - prev) <= max_step) {
        if (t->streak[stage][slot] < 255u) t->streak[stage][slot]++;
    } else {
        t->streak[stage][slot] >>= 1;
    }
    return t->streak[stage][slot] >= (uint8_t)HEAP_UBO_STREAM_STREAK_TRIG;
}

// Returns true when (stage, slot) exhibits streaming per-draw ring-buffer UBO behavior for <= 512 B UBOs.
static inline bool heap_ubo_stream_observe(HeapUboStreamTracker *t, int stage, int slot, uint64_t addr, uint64_t size) {
    return heap_ubo_stream_observe_ex(t, stage, slot, addr, size, (uint64_t)HEAP_UBO_SMALL_MAX_BYTES,
                                      (uint64_t)HEAP_UBO_STREAM_MAX_STEP);
}

typedef struct {
    uint64_t addr;
    uint64_t buf_handle;
    uint32_t size;
    uint32_t off;
    uint32_t sub_seq;
} HeapUboRecentEnt;

typedef struct {
    uint64_t key;
    uint16_t valid_mask;
    uint8_t rr[HEAP_UBO_RECENT_SETS];
    HeapUboRecentEnt ent[HEAP_UBO_RECENT_SLOTS];
} HeapUboRecentRing;

static inline uint32_t heap_ubo_recent_set_idx(uint64_t addr) {
    return (uint32_t)(((addr >> 6) ^ (addr >> 13)) & (uint64_t)(HEAP_UBO_RECENT_SETS - 1));
}

static inline void heap_ubo_recent_reset(HeapUboRecentRing *r) {
    if (!r) return;
    r->valid_mask = 0u;
    for (int i = 0; i < HEAP_UBO_RECENT_SETS; i++) r->rr[i] = 0u;
    r->key = 0ull;
}

static inline bool heap_ubo_recent_lookup_ex(const HeapUboRecentRing *r, bool fdedup, uint64_t active_key,
                                             uint32_t pending_seq, uint64_t addr, uint64_t size, bool allow_larger,
                                             uint64_t *out_buf, uint32_t *out_off) {
    if (!r || r->key != active_key || !r->valid_mask) return false;
    uint32_t base = heap_ubo_recent_set_idx(addr) * (uint32_t)HEAP_UBO_RECENT_WAYS;
    uint16_t smask = (uint16_t)((r->valid_mask >> base) & 3u);
    if (!smask) return false;
    for (uint32_t w = 0u; w < (uint32_t)HEAP_UBO_RECENT_WAYS; w++) {
        if (!(smask & (1u << w))) continue;
        const HeapUboRecentEnt *e = &r->ent[base + w];
        if ((fdedup || e->sub_seq == pending_seq) && e->addr == addr &&
            (e->size == size || (allow_larger && e->size > size))) {
            if (out_buf) *out_buf = e->buf_handle;
            if (out_off) *out_off = e->off;
            return true;
        }
    }
    return false;
}

static inline bool heap_ubo_recent_lookup(const HeapUboRecentRing *r, uint64_t active_key, uint32_t pending_seq,
                                          uint64_t addr, uint64_t size, bool allow_larger,
                                          uint64_t *out_buf, uint32_t *out_off) {
    return heap_ubo_recent_lookup_ex(r, false, active_key, pending_seq, addr, size, allow_larger, out_buf, out_off);
}

static inline void heap_ubo_recent_store(HeapUboRecentRing *r, uint64_t active_key, uint32_t pending_seq,
                                         uint64_t addr, uint32_t size, uint64_t buf_handle, uint32_t off) {
    if (!r) return;
    if (r->key != active_key) {
        r->key = active_key;
        r->valid_mask = 0u;
        for (int i = 0; i < HEAP_UBO_RECENT_SETS; i++) r->rr[i] = 0u;
    }
    uint32_t s = heap_ubo_recent_set_idx(addr);
    uint32_t base = s * (uint32_t)HEAP_UBO_RECENT_WAYS;
    uint32_t w = 0u;
    if (!(r->valid_mask & (uint16_t)(1u << base))) w = 0u;
    else if (r->ent[base].addr == addr) w = 0u;
    else if (!(r->valid_mask & (uint16_t)(1u << (base + 1u)))) w = 1u;
    else if (r->ent[base + 1u].addr == addr) w = 1u;
    else {
        w = r->rr[s] & 1u;
        r->rr[s] = (uint8_t)(w ^ 1u);
    }
    uint32_t idx = base + w;
    r->ent[idx] = (HeapUboRecentEnt){
        .addr = addr, .buf_handle = buf_handle, .size = size, .off = off, .sub_seq = pending_seq,
    };
    r->valid_mask |= (uint16_t)(1u << idx);
}

static inline void heap_ubo_recent_invalidate_range(HeapUboRecentRing *r, uint64_t lo, uint64_t hi) {
    if (!r || !r->valid_mask || hi <= lo) return;
    uint16_t m = r->valid_mask;
    while (m) {
        int i = __builtin_ctz((unsigned)m);
        m &= (uint16_t)(m - 1u);
        if (heap_ubo_range_overlaps(r->ent[i].addr, r->ent[i].size, lo, hi))
            r->valid_mask &= (uint16_t)~(1u << i);
    }
}

// 2. Per-(stage, slot) L0 UBO cache for VS/FS game constant buffers (cb3..cb20 -> 2 x 18 = 36 slots):
//    consecutive draws sharing camera/scene/light/material UBOs hit in O(1) without probing the 8192-slot gcopy table;
//    CMD_UPDATE_UNIFORM_BUFFER invalidates only the overlapping slots via the 36-bit active_mask.
enum {
    HEAP_UBO_L0_STAGES = 2,
    HEAP_UBO_L0_SLOTS = 18,
    HEAP_UBO_L0_TOTAL = HEAP_UBO_L0_STAGES * HEAP_UBO_L0_SLOTS,
};

typedef struct {
    uint64_t addr, size, key, sub_seq;
    uint64_t buf_handle, buf_off, buf_range;
} HeapUboL0Ent;

typedef struct {
    uint64_t active_mask;
    uint64_t epoch_key;
    HeapUboL0Ent ent[HEAP_UBO_L0_TOTAL];
} HeapUboL0Cache;

static inline void heap_ubo_l0_reset(HeapUboL0Cache *c) {
    if (!c) return;
    c->active_mask = 0ull;
    c->epoch_key = 0ull;
}

static inline bool heap_ubo_l0_lookup_ex(const HeapUboL0Cache *c, int stage, int slot, bool fdedup,
                                         uint64_t active_key, uint64_t pending_seq,
                                         uint64_t addr, uint64_t size,
                                         uint64_t *out_buf, uint64_t *out_off, uint64_t *out_range) {
    if (!c || (unsigned)stage >= (unsigned)HEAP_UBO_L0_STAGES || (unsigned)slot >= (unsigned)HEAP_UBO_L0_SLOTS)
        return false;
    if (c->epoch_key != active_key) return false;
    unsigned idx = (unsigned)stage * (unsigned)HEAP_UBO_L0_SLOTS + (unsigned)slot;
    if (!(c->active_mask & (1ull << idx))) return false;
    const HeapUboL0Ent *e = &c->ent[idx];
    if (e->key != active_key || (!fdedup && e->sub_seq != pending_seq) || e->addr != addr || e->size < size)
        return false;
    if (out_buf) *out_buf = e->buf_handle;
    if (out_off) *out_off = e->buf_off;
    if (out_range) *out_range = size <= e->buf_range ? size : e->buf_range;
    return true;
}

static inline bool heap_ubo_l0_lookup(const HeapUboL0Cache *c, int stage, int slot,
                                      uint64_t active_key, uint64_t pending_seq,
                                      uint64_t addr, uint64_t size,
                                      uint64_t *out_buf, uint64_t *out_off, uint64_t *out_range) {
    if (!c || (unsigned)stage >= (unsigned)HEAP_UBO_L0_STAGES || (unsigned)slot >= (unsigned)HEAP_UBO_L0_SLOTS)
        return false;
    if (c->epoch_key != active_key) return false;
    unsigned idx = (unsigned)stage * (unsigned)HEAP_UBO_L0_SLOTS + (unsigned)slot;
    if (!(c->active_mask & (1ull << idx))) return false;
    const HeapUboL0Ent *e = &c->ent[idx];
    if (e->key != active_key || e->sub_seq != pending_seq || e->addr != addr || e->size != size)
        return false;
    if (out_buf) *out_buf = e->buf_handle;
    if (out_off) *out_off = e->buf_off;
    if (out_range) *out_range = e->buf_range;
    return true;
}

static inline void heap_ubo_l0_store(HeapUboL0Cache *c, int stage, int slot,
                                     uint64_t active_key, uint64_t pending_seq,
                                     uint64_t addr, uint64_t size,
                                     uint64_t buf_handle, uint64_t buf_off, uint64_t buf_range) {
    if (!c || (unsigned)stage >= (unsigned)HEAP_UBO_L0_STAGES || (unsigned)slot >= (unsigned)HEAP_UBO_L0_SLOTS)
        return;
    if (c->epoch_key != active_key) {
        c->active_mask = 0ull;
        c->epoch_key = active_key;
    }
    unsigned idx = (unsigned)stage * (unsigned)HEAP_UBO_L0_SLOTS + (unsigned)slot;
    c->ent[idx] = (HeapUboL0Ent){
        .addr = addr, .size = size, .key = active_key, .sub_seq = pending_seq,
        .buf_handle = buf_handle, .buf_off = buf_off, .buf_range = buf_range,
    };
    c->active_mask |= (1ull << idx);
}

static inline void heap_ubo_l0_invalidate_range(HeapUboL0Cache *c, uint64_t lo, uint64_t hi) {
    if (!c || !c->active_mask || hi <= lo) return;
    uint64_t m = c->active_mask;
    while (m) {
        int idx = __builtin_ctzll(m);
        m &= m - 1ull;
        if (heap_ubo_range_overlaps(c->ent[idx].addr, c->ent[idx].size, lo, hi))
            c->active_mask &= ~(1ull << idx);
    }
}

// 3. 64-bit pointer bloom filter for active render targets (fast-rejects non-RT sampled textures in resolve_feedback).
static inline uint64_t heap_rt_bloom_bit(uint64_t ptr_val) {
    return 1ull << (((ptr_val >> 4) * 0x9E3779B97F4A7C15ull) >> 58);
}

// 4. Dynamic-rendering pass-boundary state preservation (LARECOMP_VK_PASS_KEEP_STATE, default 1 on non-Mali dyn_render):
//    vkCmdEndRendering / vkCmdBeginRendering preserves bound graphics pipeline, descriptor sets, VB/IB, and dynamic
//    state per Vulkan spec, while every external CB writer (clear/post/present/s2nfg/device) calls vk_state_forget().
static inline bool heap_pass_keep_state_should_enable(bool dyn_render, bool is_mali, const char *env_val) {
    if (!dyn_render) return false;
    if (env_val && *env_val) return atoi(env_val) != 0;
    return !is_mali;
}

// 5. Vulkan 1.1 VkDescriptorUpdateTemplate fast miss path (LARECOMP_VK_DESC_TEMPLATE, default 1 when supported).
static inline bool heap_desc_template_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// 6. Fast glyph-atlas change detector: inline single-threaded ARM64 NEON (with portable C fallback) full-width,
//    every-2nd-row banded hash across 64 horizontal bands (64 rows/band on a 2048x4096 R8 linear atlas -> 4 MB read
//    across all 2,048 horizontal columns, ~0.2-0.3 ms/frame, zero worker futex wakeups). Impossible to miss any glyph
//    >= 2 px tall anywhere in the atlas, uploads only dirty band(s) (~128-256 KB vs 8 MB) when <= 16 bands change,
//    plus a 60-frame odd-row parity check so even a 1-px horizontal line strictly on an odd row is caught.
enum {
    HEAP_FONT_ATLAS_BANDS = 64,
    HEAP_FONT_ATLAS_BAND_PARTIAL_MAX = 16,
    HEAP_FONT_ATLAS_ODD_CHECK_FRAMES = 60,
    HEAP_FONT_ATLAS_STRIDE_ROWS = 8,
    HEAP_FONT_ATLAS_FLUSH_SAFETY_FRAMES = 60,
    HEAP_FONT_ATLAS_SAMPLE_PAGE = 4096,
    HEAP_FONT_ATLAS_SAMPLE_CHUNK = 64,
    HEAP_FONT_ATLAS_SAFETY_FRAMES = 30,
};

static inline uint32_t heap_font_atlas_band_count(uint32_t height) {
    if (!height) return 0u;
    return height < (uint32_t)HEAP_FONT_ATLAS_BANDS ? height : (uint32_t)HEAP_FONT_ATLAS_BANDS;
}

static inline void heap_font_atlas_band_rows(uint32_t band, uint32_t nbands, uint32_t height,
                                             uint32_t *out_y0, uint32_t *out_y1) {
    if (!nbands || !height) {
        if (out_y0) *out_y0 = 0u;
        if (out_y1) *out_y1 = 0u;
        return;
    }
    uint32_t y0 = (uint32_t)(((uint64_t)band * (uint64_t)height) / (uint64_t)nbands);
    uint32_t y1 = (uint32_t)(((uint64_t)(band + 1u) * (uint64_t)height) / (uint64_t)nbands);
    if (out_y0) *out_y0 = y0;
    if (out_y1) *out_y1 = y1;
}

// Computes a collision-resistant 64-bit hash over rows [y0 + parity, y1) stepping by 2 rows, covering ALL
// horizontal columns [0, row_bytes) with unrolled 64 B/iter NEON (vld1q_u64 + vaddq_u64 + veorq_u64 + lane/row
// rotation so zero-XOR collisions cannot hide glyph swaps). Scalar fallback produces bit-identical results.
static inline uint64_t heap_font_atlas_hash_band_2row_scalar(const uint8_t *src, uint32_t row_bytes,
                                                             uint64_t stride_bytes, uint32_t y0, uint32_t y1,
                                                             uint32_t parity, uint32_t band_idx) {
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 >= y1) return 0ull;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    ((uint64_t)(parity & 1u) * 0xBF58476D1CE4E5B9ull) ^
                    (uint64_t)row_bytes;
    uint64_t a0_0 = 0x9E3779B97F4A7C15ull ^ seed, a0_1 = 0x94D049BB133111EBull + seed;
    uint64_t a1_0 = 0xBF58476D1CE4E5B9ull + seed, a1_1 = 0xC2B2AE3D27D4EB4Full ^ seed;
    uint64_t a2_0 = 0xD6E8FEB86659FD93ull ^ seed, a2_1 = 0xA0761D6478BD642Full + seed;
    uint64_t a3_0 = 0xE7037ED1A0B428DBull + seed, a3_1 = 0x8EBC6AF09C88C6E3ull ^ seed;
    uint32_t y = y0 + (parity & 1u);
    for (; y < y1; y += 2u) {
        const uint8_t *p = src + (uint64_t)y * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64_t pos_0 = rseed, pos_1 = rseed ^ 0x94D049BB133111EBull;
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64_t v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
            __builtin_memcpy(&v0_0, p + x + 0u, 8);
            __builtin_memcpy(&v0_1, p + x + 8u, 8);
            __builtin_memcpy(&v1_0, p + x + 16u, 8);
            __builtin_memcpy(&v1_1, p + x + 24u, 8);
            __builtin_memcpy(&v2_0, p + x + 32u, 8);
            __builtin_memcpy(&v2_1, p + x + 40u, 8);
            __builtin_memcpy(&v3_0, p + x + 48u, 8);
            __builtin_memcpy(&v3_1, p + x + 56u, 8);
            a0_0 = (a0_0 ^ v0_0) + pos_0; a0_1 = (a0_1 ^ v0_1) + pos_1;
            a1_0 = (a1_0 ^ v1_0) + pos_0; a1_1 = (a1_1 ^ v1_1) + pos_1;
            a2_0 = (a2_0 ^ v2_0) + pos_0; a2_1 = (a2_1 ^ v2_1) + pos_1;
            a3_0 = (a3_0 ^ v3_0) + pos_0; a3_1 = (a3_1 ^ v3_1) + pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            pos_1 += 0xBF58476D1CE4E5B9ull;
        }
        while (x + 8u <= row_bytes) {
            uint64_t w = 0ull;
            __builtin_memcpy(&w, p + x, 8);
            a0_0 = (a0_0 ^ w) + pos_0;
            a1_0 = (a1_0 + w) ^ pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            x += 8u;
        }
        if (x < row_bytes) {
            uint64_t tail = 0ull;
            uint32_t sh = 0u;
            while (x < row_bytes) {
                tail |= (uint64_t)p[x++] << sh;
                sh += 8u;
            }
            a2_0 = (a2_0 ^ tail) + pos_0;
            a3_0 = (a3_0 + tail) ^ pos_1;
        }
        // Per-row lane/bit rotation so swapping two rows in the same band always changes the hash.
        uint64_t t0_0 = a0_0 ^ (a0_0 >> 29), t0_1 = a0_1 ^ (a0_1 >> 29);
        uint64_t na0_0 = a1_1 + pos_0, na0_1 = a1_0 + pos_1;
        uint64_t na1_0 = a2_0 + t0_0, na1_1 = a2_1 + t0_1;
        uint64_t na2_0 = a3_1 ^ (t0_0 << 13), na2_1 = a3_0 ^ (t0_1 << 13);
        uint64_t na3_0 = t0_0 + na0_0, na3_1 = t0_1 + na0_1;
        a0_0 = na0_0; a0_1 = na0_1;
        a1_0 = na1_0; a1_1 = na1_1;
        a2_0 = na2_0; a2_1 = na2_1;
        a3_0 = na3_0; a3_1 = na3_1;
    }
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
}

static inline uint64_t heap_font_atlas_hash_band_2row(const uint8_t *src, uint32_t row_bytes,
                                                      uint64_t stride_bytes, uint32_t y0, uint32_t y1,
                                                      uint32_t parity, uint32_t band_idx) {
#if defined(__aarch64__)
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 >= y1) return 0ull;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    ((uint64_t)(parity & 1u) * 0xBF58476D1CE4E5B9ull) ^
                    (uint64_t)row_bytes;
    uint64x2_t a0 = {0x9E3779B97F4A7C15ull ^ seed, 0x94D049BB133111EBull + seed};
    uint64x2_t a1 = {0xBF58476D1CE4E5B9ull + seed, 0xC2B2AE3D27D4EB4Full ^ seed};
    uint64x2_t a2 = {0xD6E8FEB86659FD93ull ^ seed, 0xA0761D6478BD642Full + seed};
    uint64x2_t a3 = {0xE7037ED1A0B428DBull + seed, 0x8EBC6AF09C88C6E3ull ^ seed};
    const uint64x2_t step = {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull};
    uint32_t y = y0 + (parity & 1u);
    for (; y < y1; y += 2u) {
        const uint8_t *p = src + (uint64_t)y * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64x2_t pos = {rseed, rseed ^ 0x94D049BB133111EBull};
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64x2_t v0 = vld1q_u64((const uint64_t *)(p + x + 0u));
            uint64x2_t v1 = vld1q_u64((const uint64_t *)(p + x + 16u));
            uint64x2_t v2 = vld1q_u64((const uint64_t *)(p + x + 32u));
            uint64x2_t v3 = vld1q_u64((const uint64_t *)(p + x + 48u));
            a0 = vaddq_u64(veorq_u64(a0, v0), pos);
            a1 = vaddq_u64(veorq_u64(a1, v1), pos);
            a2 = vaddq_u64(veorq_u64(a2, v2), pos);
            a3 = vaddq_u64(veorq_u64(a3, v3), pos);
            pos = vaddq_u64(pos, step);
        }
        if (x < row_bytes) {
            uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
            uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
            uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
            uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
            uint64_t pos_0 = vgetq_lane_u64(pos, 0), pos_1 = vgetq_lane_u64(pos, 1);
            while (x + 8u <= row_bytes) {
                uint64_t w = 0ull;
                __builtin_memcpy(&w, p + x, 8);
                a0_0 = (a0_0 ^ w) + pos_0;
                a1_0 = (a1_0 + w) ^ pos_1;
                pos_0 += 0x9E3779B97F4A7C15ull;
                x += 8u;
            }
            if (x < row_bytes) {
                uint64_t tail = 0ull;
                uint32_t sh = 0u;
                while (x < row_bytes) {
                    tail |= (uint64_t)p[x++] << sh;
                    sh += 8u;
                }
                a2_0 = (a2_0 ^ tail) + pos_0;
                a3_0 = (a3_0 + tail) ^ pos_1;
            }
            a0 = (uint64x2_t){a0_0, a0_1};
            a1 = (uint64x2_t){a1_0, a1_1};
            a2 = (uint64x2_t){a2_0, a2_1};
            a3 = (uint64x2_t){a3_0, a3_1};
            pos = (uint64x2_t){pos_0, pos_1};
        }
        uint64x2_t t0 = veorq_u64(a0, vshrq_n_u64(a0, 29));
        uint64x2_t na0 = vaddq_u64(vextq_u64(a1, a1, 1), pos);
        uint64x2_t na1 = vaddq_u64(a2, t0);
        uint64x2_t na2 = veorq_u64(vextq_u64(a3, a3, 1), vshlq_n_u64(t0, 13));
        uint64x2_t na3 = vaddq_u64(t0, na0);
        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
    }
    uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
    uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
    uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
    uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
#else
    return heap_font_atlas_hash_band_2row_scalar(src, row_bytes, stride_bytes, y0, y1, parity, band_idx);
#endif
}

static inline uint32_t heap_font_atlas_hash_bands_2row(const uint8_t *src, uint32_t row_bytes,
                                                       uint64_t stride_bytes, uint32_t height,
                                                       uint32_t parity,
                                                       uint64_t out_hashes[HEAP_FONT_ATLAS_BANDS]) {
    uint32_t nbands = heap_font_atlas_band_count(height);
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || !nbands || !out_hashes) return 0u;
    for (uint32_t b = 0u; b < nbands; b++) {
        uint32_t y0 = 0u, y1 = 0u;
        heap_font_atlas_band_rows(b, nbands, height, &y0, &y1);
        out_hashes[b] = heap_font_atlas_hash_band_2row(src, row_bytes, stride_bytes, y0, y1, parity, b);
    }
    return nbands;
}

static inline uint64_t heap_font_atlas_band_dirty_mask(const uint64_t old_h[HEAP_FONT_ATLAS_BANDS],
                                                       const uint64_t new_h[HEAP_FONT_ATLAS_BANDS],
                                                       uint32_t nbands) {
    if (!old_h || !new_h || !nbands) return ~0ull;
    if (nbands > (uint32_t)HEAP_FONT_ATLAS_BANDS) nbands = (uint32_t)HEAP_FONT_ATLAS_BANDS;
    uint64_t mask = 0ull;
    for (uint32_t b = 0u; b < nbands; b++) {
        if (old_h[b] != new_h[b]) mask |= (1ull << b);
    }
    return mask;
}

static inline bool heap_font_atlas_band_use_partial(uint64_t dirty_mask) {
    return dirty_mask != 0ull && (uint32_t)__builtin_popcountll(dirty_mask) <= (uint32_t)HEAP_FONT_ATLAS_BAND_PARTIAL_MAX;
}

// Coalesces contiguous dirty 64-row bands into [out_y0[k], out_y0[k] + out_h[k]) sub-region upload spans.
static inline int heap_font_atlas_band_dirty_spans(uint64_t dirty_mask, uint32_t nbands, uint32_t height,
                                                   uint32_t out_y0[HEAP_FONT_ATLAS_BANDS],
                                                   uint32_t out_h[HEAP_FONT_ATLAS_BANDS]) {
    if (!dirty_mask || !nbands || !height || !out_y0 || !out_h) return 0;
    if (nbands > (uint32_t)HEAP_FONT_ATLAS_BANDS) nbands = (uint32_t)HEAP_FONT_ATLAS_BANDS;
    int n = 0;
    for (uint32_t b = 0u; b < nbands; b++) {
        if (!(dirty_mask & (1ull << b))) continue;
        uint32_t y0 = 0u, y1 = 0u;
        heap_font_atlas_band_rows(b, nbands, height, &y0, &y1);
        if (y0 >= y1) continue;
        if (n > 0 && y0 <= out_y0[n - 1] + out_h[n - 1]) {
            if (y1 > out_y0[n - 1] + out_h[n - 1]) out_h[n - 1] = y1 - out_y0[n - 1];
        } else {
            out_y0[n] = y0;
            out_h[n] = y1 - y0;
            n++;
        }
    }
    return n;
}

// General strided full-width band hash: hashes rows [y0 + (phase % step), y1) stepping by `step` rows across
// ALL horizontal columns [0, row_bytes). step=8 (rotating phase 0..7) reads only 1 MB per check on a 2048x4096
// R8 linear atlas (4x less DRAM traffic / L3 thrash than step=2) while catching every >= 8 px glyph immediately.
static inline uint64_t heap_font_atlas_hash_band_strided_scalar(const uint8_t *src, uint32_t row_bytes,
                                                                uint64_t stride_bytes, uint32_t y0, uint32_t y1,
                                                                uint32_t phase, uint32_t step, uint32_t band_idx) {
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 >= y1 || !step) return 0ull;
    uint32_t ph = phase % step;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    ((uint64_t)ph * 0xBF58476D1CE4E5B9ull) ^
                    ((uint64_t)step * 0x94D049BB133111EBull) ^
                    (uint64_t)row_bytes;
    uint64_t a0_0 = 0x9E3779B97F4A7C15ull ^ seed, a0_1 = 0x94D049BB133111EBull + seed;
    uint64_t a1_0 = 0xBF58476D1CE4E5B9ull + seed, a1_1 = 0xC2B2AE3D27D4EB4Full ^ seed;
    uint64_t a2_0 = 0xD6E8FEB86659FD93ull ^ seed, a2_1 = 0xA0761D6478BD642Full + seed;
    uint64_t a3_0 = 0xE7037ED1A0B428DBull + seed, a3_1 = 0x8EBC6AF09C88C6E3ull ^ seed;
    for (uint32_t y = y0 + ph; y < y1; y += step) {
        const uint8_t *p = src + (uint64_t)y * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64_t pos_0 = rseed, pos_1 = rseed ^ 0x94D049BB133111EBull;
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64_t v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
            __builtin_memcpy(&v0_0, p + x + 0u, 8);
            __builtin_memcpy(&v0_1, p + x + 8u, 8);
            __builtin_memcpy(&v1_0, p + x + 16u, 8);
            __builtin_memcpy(&v1_1, p + x + 24u, 8);
            __builtin_memcpy(&v2_0, p + x + 32u, 8);
            __builtin_memcpy(&v2_1, p + x + 40u, 8);
            __builtin_memcpy(&v3_0, p + x + 48u, 8);
            __builtin_memcpy(&v3_1, p + x + 56u, 8);
            a0_0 = (a0_0 ^ v0_0) + pos_0; a0_1 = (a0_1 ^ v0_1) + pos_1;
            a1_0 = (a1_0 ^ v1_0) + pos_0; a1_1 = (a1_1 ^ v1_1) + pos_1;
            a2_0 = (a2_0 ^ v2_0) + pos_0; a2_1 = (a2_1 ^ v2_1) + pos_1;
            a3_0 = (a3_0 ^ v3_0) + pos_0; a3_1 = (a3_1 ^ v3_1) + pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            pos_1 += 0xBF58476D1CE4E5B9ull;
        }
        while (x + 8u <= row_bytes) {
            uint64_t w = 0ull;
            __builtin_memcpy(&w, p + x, 8);
            a0_0 = (a0_0 ^ w) + pos_0;
            a1_0 = (a1_0 + w) ^ pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            x += 8u;
        }
        if (x < row_bytes) {
            uint64_t tail = 0ull;
            uint32_t sh = 0u;
            while (x < row_bytes) {
                tail |= (uint64_t)p[x++] << sh;
                sh += 8u;
            }
            a2_0 = (a2_0 ^ tail) + pos_0;
            a3_0 = (a3_0 + tail) ^ pos_1;
        }
        uint64_t t0_0 = a0_0 ^ (a0_0 >> 29), t0_1 = a0_1 ^ (a0_1 >> 29);
        uint64_t na0_0 = a1_1 + pos_0, na0_1 = a1_0 + pos_1;
        uint64_t na1_0 = a2_0 + t0_0, na1_1 = a2_1 + t0_1;
        uint64_t na2_0 = a3_1 ^ (t0_0 << 13), na2_1 = a3_0 ^ (t0_1 << 13);
        uint64_t na3_0 = t0_0 + na0_0, na3_1 = t0_1 + na0_1;
        a0_0 = na0_0; a0_1 = na0_1;
        a1_0 = na1_0; a1_1 = na1_1;
        a2_0 = na2_0; a2_1 = na2_1;
        a3_0 = na3_0; a3_1 = na3_1;
    }
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
}

static inline uint64_t heap_font_atlas_hash_band_strided(const uint8_t *src, uint32_t row_bytes,
                                                         uint64_t stride_bytes, uint32_t y0, uint32_t y1,
                                                         uint32_t phase, uint32_t step, uint32_t band_idx) {
#if defined(__aarch64__)
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 >= y1 || !step) return 0ull;
    uint32_t ph = phase % step;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    ((uint64_t)ph * 0xBF58476D1CE4E5B9ull) ^
                    ((uint64_t)step * 0x94D049BB133111EBull) ^
                    (uint64_t)row_bytes;
    uint64x2_t a0 = {0x9E3779B97F4A7C15ull ^ seed, 0x94D049BB133111EBull + seed};
    uint64x2_t a1 = {0xBF58476D1CE4E5B9ull + seed, 0xC2B2AE3D27D4EB4Full ^ seed};
    uint64x2_t a2 = {0xD6E8FEB86659FD93ull ^ seed, 0xA0761D6478BD642Full + seed};
    uint64x2_t a3 = {0xE7037ED1A0B428DBull + seed, 0x8EBC6AF09C88C6E3ull ^ seed};
    const uint64x2_t vstep = {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull};
    for (uint32_t y = y0 + ph; y < y1; y += step) {
        const uint8_t *p = src + (uint64_t)y * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64x2_t pos = {rseed, rseed ^ 0x94D049BB133111EBull};
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64x2_t v0 = vld1q_u64((const uint64_t *)(p + x + 0u));
            uint64x2_t v1 = vld1q_u64((const uint64_t *)(p + x + 16u));
            uint64x2_t v2 = vld1q_u64((const uint64_t *)(p + x + 32u));
            uint64x2_t v3 = vld1q_u64((const uint64_t *)(p + x + 48u));
            a0 = vaddq_u64(veorq_u64(a0, v0), pos);
            a1 = vaddq_u64(veorq_u64(a1, v1), pos);
            a2 = vaddq_u64(veorq_u64(a2, v2), pos);
            a3 = vaddq_u64(veorq_u64(a3, v3), pos);
            pos = vaddq_u64(pos, vstep);
        }
        if (x < row_bytes) {
            uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
            uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
            uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
            uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
            uint64_t pos_0 = vgetq_lane_u64(pos, 0), pos_1 = vgetq_lane_u64(pos, 1);
            while (x + 8u <= row_bytes) {
                uint64_t w = 0ull;
                __builtin_memcpy(&w, p + x, 8);
                a0_0 = (a0_0 ^ w) + pos_0;
                a1_0 = (a1_0 + w) ^ pos_1;
                pos_0 += 0x9E3779B97F4A7C15ull;
                x += 8u;
            }
            if (x < row_bytes) {
                uint64_t tail = 0ull;
                uint32_t sh = 0u;
                while (x < row_bytes) {
                    tail |= (uint64_t)p[x++] << sh;
                    sh += 8u;
                }
                a2_0 = (a2_0 ^ tail) + pos_0;
                a3_0 = (a3_0 + tail) ^ pos_1;
            }
            a0 = (uint64x2_t){a0_0, a0_1};
            a1 = (uint64x2_t){a1_0, a1_1};
            a2 = (uint64x2_t){a2_0, a2_1};
            a3 = (uint64x2_t){a3_0, a3_1};
            pos = (uint64x2_t){pos_0, pos_1};
        }
        uint64x2_t t0 = veorq_u64(a0, vshrq_n_u64(a0, 29));
        uint64x2_t na0 = vaddq_u64(vextq_u64(a1, a1, 1), pos);
        uint64x2_t na1 = vaddq_u64(a2, t0);
        uint64x2_t na2 = veorq_u64(vextq_u64(a3, a3, 1), vshlq_n_u64(t0, 13));
        uint64x2_t na3 = vaddq_u64(t0, na0);
        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
    }
    uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
    uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
    uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
    uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
#else
    return heap_font_atlas_hash_band_strided_scalar(src, row_bytes, stride_bytes, y0, y1, phase, step, band_idx);
#endif
}

static inline uint32_t heap_font_atlas_hash_bands_8row(const uint8_t *src, uint32_t row_bytes,
                                                       uint64_t stride_bytes, uint32_t height,
                                                       uint32_t phase,
                                                       uint64_t out_hashes[HEAP_FONT_ATLAS_BANDS]) {
    uint32_t nbands = heap_font_atlas_band_count(height);
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || !nbands || !out_hashes) return 0u;
    uint32_t ph = phase & 7u;
    for (uint32_t b = 0u; b < nbands; b++) {
        uint32_t y0 = 0u, y1 = 0u;
        heap_font_atlas_band_rows(b, nbands, height, &y0, &y1);
        out_hashes[b] = heap_font_atlas_hash_band_strided(src, row_bytes, stride_bytes, y0, y1, ph,
                                                          (uint32_t)HEAP_FONT_ATLAS_STRIDE_ROWS, b);
    }
    return nbands;
}

// Re-hashes all 8 row phases of a single band [y0, y1) from packed/strided buffer `band_src` whose row 0 corresponds
// to atlas row `buf_y0` (so hashing directly from the cached upload scratch buffer keeps hashes 100% locked to the
// exact bytes uploaded to the GPU even under concurrent game-CPU writes).
static inline void heap_font_atlas_hash_band_all_phases(const uint8_t *buf_src, uint32_t buf_y0,
                                                        uint32_t row_bytes, uint64_t stride_bytes,
                                                        uint32_t y0, uint32_t y1, uint32_t band_idx,
                                                        uint64_t out_phase_h[HEAP_FONT_ATLAS_STRIDE_ROWS]) {
    if (!buf_src || !out_phase_h || y0 < buf_y0 || y0 >= y1) return;
    // Pointer shifted back by buf_y0 rows is virtual-only; pass offset-adjusted row range directly instead of UB ptr sub.
    uint32_t rel_y0 = y0 - buf_y0;
    uint32_t rel_y1 = y1 - buf_y0;
    for (uint32_t ph = 0u; ph < (uint32_t)HEAP_FONT_ATLAS_STRIDE_ROWS; ph++) {
        // Map atlas row (y0 + ph) onto relative row (rel_y0 + ph), using the exact same row-y seed via a thin loop:
        // Since buf_y0 == y0 for per-band or span_y0 <= y0, keep phase seed identical by passing y0..y1 on virtual base
        // only when buf_y0 == 0, else hash using absolute y coordinates via direct pointer offset.
        const uint8_t *p0 = buf_src + (uint64_t)rel_y0 * stride_bytes;
        // Note: compute with exact same absolute row y as heap_font_atlas_hash_band_strided(atlas_base, ..., y0, y1, ph, 8, band_idx).
        uint32_t nrows = rel_y1 - rel_y0;
        if (buf_y0 == 0u) {
            out_phase_h[ph] = heap_font_atlas_hash_band_strided(buf_src, row_bytes, stride_bytes, y0, y1, ph,
                                                                (uint32_t)HEAP_FONT_ATLAS_STRIDE_ROWS, band_idx);
        } else {
            uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                            ((uint64_t)ph * 0xBF58476D1CE4E5B9ull) ^
                            ((uint64_t)HEAP_FONT_ATLAS_STRIDE_ROWS * 0x94D049BB133111EBull) ^
                            (uint64_t)row_bytes;
            uint64_t a0_0 = 0x9E3779B97F4A7C15ull ^ seed, a0_1 = 0x94D049BB133111EBull + seed;
            uint64_t a1_0 = 0xBF58476D1CE4E5B9ull + seed, a1_1 = 0xC2B2AE3D27D4EB4Full ^ seed;
            uint64_t a2_0 = 0xD6E8FEB86659FD93ull ^ seed, a2_1 = 0xA0761D6478BD642Full + seed;
            uint64_t a3_0 = 0xE7037ED1A0B428DBull + seed, a3_1 = 0x8EBC6AF09C88C6E3ull ^ seed;
            for (uint32_t dy = ph; dy < nrows; dy += (uint32_t)HEAP_FONT_ATLAS_STRIDE_ROWS) {
                uint32_t y = y0 + dy;
                const uint8_t *p = p0 + (uint64_t)dy * stride_bytes;
                uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
                uint64_t pos_0 = rseed, pos_1 = rseed ^ 0x94D049BB133111EBull;
                uint32_t x = 0u;
                for (; x + 64u <= row_bytes; x += 64u) {
                    uint64_t v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                    __builtin_memcpy(&v0_0, p + x + 0u, 8);
                    __builtin_memcpy(&v0_1, p + x + 8u, 8);
                    __builtin_memcpy(&v1_0, p + x + 16u, 8);
                    __builtin_memcpy(&v1_1, p + x + 24u, 8);
                    __builtin_memcpy(&v2_0, p + x + 32u, 8);
                    __builtin_memcpy(&v2_1, p + x + 40u, 8);
                    __builtin_memcpy(&v3_0, p + x + 48u, 8);
                    __builtin_memcpy(&v3_1, p + x + 56u, 8);
                    a0_0 = (a0_0 ^ v0_0) + pos_0; a0_1 = (a0_1 ^ v0_1) + pos_1;
                    a1_0 = (a1_0 ^ v1_0) + pos_0; a1_1 = (a1_1 ^ v1_1) + pos_1;
                    a2_0 = (a2_0 ^ v2_0) + pos_0; a2_1 = (a2_1 ^ v2_1) + pos_1;
                    a3_0 = (a3_0 ^ v3_0) + pos_0; a3_1 = (a3_1 ^ v3_1) + pos_1;
                    pos_0 += 0x9E3779B97F4A7C15ull;
                    pos_1 += 0xBF58476D1CE4E5B9ull;
                }
                while (x + 8u <= row_bytes) {
                    uint64_t w = 0ull;
                    __builtin_memcpy(&w, p + x, 8);
                    a0_0 = (a0_0 ^ w) + pos_0;
                    a1_0 = (a1_0 + w) ^ pos_1;
                    pos_0 += 0x9E3779B97F4A7C15ull;
                    x += 8u;
                }
                if (x < row_bytes) {
                    uint64_t tail = 0ull;
                    uint32_t sh = 0u;
                    while (x < row_bytes) {
                        tail |= (uint64_t)p[x++] << sh;
                        sh += 8u;
                    }
                    a2_0 = (a2_0 ^ tail) + pos_0;
                    a3_0 = (a3_0 + tail) ^ pos_1;
                }
                uint64_t t0_0 = a0_0 ^ (a0_0 >> 29), t0_1 = a0_1 ^ (a0_1 >> 29);
                uint64_t na0_0 = a1_1 + pos_0, na0_1 = a1_0 + pos_1;
                uint64_t na1_0 = a2_0 + t0_0, na1_1 = a2_1 + t0_1;
                uint64_t na2_0 = a3_1 ^ (t0_0 << 13), na2_1 = a3_0 ^ (t0_1 << 13);
                uint64_t na3_0 = t0_0 + na0_0, na3_1 = t0_1 + na0_1;
                a0_0 = na0_0; a0_1 = na0_1;
                a1_0 = na1_0; a1_1 = na1_1;
                a2_0 = na2_0; a2_1 = na2_1;
                a3_0 = na3_0; a3_1 = na3_1;
            }
            uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                         heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                         heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                         heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                         heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                         heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                         heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                         heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
            out_phase_h[ph] = heap_mix64(h ^ (uint64_t)band_idx);
        }
    }
}

// 100% ALL-ROW full-width band hash: hashes EVERY SINGLE ROW [y0, y1) across ALL horizontal columns [0, row_bytes)
// using 4x128-bit ARM64 NEON (64 B/iter) with bit-identical scalar fallback. Supports both full-atlas pointers
// (buf_y0 == 0) and slice/packet buffers whose row 0 corresponds to atlas row buf_y0 (buf_y0 <= y0), guaranteeing
// bit-exact hashes between live-atlas scans and snapshotted REQ_TEXFLUSH packet rehashes.
static inline uint64_t heap_font_atlas_hash_band_all_rows_scalar_ex(const uint8_t *buf_src, uint32_t buf_y0,
                                                                    uint32_t row_bytes, uint64_t stride_bytes,
                                                                    uint32_t y0, uint32_t y1, uint32_t band_idx) {
    if (!buf_src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 < buf_y0 || y0 >= y1) return 0ull;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    0x517CC1B727220A95ull ^ (uint64_t)row_bytes;
    uint64_t a0_0 = 0x9E3779B97F4A7C15ull ^ seed, a0_1 = 0x94D049BB133111EBull + seed;
    uint64_t a1_0 = 0xBF58476D1CE4E5B9ull + seed, a1_1 = 0xC2B2AE3D27D4EB4Full ^ seed;
    uint64_t a2_0 = 0xD6E8FEB86659FD93ull ^ seed, a2_1 = 0xA0761D6478BD642Full + seed;
    uint64_t a3_0 = 0xE7037ED1A0B428DBull + seed, a3_1 = 0x8EBC6AF09C88C6E3ull ^ seed;
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *p = buf_src + (uint64_t)(y - buf_y0) * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64_t pos_0 = rseed, pos_1 = rseed ^ 0x94D049BB133111EBull;
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64_t v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
            __builtin_memcpy(&v0_0, p + x + 0u, 8);
            __builtin_memcpy(&v0_1, p + x + 8u, 8);
            __builtin_memcpy(&v1_0, p + x + 16u, 8);
            __builtin_memcpy(&v1_1, p + x + 24u, 8);
            __builtin_memcpy(&v2_0, p + x + 32u, 8);
            __builtin_memcpy(&v2_1, p + x + 40u, 8);
            __builtin_memcpy(&v3_0, p + x + 48u, 8);
            __builtin_memcpy(&v3_1, p + x + 56u, 8);
            a0_0 = (a0_0 ^ v0_0) + pos_0; a0_1 = (a0_1 ^ v0_1) + pos_1;
            a1_0 = (a1_0 ^ v1_0) + pos_0; a1_1 = (a1_1 ^ v1_1) + pos_1;
            a2_0 = (a2_0 ^ v2_0) + pos_0; a2_1 = (a2_1 ^ v2_1) + pos_1;
            a3_0 = (a3_0 ^ v3_0) + pos_0; a3_1 = (a3_1 ^ v3_1) + pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            pos_1 += 0xBF58476D1CE4E5B9ull;
        }
        while (x + 8u <= row_bytes) {
            uint64_t w = 0ull;
            __builtin_memcpy(&w, p + x, 8);
            a0_0 = (a0_0 ^ w) + pos_0;
            a1_0 = (a1_0 + w) ^ pos_1;
            pos_0 += 0x9E3779B97F4A7C15ull;
            x += 8u;
        }
        if (x < row_bytes) {
            uint64_t tail = 0ull;
            uint32_t sh = 0u;
            while (x < row_bytes) {
                tail |= (uint64_t)p[x++] << sh;
                sh += 8u;
            }
            a2_0 = (a2_0 ^ tail) + pos_0;
            a3_0 = (a3_0 + tail) ^ pos_1;
        }
        uint64_t t0_0 = a0_0 ^ (a0_0 >> 29), t0_1 = a0_1 ^ (a0_1 >> 29);
        uint64_t na0_0 = a1_1 + pos_0, na0_1 = a1_0 + pos_1;
        uint64_t na1_0 = a2_0 + t0_0, na1_1 = a2_1 + t0_1;
        uint64_t na2_0 = a3_1 ^ (t0_0 << 13), na2_1 = a3_0 ^ (t0_1 << 13);
        uint64_t na3_0 = t0_0 + na0_0, na3_1 = t0_1 + na0_1;
        a0_0 = na0_0; a0_1 = na0_1;
        a1_0 = na1_0; a1_1 = na1_1;
        a2_0 = na2_0; a2_1 = na2_1;
        a3_0 = na3_0; a3_1 = na3_1;
    }
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
}

static inline uint64_t heap_font_atlas_hash_band_all_rows_ex(const uint8_t *buf_src, uint32_t buf_y0,
                                                             uint32_t row_bytes, uint64_t stride_bytes,
                                                             uint32_t y0, uint32_t y1, uint32_t band_idx) {
#if defined(__aarch64__)
    if (!buf_src || !row_bytes || stride_bytes < (uint64_t)row_bytes || y0 < buf_y0 || y0 >= y1) return 0ull;
    uint64_t seed = ((uint64_t)band_idx * 0x9E3779B97F4A7C15ull) ^
                    0x517CC1B727220A95ull ^ (uint64_t)row_bytes;
    uint64x2_t a0 = {0x9E3779B97F4A7C15ull ^ seed, 0x94D049BB133111EBull + seed};
    uint64x2_t a1 = {0xBF58476D1CE4E5B9ull + seed, 0xC2B2AE3D27D4EB4Full ^ seed};
    uint64x2_t a2 = {0xD6E8FEB86659FD93ull ^ seed, 0xA0761D6478BD642Full + seed};
    uint64x2_t a3 = {0xE7037ED1A0B428DBull + seed, 0x8EBC6AF09C88C6E3ull ^ seed};
    const uint64x2_t vstep = {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull};
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *p = buf_src + (uint64_t)(y - buf_y0) * stride_bytes;
        uint64_t rseed = ((uint64_t)y * 0x9E3779B97F4A7C15ull) ^ 0xBF58476D1CE4E5B9ull;
        uint64x2_t pos = {rseed, rseed ^ 0x94D049BB133111EBull};
        uint32_t x = 0u;
        for (; x + 64u <= row_bytes; x += 64u) {
            uint64x2_t v0 = vld1q_u64((const uint64_t *)(p + x + 0u));
            uint64x2_t v1 = vld1q_u64((const uint64_t *)(p + x + 16u));
            uint64x2_t v2 = vld1q_u64((const uint64_t *)(p + x + 32u));
            uint64x2_t v3 = vld1q_u64((const uint64_t *)(p + x + 48u));
            a0 = vaddq_u64(veorq_u64(a0, v0), pos);
            a1 = vaddq_u64(veorq_u64(a1, v1), pos);
            a2 = vaddq_u64(veorq_u64(a2, v2), pos);
            a3 = vaddq_u64(veorq_u64(a3, v3), pos);
            pos = vaddq_u64(pos, vstep);
        }
        if (x < row_bytes) {
            uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
            uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
            uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
            uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
            uint64_t pos_0 = vgetq_lane_u64(pos, 0), pos_1 = vgetq_lane_u64(pos, 1);
            while (x + 8u <= row_bytes) {
                uint64_t w = 0ull;
                __builtin_memcpy(&w, p + x, 8);
                a0_0 = (a0_0 ^ w) + pos_0;
                a1_0 = (a1_0 + w) ^ pos_1;
                pos_0 += 0x9E3779B97F4A7C15ull;
                x += 8u;
            }
            if (x < row_bytes) {
                uint64_t tail = 0ull;
                uint32_t sh = 0u;
                while (x < row_bytes) {
                    tail |= (uint64_t)p[x++] << sh;
                    sh += 8u;
                }
                a2_0 = (a2_0 ^ tail) + pos_0;
                a3_0 = (a3_0 + tail) ^ pos_1;
            }
            a0 = (uint64x2_t){a0_0, a0_1};
            a1 = (uint64x2_t){a1_0, a1_1};
            a2 = (uint64x2_t){a2_0, a2_1};
            a3 = (uint64x2_t){a3_0, a3_1};
            pos = (uint64x2_t){pos_0, pos_1};
        }
        uint64x2_t t0 = veorq_u64(a0, vshrq_n_u64(a0, 29));
        uint64x2_t na0 = vaddq_u64(vextq_u64(a1, a1, 1), pos);
        uint64x2_t na1 = vaddq_u64(a2, t0);
        uint64x2_t na2 = veorq_u64(vextq_u64(a3, a3, 1), vshlq_n_u64(t0, 13));
        uint64x2_t na3 = vaddq_u64(t0, na0);
        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
    }
    uint64_t a0_0 = vgetq_lane_u64(a0, 0), a0_1 = vgetq_lane_u64(a0, 1);
    uint64_t a1_0 = vgetq_lane_u64(a1, 0), a1_1 = vgetq_lane_u64(a1, 1);
    uint64_t a2_0 = vgetq_lane_u64(a2, 0), a2_1 = vgetq_lane_u64(a2, 1);
    uint64_t a3_0 = vgetq_lane_u64(a3, 0), a3_1 = vgetq_lane_u64(a3, 1);
    uint64_t h = heap_mix64(a0_0 ^ 0x9E3779B97F4A7C15ull) ^
                 heap_mix64(a0_1 + 0xBF58476D1CE4E5B9ull) ^
                 heap_mix64(a1_0 ^ 0x94D049BB133111EBull) ^
                 heap_mix64(a1_1 + 0xC2B2AE3D27D4EB4Full) ^
                 heap_mix64(a2_0 ^ 0xD6E8FEB86659FD93ull) ^
                 heap_mix64(a2_1 + 0xA0761D6478BD642Full) ^
                 heap_mix64(a3_0 ^ 0xE7037ED1A0B428DBull) ^
                 heap_mix64(a3_1 + 0x8EBC6AF09C88C6E3ull);
    return heap_mix64(h ^ (uint64_t)band_idx);
#else
    return heap_font_atlas_hash_band_all_rows_scalar_ex(buf_src, buf_y0, row_bytes, stride_bytes, y0, y1, band_idx);
#endif
}

static inline uint32_t heap_font_atlas_hash_bands_all_rows(const uint8_t *src, uint32_t row_bytes,
                                                           uint64_t stride_bytes, uint32_t height,
                                                           uint64_t out_hashes[HEAP_FONT_ATLAS_BANDS]) {
    uint32_t nbands = heap_font_atlas_band_count(height);
    if (!src || !row_bytes || stride_bytes < (uint64_t)row_bytes || !nbands || !out_hashes) return 0u;
    for (uint32_t b = 0u; b < nbands; b++) {
        uint32_t y0 = 0u, y1 = 0u;
        heap_font_atlas_band_rows(b, nbands, height, &y0, &y1);
        out_hashes[b] = heap_font_atlas_hash_band_all_rows_ex(src, 0u, row_bytes, stride_bytes, y0, y1, b);
    }
    return nbands;
}

// Maps an NVN FlushMappedRange byte range [flush_addr, flush_addr + flush_size) onto overlapping linear glyph
// atlas rows [out_y0, out_y0 + out_h). Returns false if disjoint or invalid.
static inline bool heap_font_atlas_flush_row_span(uint64_t tex_addr, uint64_t l0_offset, uint64_t stride,
                                                  uint32_t height, uint64_t flush_addr, uint64_t flush_size,
                                                  uint32_t *out_y0, uint32_t *out_h) {
    if (!tex_addr || !stride || !height || !flush_size) return false;
    uint64_t base = tex_addr + l0_offset;
    uint64_t span = (uint64_t)height * stride;
    if (UINT64_MAX - base < span) return false;
    uint64_t end = base + span;
    uint64_t fend = (UINT64_MAX - flush_addr < flush_size) ? UINT64_MAX : (flush_addr + flush_size);
    if (fend <= base || flush_addr >= end) return false;
    uint64_t lo = flush_addr > base ? flush_addr - base : 0ull;
    uint64_t hi = fend < end ? fend - base : span;
    uint32_t y0 = (uint32_t)(lo / stride);
    uint32_t y1 = (uint32_t)((hi + stride - 1ull) / stride);
    if (y1 > height) y1 = height;
    if (y0 >= y1) return false;
    if (out_y0) *out_y0 = y0;
    if (out_h) *out_h = y1 - y0;
    return true;
}

static inline bool heap_font_atlas_need_odd_check(bool texels_dirty, bool page_written,
                                                  uint64_t now_frame, uint64_t last_odd_frame) {
    if (texels_dirty || page_written) return true;
    if (!last_odd_frame || now_frame < last_odd_frame) return true;
    return (now_frame - last_odd_frame) >= (uint64_t)HEAP_FONT_ATLAS_ODD_CHECK_FRAMES;
}

static inline uint64_t heap_font_atlas_stride_sample(const uint8_t *mem, uint64_t total) {
    if (!mem || !total) return 0ull;
    uint64_t h1 = 0x9E3779B97F4A7C15ull ^ total;
    uint64_t h2 = 0xC2B2AE3D27D4EB4Full ^ (total * 0x100000001B3ull);
    if (total < (uint64_t)HEAP_FONT_ATLAS_SAMPLE_PAGE) {
        uint64_t off = 0;
        while (off + 8ull <= total) {
            uint64_t w = 0;
            __builtin_memcpy(&w, mem + off, 8);
            h1 = (h1 ^ w) * 0x100000001B3ull;
            h2 = (h2 + w) * 0xFF51AFD7ED558CCDull;
            off += 8ull;
        }
        while (off < total) {
            uint64_t b = mem[off++];
            h1 = (h1 ^ b) * 0x100000001B3ull;
        }
        return (h1 ^ (h1 >> 29)) ^ (h2 ^ (h2 >> 33));
    }
    uint64_t npages = total / (uint64_t)HEAP_FONT_ATLAS_SAMPLE_PAGE;
    for (uint64_t p = 0; p < npages; p++) {
        // Staggered 64-byte column offset sweeps across all 32 horizontal 64-px stripes of a 2048-wide linear atlas
        // (and all 64 cache-line positions within 4 KB pages) while touching exactly 1 cache line per 4 KB page.
        uint64_t col = (p * (uint64_t)HEAP_FONT_ATLAS_SAMPLE_CHUNK) & ((uint64_t)HEAP_FONT_ATLAS_SAMPLE_PAGE - 1ull);
        const uint8_t *q = mem + p * (uint64_t)HEAP_FONT_ATLAS_SAMPLE_PAGE + col;
        uint64_t w0, w1, w2, w3, w4, w5, w6, w7;
        __builtin_memcpy(&w0, q + 0, 8);
        __builtin_memcpy(&w1, q + 8, 8);
        __builtin_memcpy(&w2, q + 16, 8);
        __builtin_memcpy(&w3, q + 24, 8);
        __builtin_memcpy(&w4, q + 32, 8);
        __builtin_memcpy(&w5, q + 40, 8);
        __builtin_memcpy(&w6, q + 48, 8);
        __builtin_memcpy(&w7, q + 56, 8);
        h1 = (h1 ^ (w0 + w1 * 0x9E3779B97F4A7C15ull)) * 0x100000001B3ull ^ (w2 ^ w3);
        h2 = (h2 + (w4 ^ (w5 * 0xC2B2AE3D27D4EB4Full))) * 0xFF51AFD7ED558CCDull ^ (w6 + w7);
    }
    // Always include tail bytes when total is not a multiple of 4 KB.
    uint64_t tail_off = npages * (uint64_t)HEAP_FONT_ATLAS_SAMPLE_PAGE;
    while (tail_off + 8ull <= total) {
        uint64_t w = 0;
        __builtin_memcpy(&w, mem + tail_off, 8);
        h1 = (h1 ^ w) * 0x100000001B3ull;
        tail_off += 8ull;
    }
    while (tail_off < total) {
        h2 = (h2 ^ mem[tail_off++]) * 0xFF51AFD7ED558CCDull;
    }
    h1 ^= h1 >> 29;
    h2 ^= h2 >> 33;
    return h1 ^ h2;
}

static inline bool heap_font_atlas_need_full_check(bool texels_dirty, bool page_written, bool sample_changed,
                                                   uint64_t now_frame, uint64_t last_full_frame) {
    if (texels_dirty || page_written || sample_changed) return true;
    if (!last_full_frame || now_frame < last_full_frame) return true;
    return (now_frame - last_full_frame) >= (uint64_t)HEAP_FONT_ATLAS_SAFETY_FRAMES;
}

// 7. Cross-submission same-frame descriptor-set cache validity: keeps VkDescriptorSets reusable across mid-frame
//    submits of the same frame until the owning Sub slot resets its VkDescriptorPools or a view/chunk is destroyed.
static inline bool heap_ds_cache_entry_valid(uint64_t entry_frame, uint64_t cur_frame,
                                             uint64_t entry_pool_gen, uint64_t cur_pool_gen,
                                             uint32_t entry_inval_gen, uint32_t cur_inval_gen) {
    return entry_frame != 0 && entry_pool_gen != 0 &&
           entry_frame == cur_frame && entry_pool_gen == cur_pool_gen && entry_inval_gen == cur_inval_gen;
}

// 7b. p17 low-ms: cross-submit StageSnap / fii / cb0 / rscale validity within the same frame when ubo_frame_dedup
//     pins transient ring chunks for the whole frame and the owning VkDescriptorPool generation matches.
static inline bool heap_stage_snap_seq_valid(bool fdedup, bool ui2d_gmem_snap,
                                             uint64_t snap_seq, uint64_t cur_seq,
                                             uint64_t snap_frame, uint64_t cur_frame,
                                             uint64_t snap_pool_gen, uint64_t cur_pool_gen,
                                             uint32_t snap_inval, uint32_t cur_inval) {
    if (snap_frame != cur_frame || snap_inval != cur_inval) return false;
    if (snap_seq == cur_seq) return true;
    if (!fdedup || ui2d_gmem_snap) return false;
    return heap_ds_cache_entry_valid(snap_frame, cur_frame, snap_pool_gen, cur_pool_gen, snap_inval, cur_inval);
}

// 8. Per-stage dirty UBO / texture / binding mask tracker for stage_set_fast(): consecutive draws on the same
//    program that only update 1 UBO slot (e.g. object transform in cb3) reuse all clean StageVal descriptors.
enum {
    HEAP_STAGE_DIRTY_CB0_BIT = 1u << 18,
    HEAP_STAGE_DIRTY_CB1_BIT = 1u << 19,
    HEAP_STAGE_DIRTY_UBO_ALL = (1u << 20) - 1u,
};

typedef struct {
    uint32_t ubo_mask[2];
    bool tex_dirty[2];
    bool all_dirty[2];
} HeapStageDirty;

static inline void heap_stage_dirty_mark_all(HeapStageDirty *d) {
    if (!d) return;
    for (int s = 0; s < 2; s++) {
        d->ubo_mask[s] = (uint32_t)HEAP_STAGE_DIRTY_UBO_ALL;
        d->tex_dirty[s] = true;
        d->all_dirty[s] = true;
    }
}

static inline void heap_stage_dirty_mark_stage(HeapStageDirty *d, int stage) {
    if (!d || (unsigned)stage >= 2u) return;
    d->ubo_mask[stage] = (uint32_t)HEAP_STAGE_DIRTY_UBO_ALL;
    d->tex_dirty[stage] = true;
    d->all_dirty[stage] = true;
}

static inline void heap_stage_dirty_bind_ubos(HeapStageDirty *d, int stage, uint32_t first, uint32_t count) {
    if (!d || (unsigned)stage >= 2u || !count || first >= 18u) return;
    uint32_t n = count < (18u - first) ? count : (18u - first);
    uint32_t bits = n == 32u ? ~0u : (((1u << n) - 1u) << first);
    d->ubo_mask[stage] |= bits;
}

static inline void heap_stage_dirty_bind_sbufs(HeapStageDirty *d, int stage) {
    if (!d || (unsigned)stage >= 2u) return;
    d->ubo_mask[stage] |= (uint32_t)HEAP_STAGE_DIRTY_CB0_BIT;
    d->all_dirty[stage] = true;
}

static inline void heap_stage_dirty_bind_tex(HeapStageDirty *d, int stage) {
    if (!d || (unsigned)stage >= 2u) return;
    d->tex_dirty[stage] = true;
}

static inline void heap_stage_dirty_update_ubo_range(HeapStageDirty *d, int stage,
                                                     const uint64_t *addrs, const uint64_t *sizes,
                                                     uint32_t nslots, uint64_t lo, uint64_t hi) {
    if (!d || (unsigned)stage >= 2u || !addrs || !sizes || hi <= lo) return;
    uint32_t lim = nslots < 18u ? nslots : 18u;
    for (uint32_t i = 0; i < lim; i++) {
        if (addrs[i] && sizes[i] && heap_ubo_range_overlaps(addrs[i], sizes[i], lo, hi))
            d->ubo_mask[stage] |= (1u << i);
    }
}

static inline void heap_stage_dirty_apply_bindless(HeapStageDirty *d, int stage, uint32_t bindless_cbuf_mask) {
    if (!d || (unsigned)stage >= 2u) return;
    if (d->ubo_mask[stage] & bindless_cbuf_mask) d->tex_dirty[stage] = true;
}

static inline void heap_stage_dirty_clear(HeapStageDirty *d, int stage) {
    if (!d || (unsigned)stage >= 2u) return;
    d->ubo_mask[stage] = 0u;
    d->tex_dirty[stage] = false;
    d->all_dirty[stage] = false;
}

// 9. Coalescing-aware chunk/split cadence (p13):
//    - Measures active submission recording age (since s->main_begun flipped true) instead of wall time since the
//      previous vkQueueSubmit2, eliminating bogus first-pass / draw-#32 chunk & split flushes caused by inter-frame
//      and inter-list render-thread idle wait (~15-22 ms at 30 fps).
//    - 11 ms pass-boundary chunk / 16 ms mid-pass split with work floors (64 ops for chunk, 256 draws & >=10 ms
//      in the current pass for mid-pass GMEM split) cuts 245-267 flushes/2s sharply while keeping Adreno 730 fed
//      above KGSL idle-downclock gaps.
enum {
    HEAP_VK_COALESCE_CHUNK_US = 16000L,
    HEAP_VK_COALESCE_SPLIT_US = 22000L,
    HEAP_VK_SPLIT_MIN_PASS_US = 12000L,
    HEAP_VK_CHUNK_MIN_OPS = 128u,
    HEAP_VK_SPLIT_MIN_PASS_DRAWS = 256u,
};

static inline long heap_vk_coalesce_chunk_us(bool is_qualcomm, bool low_ram, bool placed_tight_ram,
                                             bool coalesce_on, const char *env_us) {
    if (env_us && *env_us) return atol(env_us);
    if (is_qualcomm) return 0L;
    if (coalesce_on && (low_ram || placed_tight_ram)) return (long)HEAP_VK_COALESCE_CHUNK_US;
    return heap_vk_chunk_us(is_qualcomm, low_ram, placed_tight_ram, NULL);
}

static inline long heap_vk_coalesce_split_us(bool is_qualcomm, bool low_ram, bool placed_tight_ram,
                                             bool coalesce_on, const char *env_us) {
    if (env_us && *env_us) return atol(env_us);
    if (is_qualcomm) return 0L;
    if (coalesce_on && (low_ram || placed_tight_ram)) return (long)HEAP_VK_COALESCE_SPLIT_US;
    return heap_vk_split_us(is_qualcomm, low_ram, placed_tight_ram, NULL);
}

// Pass-boundary VK_FLUSH_CHUNK gate based on active submission work age (sub_start_ns) and minimum work floor.
// Allows flushing even below HEAP_VK_CHUNK_MIN_OPS once elapsed >= 2x chunk_us so heavy copy/compute lists never stall.
static inline bool heap_vk_should_chunk_flush(bool main_begun, uint64_t sub_start_ns, uint64_t now_ns,
                                              long chunk_us, uint32_t sub_ops) {
    if (!main_begun || !sub_start_ns || chunk_us <= 0 || now_ns <= sub_start_ns) return false;
    uint64_t elapsed_ns = now_ns - sub_start_ns;
    uint64_t thresh_ns = (uint64_t)chunk_us * 1000ull;
    if (elapsed_ns <= thresh_ns) return false;
    if (sub_ops < (uint32_t)HEAP_VK_CHUNK_MIN_OPS && elapsed_ns < thresh_ns * 2ull) return false;
    return true;
}

// Mid-pass VK_FLUSH_SPLIT gate: requires active pass + main_begun + >=256 draws in THIS pass + both active submission
// age > split_us AND current-pass duration >= min(10 ms, split_us), avoiding Adreno GMEM store+reload splits on
// short passes or right after waking from idle.
static inline bool heap_vk_should_split_pass(bool in_pass, bool main_begun, uint64_t sub_start_ns,
                                             uint64_t pass_start_ns, uint64_t now_ns,
                                             long split_us, uint32_t pass_draws) {
    if (!in_pass || !main_begun || !sub_start_ns || !pass_start_ns || split_us <= 0) return false;
    if (pass_draws < (uint32_t)HEAP_VK_SPLIT_MIN_PASS_DRAWS) return false;
    if (now_ns <= sub_start_ns || now_ns <= pass_start_ns) return false;
    uint64_t sub_elapsed_ns = now_ns - sub_start_ns;
    uint64_t pass_elapsed_ns = now_ns - pass_start_ns;
    uint64_t split_ns = (uint64_t)split_us * 1000ull;
    uint64_t min_pass_ns = (uint64_t)HEAP_VK_SPLIT_MIN_PASS_US * 1000ull;
    if (min_pass_ns > split_ns) min_pass_ns = split_ns;
    return sub_elapsed_ns > split_ns && pass_elapsed_ns >= min_pass_ns;
}

// End-of-list coalescing gate in vk_execute_now(): keeps coalescing while !main_begun or active work age hasn't
// crossed the chunk flush threshold.
static inline bool heap_vk_should_coalesce_list(bool main_begun, uint64_t sub_start_ns, uint64_t now_ns,
                                                long coal_us, uint32_t sub_ops) {
    if (!main_begun || !sub_start_ns || coal_us <= 0 || now_ns <= sub_start_ns) return true;
    return !heap_vk_should_chunk_flush(main_begun, sub_start_ns, now_ns, coal_us, sub_ops);
}

// 9b. Sync-lag protection for dynamic HEAP_BASE UI/2D vertex/index buffers & read-only storage buffers:
//     During synclag, nvnSyncWait returns 1 frame early before the GPU finishes Frame N. Direct HEAP_BASE VB/IB
//     or SSBO/LDG binding on UI/2D draws lets Frame N+1 overwrite nn::ui2d / nn::font character quad UVs,
//     positions, and glyph buffers while Frame N is still on the GPU (causing scrambled/missing text on
//     broken-shield / Flurry Rush / fruit pickup banners).
//     - Tier 2 (HEAP_SYNCLAG_UI_FULL, up to 4 MB reach): ALL single-RT RS_OUT / DISPLAY / presented targets
//       (including depth-tested UI, 1920x1080 0x3F/0x25/0x38, and half-res 960x540/480x270 text-shadow passes)
//       AND all single-mip 2D RS_NONE offscreen layout/text targets (even with depth test enabled).
//     - Tier 1 (HEAP_SYNCLAG_UI_DEPTHLESS_SCENE, up to 512 KB reach): depthless single-RT RS_SCENE 2D draws
//       (catches 16:9 offscreen UI captures like 1280x720/640x360 plus fullscreen quads).
//     - Tier 0 (HEAP_SYNCLAG_UI_NONE): 3D world G-buffer, shadow maps, and depth-tested RS_SCENE geometry stay
//       100% direct so transient ring traffic stays minimal with zero 3D regression.
enum {
    HEAP_SYNCLAG_UI_NONE = 0,
    HEAP_SYNCLAG_UI_DEPTHLESS_SCENE = 1,
    HEAP_SYNCLAG_UI_FULL = 2,
    HEAP_VB_SYNCLAG_UI2D_MAX_BYTES = 4u << 20,
    HEAP_VB_SYNCLAG_SCENE2D_MAX_BYTES = 512u << 10,
    HEAP_VB_SYNCLAG_SMALL_MAX_BYTES = 64u << 10,
    HEAP_VB_SYNCLAG_RING_SNAP_MAX_BYTES = 2u << 20,
    HEAP_GMEM_SHADOW_SEGS = 8u,
    HEAP_GMEM_SHADOW_SEG_BYTES = 1u << 20,
    HEAP_GMEM_SHADOW_MAX_BYTES = 8u << 20,
    HEAP_GMEM_SHADOW_MIN_BYTES = 4u << 20,
    HEAP_GMEM_SHADOW_PRE_MARGIN = 256u,
    HEAP_GMEM_SHADOW_TAIL_PAD = 16u,
    HEAP_GMEM_SHADOW_MAX_COPY = (1u << 20) - 512u,
};

static inline uint8_t heap_synclag_vb_ui2d_tier(uint32_t ncolor, uint8_t target, uint32_t flags,
                                                uint32_t depth, uint32_t layers, uint32_t levels,
                                                uint32_t samples, uint8_t rs_group, bool presented,
                                                bool has_depth, bool depth_test_on) {
    if (ncolor != 1u || target != 1u || depth > 1u || layers > 1u || samples > 1u)
        return HEAP_SYNCLAG_UI_NONE;
    if (rs_group == 2u || (flags & 1u) != 0u || presented)
        return HEAP_SYNCLAG_UI_FULL;
    if (rs_group == 0u && levels <= 1u)
        return HEAP_SYNCLAG_UI_FULL;
    if (rs_group == 1u && (!has_depth || !depth_test_on))
        return HEAP_SYNCLAG_UI_DEPTHLESS_SCENE;
    return HEAP_SYNCLAG_UI_NONE;
}

static inline bool heap_vb_direct_allow_synclag_ex(bool sync_lag, uint8_t ui_tier, uint64_t addr,
                                                   uint64_t heap_base, uint64_t heap_size,
                                                   uint64_t bound_size, uint64_t draw_reach) {
    (void)bound_size;
    if (!sync_lag || ui_tier == HEAP_SYNCLAG_UI_NONE || !heap_size || addr < heap_base) return true;
    uint64_t off = addr - heap_base;
    if (off >= heap_size) return true;
    uint64_t max_bytes = (ui_tier >= HEAP_SYNCLAG_UI_FULL)
                             ? (uint64_t)HEAP_VB_SYNCLAG_UI2D_MAX_BYTES
                             : (uint64_t)HEAP_VB_SYNCLAG_SCENE2D_MAX_BYTES;
    if (draw_reach > 0ull && draw_reach <= max_bytes)
        return false;
    return true;
}

static inline bool heap_vb_direct_allow_synclag(bool sync_lag, bool is_ui_2d, uint64_t addr,
                                                uint64_t heap_base, uint64_t heap_size,
                                                uint64_t bound_size, uint64_t draw_reach) {
    return heap_vb_direct_allow_synclag_ex(sync_lag, is_ui_2d ? HEAP_SYNCLAG_UI_FULL : HEAP_SYNCLAG_UI_NONE,
                                           addr, heap_base, heap_size, bound_size, draw_reach);
}

// Tail shadow ring placed inside gmem_buf immediately above guest HEAP_BASE+gmem_size (placed-heap BDA mode):
// provides submission-fenced GPU-readable copies of dynamic UI/2D read-only storage buffers (cb0 sbuf pointers)
// with zero shader/.smeta/pipeline changes and zero out-of-bounds BDA page-fault risk.
static inline uint64_t heap_gmem_shadow_size_bytes(uint64_t heap_size, uint64_t heap_max,
                                                   uint64_t align, bool eligible) {
    if (!eligible || !heap_size || heap_size >= heap_max) return 0ull;
    if (align < 65536ull) align = 65536ull;
    uint64_t avail = heap_max - heap_size;
    uint64_t want = (uint64_t)HEAP_GMEM_SHADOW_MAX_BYTES;
    if (avail < want) want = (uint64_t)HEAP_GMEM_SHADOW_MIN_BYTES;
    if (avail < want) return 0ull;
    uint64_t rounded = (want / align) * align;
    return rounded >= (uint64_t)HEAP_GMEM_SHADOW_MIN_BYTES ? rounded : 0ull;
}

static inline bool heap_gmem_shadow_sbuf_eligible(bool sync_lag, uint8_t ui_tier, bool uses_gmem,
                                                  bool uses_gmem_store, uint64_t shadow_size,
                                                  uint64_t addr, uint64_t size,
                                                  uint64_t heap_base, uint64_t heap_size) {
    if (!sync_lag || ui_tier == HEAP_SYNCLAG_UI_NONE || !uses_gmem || uses_gmem_store) return false;
    if (!shadow_size || !heap_size || !size || size > (uint64_t)HEAP_GMEM_SHADOW_MAX_COPY) return false;
    if (addr < heap_base) return false;
    uint64_t off = addr - heap_base;
    if (off >= heap_size || size > heap_size - off) return false;
    return true;
}

// One-frame OFF->ON transition guard for synclag: Frame N translated while g_sync_lag_live was false (allowing
// direct UBOs/VBs/sbufs), so wait for Frame N's GPU once before overlapping Frame N+1+ with synclag active.
static inline bool heap_synclag_wait_should_lag(bool next_lag_live, bool was_lag_live,
                                                bool flush, bool whole) {
    return next_lag_live && was_lag_live && !flush && !whole;
}

// 9c. Async present-tail translation sync (LARECOMP_ASYNC_PRESENT_SYNC, default 0 in p11) & UI font capture gating:
//     - Default 0 keeps full async parallelism active (p10 logs confirmed ASYNC_PRESENT_SYNC=0 cuts game_wait
//       from 1,014-1,696 ms to 150-455 ms and restores 27.9-30.1 fps on 250k-316k draws; =1 remains opt-in).
//     - UI font-atlas capture runs ONLY on UI-targeted lists (HEAP_UI_RT_OUT or HEAP_UI_RT_OFFSCREEN_LDR, or a
//       continuation list that draws before its first CMD_SET_RENDER_TARGETS while prev_rt_ui is active), and
//       resets prev_rt_ui at present so Frame N's UI target never triggers a premature capture on Frame N+1's
//       first 3D pass. Allows up to HEAP_FONT_CAPTURE_MAX_PER_FRAME UI lists per frame so offscreen UI layout
//       caches and secondary HUD/banner lists never miss freshly rasterized glyphs.
enum {
    HEAP_FONT_CAPTURE_MAX_PER_FRAME = 4u,
};

static inline bool heap_async_present_sync_env_on(const char *env_val) {
    if (!env_val || !*env_val) return false;
    return atoi(env_val) != 0;
}

static inline bool heap_font_capture_per_frame_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_font_capture_should_run(bool no_copy, bool has_draw, bool has_ui_rt,
                                                bool draw_before_rt, bool prev_rt_ui,
                                                bool cap_per_frame, uint64_t fgen,
                                                uint64_t cap_gen, uint32_t cap_count) {
    if (!no_copy && !has_draw) return false;
    bool ui_target = no_copy || has_ui_rt || (prev_rt_ui && draw_before_rt);
    if (!ui_target) return false;
    if (!cap_per_frame) return true;
    if (cap_gen != fgen) return true;
    return cap_count < (uint32_t)HEAP_FONT_CAPTURE_MAX_PER_FRAME;
}

// Diagnostic synclag override (LARECOMP_SYNCLAG takes precedence over legacy LARECOMP_SYNC_LAG; unset -> -1 = use setting):
static inline int heap_synclag_env_override(const char *synclag_env, const char *sync_lag_env) {
    if (synclag_env && *synclag_env) return atoi(synclag_env);
    if (sync_lag_env && *sync_lag_env) return atoi(sync_lag_env);
    return -1;
}

// Strict LDR UI/2D target classification (used for synclag UI VB/IB ring copy & UI/RS_OUT font-capture trigger):
enum {
    HEAP_UI_RT_NONE = 0,
    HEAP_UI_RT_OUT = 1,            // Full-res LDR RS_OUT / DISPLAY / presented target (>= 1280x720)
    HEAP_UI_RT_OFFSCREEN_LDR = 2,  // Offscreen single-mip single-layer 2D LDR RS_NONE UI layout target
};

// True only for 8-bit LDR UNORM/SRGB color formats used by UI/HUD/swapchain/text layout targets.
// Explicitly rejects HDR/float formats (0x3F B10G11R11_UFLOAT, 0x29 RGBA16F, R16F/R32F, depth, BC/ASTC).
static inline bool heap_tex_is_ldr_ui_format(uint32_t nvn_fmt) {
    return nvn_fmt == 0x25u || nvn_fmt == 0x38u || nvn_fmt == 0x37u || nvn_fmt == 0x19u ||
           nvn_fmt == 0x01u || nvn_fmt == 0x0Du;
}

static inline uint8_t heap_async_ui_rt_kind(uint32_t ncolor, uint8_t target, uint32_t nvn_fmt, uint32_t flags,
                                            uint32_t width, uint32_t height, uint32_t depth, uint32_t layers,
                                            uint32_t levels, uint32_t samples, uint8_t rs_group, bool presented) {
    if (ncolor != 1u || target != 1u || depth > 1u || layers > 1u || samples > 1u) return HEAP_UI_RT_NONE;
    if (!heap_tex_is_ldr_ui_format(nvn_fmt)) return HEAP_UI_RT_NONE;
    if (rs_group == 1u) return HEAP_UI_RT_NONE;  // RS_SCENE (3D world / post-process)
    bool is_display_out = ((flags & 1u) != 0u) || presented || (rs_group == 2u && width >= 1280u && height >= 720u);
    if (is_display_out) return HEAP_UI_RT_OUT;
    if (rs_group == 0u && levels <= 1u && width >= 32u && height >= 16u) return HEAP_UI_RT_OFFSCREEN_LDR;
    return HEAP_UI_RT_NONE;
}

// 9c2. Pipeline eviction active-floor & mid-session evicted-rebuild sync policy:
//      - Non-OOM pruning NEVER runs pass 4 (age == 0), protecting all pipelines used within the last 15 s
//        even during burst-LRU drains (prevents evicting Link/world pipelines drawn frames ago).
//      - OOM pruning keeps a 32-submission guard on pass 4 (up from 4) to protect active frames first.
//      - Any previously-compiled pipeline destroyed by pipe_evict() (or belonging to a prog_evict()-freed program)
//        already has its binary warm in VkPipelineCache (g_vk.pcache) and rebuilds synchronously (~0.2 ms)
//        instead of queueing async and skipping draws (eliminates mid-session Link disappearing).
enum {
    HEAP_PIPE_EVICT_NON_OOM_PASSES = 4,
    HEAP_PIPE_EVICT_OOM_PASSES = 5,
    HEAP_PIPE_EVICT_OOM_SEQ_GUARD = 32,
};

static inline int heap_pipe_evict_pass_count(bool oom) {
    return oom ? HEAP_PIPE_EVICT_OOM_PASSES : HEAP_PIPE_EVICT_NON_OOM_PASSES;
}

static inline uint32_t heap_pipe_evict_pass_age_s(int pass) {
    static const uint32_t ages[5] = {180u, 60u, 30u, 15u, 0u};
    if (pass < 0) return ages[0];
    if (pass >= 5) return 0u;
    return ages[pass];
}

static inline bool heap_pipe_should_rebuild_sync(bool was_evicted, bool is_stuck) {
    return was_evicted && !is_stuck;
}

// 9d. Smooth periodic & dynamic full-hash pacing on tight placed-heap RAM:
//     - Page-write-tracked textures (ALIAS_BASE, ch == 0) skip redundant periodic full hashes on placed_tight_ram
//       just like low_ram (explicit LARECOMP_TEX_PERIODIC=1 overrides).
//     - Untracked textures (HEAP_BASE) pace periodic full hashes at 1 MB/frame every 300 frames (instead of
//       4 MB/frame every 120 frames) and allow at most one >budget huge-texture periodic hash every 8 frames.
//     - Untracked b->dynamic textures >= 256 KB enter progressive calm sampling after 4 consecutive unchanged
//       full hashes (16 for non-font linear textures), scaling full-check intervals 4 -> 12/16 -> 30/45 -> 60/120/180
//       frames while still running O(1) sample verification every frame and immediately bypassing on WriteTexels /
//       FlushTexels / page-write dirty marks. Eliminates 1 GB/2s wasted unchanged full-hash storms.
enum {
    HEAP_TEX_DYN_CALM_MIN_BYTES = 256u << 10,
    HEAP_TEX_DYN_CALM_RUN = 4u,
    HEAP_TEX_HUGE_CALM_RUN = 2u,
    HEAP_TEX_DYN_CALM_LIN_RUN = 16u,
    HEAP_TEX_SNAP_SLOTS = 16u,
    HEAP_TEX_SNAP_MAX_BYTES = 256u << 10,
};

static inline bool heap_tex_periodic_enabled(bool low_ram, bool placed_tight_ram, const char *env_val) {
    if (env_val && *env_val) return atoi(env_val) != 0;
    return !low_ram && !placed_tight_ram;
}

static inline uint64_t heap_tex_periodic_budget_bytes(bool placed_tight_ram) {
    return placed_tight_ram ? (1ull << 20) : (4ull << 20);
}

static inline uint64_t heap_tex_periodic_interval_frames(bool placed_tight_ram) {
    return placed_tight_ram ? 300ull : 120ull;
}

static inline bool heap_tex_periodic_due(bool font_atlas, uint64_t frame, uint64_t full_frame,
                                         uint64_t total, uint64_t avail_budget, uint64_t frame_cap,
                                         uint64_t last_huge_frame, bool placed_tight_ram,
                                         bool *out_used_huge) {
    if (out_used_huge) *out_used_huge = false;
    if (font_atlas) return false;
    uint64_t interval = heap_tex_periodic_interval_frames(placed_tight_ram);
    if (frame < full_frame || frame - full_frame < interval) return false;
    if (avail_budget >= total) return true;
    if (avail_budget == frame_cap && total > frame_cap) {
        if (!placed_tight_ram || !last_huge_frame || frame < last_huge_frame || frame - last_huge_frame >= 8ull) {
            if (out_used_huge) *out_used_huge = true;
            return true;
        }
    }
    return false;
}

// Progressive calm stride (in frames) for an untracked dynamic texture >= 256 KB.
// Returns 1 when calm should NOT skip (too small, too recently changed, or dyn_every <= 1).
// Huge >= 8 MB textures (e.g. 5120x5120 17.4 MB terrain/world atlases) calm after 2 unchanged checks and scale
// up to 300 frames (~10 s on placed_tight_ram) while still running O(1) sample verification every frame and
// bypassing immediately on WriteTexels / FlushTexels / page-write dirty marks.
static inline uint64_t heap_tex_dyn_calm_stride(uint64_t total, uint32_t same_run, uint32_t dyn_every,
                                                bool is_lin_dyn, bool calm_linear, bool has_huge_bands,
                                                bool placed_tight_ram) {
    (void)has_huge_bands;
    if (dyn_every <= 1u || total < (uint64_t)HEAP_TEX_DYN_CALM_MIN_BYTES) return 1ull;
    if (is_lin_dyn && !calm_linear) {
        if (same_run < (uint32_t)HEAP_TEX_DYN_CALM_LIN_RUN) return 1ull;
        uint64_t s = (uint64_t)dyn_every * 2ull;
        if (same_run >= 32u) s = (uint64_t)dyn_every * 4ull;
        return s > 16ull ? 16ull : s;
    }
    bool huge = total >= (uint64_t)HEAP_TEX_HUGE_PARTIAL_MIN_BYTES;
    if (huge) {
        if (same_run < (uint32_t)HEAP_TEX_HUGE_CALM_RUN) return 1ull;
        if (same_run < 4u) return 12ull;
        if (same_run < 8u) return 30ull;
        if (same_run < 16u) return placed_tight_ram ? 90ull : 60ull;
        return placed_tight_ram ? 300ull : 180ull;
    }
    if (same_run < (uint32_t)HEAP_TEX_DYN_CALM_RUN) return 1ull;
    if (same_run < 8u) return (uint64_t)dyn_every;
    if (same_run < 16u) return (uint64_t)dyn_every * (placed_tight_ram ? 4ull : 3ull);
    if (same_run < 32u) return placed_tight_ram ? 45ull : 30ull;
    return placed_tight_ram ? 120ull : 60ull;
}

// Budget gate for settled calm dynamic textures (same_run >= 8 for >= 8 MB huge textures, >= 16 otherwise)
// so multiple huge calm textures never pile up and spike a single frame when their calm_stride ticks align.
static inline bool heap_tex_calm_budget_allow(uint32_t same_run, uint64_t frame, uint64_t total,
                                              uint64_t avail_budget, uint64_t frame_cap,
                                              uint64_t last_huge_frame, bool placed_tight_ram,
                                              bool *out_used_huge) {
    if (out_used_huge) *out_used_huge = false;
    uint32_t min_run = total >= (uint64_t)HEAP_TEX_HUGE_PARTIAL_MIN_BYTES ? 8u : 16u;
    if (same_run < min_run) return true;
    if (avail_budget >= total) return true;
    if (avail_budget == frame_cap && total > frame_cap) {
        if (!placed_tight_ram || !last_huge_frame || frame < last_huge_frame || frame - last_huge_frame >= 8ull) {
            if (out_used_huge) *out_used_huge = true;
            return true;
        }
    }
    return false;
}

// 9e. 64-entry L1 direct-mapped cache for immutable k==1 shader compiler constant banks:
//     Covers BOTH direct placed-heap banks (HEAP_BASE) AND copied alias banks (ALIAS_BASE, GC_CONST) so
//     ALIAS_BASE k==1 shaders (~30k-100k binds/2s) hit in O(1) without calling ubo_direct() or probing gcopy[8192].
enum { HEAP_K1_CACHE_SLOTS = 64 };

typedef struct {
    uint64_t caddr, size, key, sub_seq, chunk_gen;
    uint64_t gmem_handle;
    uint64_t buf_handle, off, range;
    bool is_direct;
} HeapK1CacheEnt;

typedef struct {
    HeapK1CacheEnt ent[HEAP_K1_CACHE_SLOTS];
} HeapK1UboCache;

static inline uint32_t heap_k1_cache_slot(uint64_t caddr, uint64_t size) {
    return (uint32_t)(((caddr >> 6) ^ (size >> 4) ^ (caddr >> 13)) & (HEAP_K1_CACHE_SLOTS - 1u));
}

static inline void heap_k1_cache_reset(HeapK1UboCache *c) {
    if (!c) return;
    for (uint32_t i = 0u; i < (uint32_t)HEAP_K1_CACHE_SLOTS; i++) {
        c->ent[i].buf_handle = 0ull;
        c->ent[i].key = 0ull;
        c->ent[i].gmem_handle = 0ull;
    }
}

static inline bool heap_k1_cache_lookup(const HeapK1UboCache *c, uint64_t caddr, uint64_t size,
                                        uint64_t gmem_handle, bool fdedup, uint64_t active_key,
                                        uint64_t pending_seq, uint64_t *out_buf, uint64_t *out_off,
                                        uint64_t *out_range, bool *out_is_direct,
                                        bool *out_needs_pin, uint64_t *out_chunk_gen) {
    if (!c || !caddr || !size) return false;
    const HeapK1CacheEnt *e = &c->ent[heap_k1_cache_slot(caddr, size)];
    if (e->caddr != caddr || e->size != size || !e->buf_handle) return false;
    if (e->is_direct) {
        if (!gmem_handle || e->gmem_handle != gmem_handle) return false;
        if (out_buf) *out_buf = e->buf_handle;
        if (out_off) *out_off = e->off;
        if (out_range) *out_range = e->range;
        if (out_is_direct) *out_is_direct = true;
        if (out_needs_pin) *out_needs_pin = false;
        if (out_chunk_gen) *out_chunk_gen = 0ull;
        return true;
    }
    if (!active_key || e->key != active_key) return false;
    if (e->sub_seq == pending_seq) {
        if (out_buf) *out_buf = e->buf_handle;
        if (out_off) *out_off = e->off;
        if (out_range) *out_range = e->range;
        if (out_is_direct) *out_is_direct = false;
        if (out_needs_pin) *out_needs_pin = false;
        if (out_chunk_gen) *out_chunk_gen = e->chunk_gen;
        return true;
    }
    if (fdedup && e->chunk_gen != 0ull) {
        if (out_buf) *out_buf = e->buf_handle;
        if (out_off) *out_off = e->off;
        if (out_range) *out_range = e->range;
        if (out_is_direct) *out_is_direct = false;
        if (out_needs_pin) *out_needs_pin = true;
        if (out_chunk_gen) *out_chunk_gen = e->chunk_gen;
        return true;
    }
    return false;
}

static inline void heap_k1_cache_mark_pinned(HeapK1UboCache *c, uint64_t caddr, uint64_t size,
                                             uint64_t pending_seq) {
    if (!c) return;
    HeapK1CacheEnt *e = &c->ent[heap_k1_cache_slot(caddr, size)];
    if (e->caddr == caddr && e->size == size && !e->is_direct) e->sub_seq = pending_seq;
}

static inline void heap_k1_cache_store(HeapK1UboCache *c, uint64_t caddr, uint64_t size,
                                       bool is_direct, uint64_t gmem_handle, uint64_t active_key,
                                       uint64_t pending_seq, uint64_t chunk_gen,
                                       uint64_t buf_handle, uint64_t off, uint64_t range) {
    if (!c || !caddr || !size || !buf_handle) return;
    HeapK1CacheEnt *e = &c->ent[heap_k1_cache_slot(caddr, size)];
    e->caddr = caddr;
    e->size = size;
    e->is_direct = is_direct;
    e->gmem_handle = is_direct ? gmem_handle : 0ull;
    e->key = is_direct ? 0ull : active_key;
    e->sub_seq = is_direct ? 0ull : pending_seq;
    e->chunk_gen = is_direct ? 0ull : chunk_gen;
    e->buf_handle = buf_handle;
    e->off = off;
    e->range = range;
}

// 10. Per-Prog MRU pipeline lookup entry (skips 700-byte PipeKey memset/build/hash when switching back to a shader
//     within the same render-target/blend state generation; vk_pipelines.bin layout and hash untouched).
typedef struct {
    void *pipe;
    uint64_t state_gen;
    uint8_t topo_class;
    uint8_t pre_key;
} HeapPipeMru;

static inline void *heap_pipe_mru_hit(const HeapPipeMru *m, bool enabled, uint64_t state_gen,
                                      uint8_t topo_class, uint8_t pre_key, bool evicted) {
    if (!enabled || !m || !m->pipe || evicted) return NULL;
    if (m->state_gen == state_gen && m->topo_class == topo_class && m->pre_key == pre_key)
        return m->pipe;
    return NULL;
}

static inline void heap_pipe_mru_store(HeapPipeMru *m, void *pipe, uint64_t state_gen,
                                       uint8_t topo_class, uint8_t pre_key) {
    if (!m) return;
    m->pipe = pipe;
    m->state_gen = state_gen;
    m->topo_class = topo_class;
    m->pre_key = pre_key;
}

static inline void heap_pipe_mru_invalidate(HeapPipeMru *m, const void *pipe) {
    if (m && (!pipe || m->pipe == pipe)) m->pipe = NULL;
}

// ================================================================== p18: Hyrule-Field OOM-fix, VRAM-cap enforcement,
// and feedback pass-break optimization helpers
enum {
    // MemAvailable pressure tiers on <10 GB placed-heap / low-RAM devices (prevents Android lmkd kills in Hyrule Field)
    HEAP_MEM_PRESSURE_NONE = 0,
    HEAP_MEM_PRESSURE_WARN = 1,            // MemAvailable < 550 MB: tighten tex cap -15%, trim idle vcache/snaps, faster Scudo purge
    HEAP_MEM_PRESSURE_CRIT = 2,            // MemAvailable < 380 MB: tighten tex cap -25%, aggressive idle vcache/snaps/pipe/prog trim
    HEAP_MEM_PRESSURE_WARN_MB = 550u,
    HEAP_MEM_PRESSURE_CRIT_MB = 380u,
    HEAP_SCUDO_PURGE_PRESSURE_GAP_MS = 8000u,  // 8 s Scudo purge cadence under < 550 MB MemAvailable pressure
    HEAP_VC_TRIM_IDLE_WARN_FRAMES = 300u,      // ~10 s idle vcache trim under WARN pressure (down to 50% of VC_BUDGET)
    HEAP_VC_TRIM_IDLE_CRIT_FRAMES = 60u,       // ~2 s idle vcache trim under CRIT pressure (down to 16 MB)
    HEAP_VC_TRIM_CRIT_TARGET_BYTES = (16u << 20),
    HEAP_SNAP_TRIM_IDLE_WARN_FRAMES = 30u,
    HEAP_SNAP_TRIM_IDLE_CRIT_FRAMES = 8u,
    HEAP_SNAP_BYTES_PRESSURE_CAP = (16u << 20),

    // Hard VRAM-cap & high-pressure eviction tier (live > budget + 48 MB = 333 MB or gpu_mem > 540 MB):
    // closes <4 MB Hyrule-Field streaming floods, 90-300f low-yield lockouts, and slow 24 MB/frame drain caps.
    HEAP_TEX_HIGH_PRESSURE_OVER_MB = 48,                // live > budget + 48 MB (333 MB on 285 MB budget)
    HEAP_TEX_HIGH_PRESSURE_GPU_MEM_MB = 540,            // total GPU VRAM > 540 MB also activates high-pressure trim
    HEAP_TEX_HIGH_PRESSURE_CLEAR_MB = 315,              // log cleanly once high-pressure trim brings live < 315 MB
    HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES = 30,            // lower non-RT non-font-atlas stale threshold (30f vs 150f)
    HEAP_TEX_HIGH_PRESSURE_BACKOFF_FRAMES = 15,         // cap low-yield backoff to <= 15f while live > 333 MB
    HEAP_TEX_HARD_CEILING_OVER_MB = 48,                 // alias for high-pressure ceiling (+48 MB -> 333 MB)
    HEAP_TEX_PREALLOC_HARD_MIN_BYTES = (512 << 10),     // 512 KB pre-alloc trigger once projected > high-pressure ceiling
    HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT = 64,           // up to 64 textures/frame under high pressure
    HEAP_TEX_EVICT_HARD_CAP_SLICE_BYTES = (48 << 20),   // up to 48 MB/frame under high pressure
    HEAP_TEX_HARD_CAP_IDLE_FRAMES = 12,                 // warm floor (never touches current-frame 0..11f active textures)
    HEAP_TEX_HARD_CAP_BACKOFF_FRAMES = 15,              // <= 15f anti-spin backoff under high pressure (never 90-300f)
    HEAP_TEX_HARD_CAP_LOW_YIELD_BYTES = (2 << 20),
    HEAP_TEX_OOM_MIN_FREE_BYTES = (32 << 20),           // hard-OOM eviction tries to free at least 32 MB (or 2x req_bytes)
    HEAP_TEX_DEAD_COLLECT_THRESH_BYTES = (8 << 20),     // eagerly collect dead VMA images when >= 8 MB queued

    // Periodic & event-driven Scudo M_PURGE_ALL (-104) thresholds (reclaims 218 MB shaderc/glslang mapped slack)
    HEAP_SCUDO_PURGE_COLD_SHADERS = 12u,                // trigger purge when cold translations increase by >= 12
    HEAP_SCUDO_PURGE_SLACK_MB = 48u,                    // trigger purge when malloc mapped slack >= 48 MB
    HEAP_SCUDO_PURGE_MIN_EVENT_GAP_MS = 20000u,         // rate-limit event-driven purges to >= 20 s gap
    HEAP_SCUDO_PURGE_LOW_MEM_PERIOD_MS = 30000u,        // every 30 s while MemAvailable < 1100 MB or high slack

    // Feedback pass-break optimization (NVNbarrierBits that actually publish framebuffer writes to sampled textures):
    //   0x01 ORDER_PRIMITIVES | 0x02 ORDER_FRAGMENTS | 0x04 ORDER_FRAGMENTS_TILED | 0x10 INVALIDATE_TEXTURE.
    // Excludes dummy BeginRecording sentinel (0x00) and non-fb/tex barriers (INDIRECT 0x08, SHADER 0x20, TEXDESC 0x40, ZCULL 0x80).
    HEAP_NVN_BARRIER_FB_FLUSH_MASK = 0x17u,
};

// Classifies MemAvailable pressure (0 = NONE, 1 = WARN < 550 MB, 2 = CRIT < 380 MB) on tight-RAM / low-RAM devices.
// avail_mb == 0 means /proc/meminfo could not be read -> NONE.
static inline int heap_mem_pressure_level(uint64_t avail_mb, bool placed_tight_ram, bool low_ram) {
    if (!avail_mb || !(placed_tight_ram || low_ram)) return HEAP_MEM_PRESSURE_NONE;
    if (avail_mb < (uint64_t)HEAP_MEM_PRESSURE_CRIT_MB) return HEAP_MEM_PRESSURE_CRIT;
    if (avail_mb < (uint64_t)HEAP_MEM_PRESSURE_WARN_MB) return HEAP_MEM_PRESSURE_WARN;
    return HEAP_MEM_PRESSURE_NONE;
}

// Effective GPU texture budget adjusted for live MemAvailable pressure (0 stays 0 when cap is disabled):
//   - NONE: 100% of base_budget (285 MB on 8 GB placed-heap)
//   - WARN (< 550 MB): 85% (~242 MB)
//   - CRIT (< 380 MB): 75% (~214 MB)
static inline uint64_t heap_tex_effective_budget_bytes(uint64_t base_budget, int mem_pressure) {
    if (!base_budget) return 0ull;
    uint64_t eff = base_budget;
    if (mem_pressure >= HEAP_MEM_PRESSURE_CRIT) eff = (base_budget * 75ull) / 100ull;
    else if (mem_pressure >= HEAP_MEM_PRESSURE_WARN) eff = (base_budget * 85ull) / 100ull;
    uint64_t floor_b = base_budget < (128ull << 20) ? base_budget : (128ull << 20);
    return eff < floor_b ? floor_b : eff;
}

// Extended periodic Scudo purge cadence: 60 s normal, 30 s when MemAvailable < 1100 MB or malloc slack >= 48 MB,
// 8 s when MemAvailable < 550 MB (Hyrule-Field lmkd defense).
static inline bool heap_scudo_periodic_purge_due_ex(uint64_t now_ms, uint64_t last_purge_ms, uint64_t avail_mb) {
    uint64_t period = (uint64_t)HEAP_SCUDO_PURGE_PERIOD_MS;
    if (avail_mb > 0ull && avail_mb < (uint64_t)HEAP_MEM_PRESSURE_WARN_MB)
        period = (uint64_t)HEAP_SCUDO_PURGE_PRESSURE_GAP_MS;
    else if (avail_mb > 0ull && avail_mb < (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_MB)
        period = (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_PERIOD_MS;
    if (!last_purge_ms || now_ms < last_purge_ms) return now_ms >= period;
    return (now_ms - last_purge_ms) >= period;
}

static inline bool heap_scudo_periodic_or_slack_purge_due(uint64_t now_ms, uint64_t last_purge_ms,
                                                          uint64_t avail_mb, uint64_t malloc_slack_mb) {
    if (heap_scudo_periodic_purge_due_ex(now_ms, last_purge_ms, avail_mb)) return true;
    if (malloc_slack_mb >= (uint64_t)HEAP_SCUDO_PURGE_SLACK_MB) {
        if (!last_purge_ms || now_ms < last_purge_ms) return now_ms >= (uint64_t)HEAP_SCUDO_PURGE_MIN_EVENT_GAP_MS;
        return (now_ms - last_purge_ms) >= (uint64_t)HEAP_SCUDO_PURGE_MIN_EVENT_GAP_MS;
    }
    return false;
}

// Event-driven Scudo purge trigger after cold shader translation bursts (>= 12 new cold translates, >= 20 s gap).
static inline bool heap_scudo_cold_translate_purge_due(uint64_t cold_total, uint64_t last_purged_cold,
                                                       uint64_t now_ms, uint64_t last_purge_ms) {
    if (cold_total < last_purged_cold + (uint64_t)HEAP_SCUDO_PURGE_COLD_SHADERS) return false;
    if (!last_purge_ms || now_ms < last_purge_ms) return true;
    return (now_ms - last_purge_ms) >= (uint64_t)HEAP_SCUDO_PURGE_MIN_EVENT_GAP_MS;
}

// Returns true when a vmaCreateImage / vmaCreateBuffer VkResult is an OOM error (-1 HOST_MEM / -2 DEVICE_MEM)
// where retrying MUST preserve the original image format (never fallback compressed/depth -> 4x-8x bigger RGBA8).
static inline bool heap_tex_oom_retry_keep_format(int vk_result) {
    return vk_result == -1 || vk_result == -2;  // VK_ERROR_OUT_OF_HOST_MEMORY / VK_ERROR_OUT_OF_DEVICE_MEMORY
}

// Computes aggressive hard-OOM eviction target so recovery frees real headroom (>= max(32 MB, 2*req_bytes) and <= budget/2).
static inline uint64_t heap_tex_oom_target_bytes(uint64_t live_bytes, uint64_t budget_bytes,
                                                 uint64_t req_bytes, bool deep_sync) {
    if (!live_bytes) return 0ull;
    uint64_t want_free = (uint64_t)HEAP_TEX_OOM_MIN_FREE_BYTES;
    uint64_t req2 = req_bytes <= (UINT64_MAX / 2ull) ? (req_bytes * 2ull) : UINT64_MAX;
    if (req2 > want_free) want_free = req2;
    if (deep_sync && want_free < (64ull << 20)) want_free = (64ull << 20);
    uint64_t by_drop = live_bytes > want_free ? (live_bytes - want_free) : 0ull;
    uint64_t by_cap = budget_bytes ? (deep_sync ? (budget_bytes * 40ull) / 100ull : budget_bytes / 2ull)
                                   : (live_bytes / 2ull);
    return by_drop < by_cap ? by_drop : by_cap;
}

// High-pressure VRAM ceiling (budget + 48 MB, e.g. 333 MB on 285 MB budget) or total GPU VRAM > 540 MB.
static inline uint64_t heap_tex_hard_ceiling_bytes(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_HIGH_PRESSURE_OVER_MB << 20) : 0ull;
}

static inline bool heap_tex_high_pressure_active(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                 uint64_t gpu_mem_bytes) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_hard_ceiling_bytes(budget_bytes)) return true;
    return gpu_mem_bytes > ((uint64_t)HEAP_TEX_HIGH_PRESSURE_GPU_MEM_MB << 20) && eff_live_bytes > budget_bytes;
}

static inline void heap_tex_evict_slice_limits_p18(bool hard_cap, bool emergency, bool hard_oom,
                                                   int *out_max_count, uint64_t *out_max_bytes) {
    if (hard_oom) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT;
        if (out_max_bytes) *out_max_bytes = UINT64_MAX;
        return;
    }
    if (hard_cap) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT;
        if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_HARD_CAP_SLICE_BYTES;
        return;
    }
    heap_tex_evict_slice_limits_ex(emergency, false, out_max_count, out_max_bytes);
}

static inline bool heap_tex_evict_slice_should_stop_p18(bool hard_cap, bool emergency, bool hard_oom,
                                                        int evicted, uint64_t freed_bytes) {
    int max_cnt = 0;
    uint64_t max_bytes = 0ull;
    heap_tex_evict_slice_limits_p18(hard_cap, emergency, hard_oom, &max_cnt, &max_bytes);
    return evicted >= max_cnt || (max_bytes != UINT64_MAX && freed_bytes >= max_bytes);
}

// p18 High-pressure VRAM-cap-enforcing frame slice gate:
//   - When live > budget + 48 MB (> 333 MB) OR gpu_mem > 540 MB (while live > budget): bypasses 90-300f low-yield
//     lockouts and post-menu settle deferral, enforcing only same-frame dedup and <= 15-frame anti-spin backoff.
//   - Otherwise delegates cleanly to heap_tex_budget_should_evict_slice_v2().
static inline bool heap_tex_budget_should_evict_slice_p18(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          bool hard_cap_low_yield, bool draining,
                                                          bool *out_hard_cap, bool *out_emergency,
                                                          bool *out_continue_drain) {
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    if (heap_tex_high_pressure_active(eff_live_bytes, budget_bytes, gpu_mem_bytes)) {
        if (hard_cap_low_yield && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
            now_frame - last_hard_cap_frame < (uint64_t)HEAP_TEX_HIGH_PRESSURE_BACKOFF_FRAMES)
            return false;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

// p18 Pre-allocation VRAM-cap enforcement guard:
//   - When projected > budget + 48 MB (> 333 MB) OR gpu_mem > 540 MB: triggers EVEN for >= 512 KB allocations
//     (closes sub-4 MB Hyrule-Field texture streaming floods) and caps low-yield backoff at <= 15 frames.
//   - Otherwise delegates to heap_tex_prealloc_should_evict_v3() (>= 4 MB threshold).
static inline bool heap_tex_prealloc_should_evict_p18(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, bool hard_cap_low_yield,
                                                      bool *out_hard_cap, bool *out_emergency) {
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES &&
        heap_tex_high_pressure_active(projected, budget_bytes, gpu_mem_bytes)) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (hard_cap_low_yield && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
            now_frame - last_hard_cap_frame < (uint64_t)HEAP_TEX_HIGH_PRESSURE_BACKOFF_FRAMES)
            return false;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}

// p18 Feedback pass-break optimization helpers:
// 1. Only flush snap_fb_dirty on real NVN framebuffer/texture barriers (ignores dummy BeginRecording CMD_BARRIER=0
//    and non-fb/tex barriers like ORDER_INDIRECT_DATA / INVALIDATE_SHADER / INVALIDATE_TEXTURE_DESCRIPTOR / ZCULL).
static inline bool heap_fb_barrier_flushes_dirty(uint64_t barrier_bits) {
    return (barrier_bits & (uint64_t)HEAP_NVN_BARRIER_FB_FLUSH_MASK) != 0ull;
}

// 2. Depth sampled without depth/stencil writes after earlier depth writes in the same pass:
//    use spec-valid pass break instead of full-screen D32S8 snapshot copy on both Mali and Turnip by default
//    (LARECOMP_FEEDBACK_DEPTH_COPY=1 forces copy; LARECOMP_FEEDBACK_DEPTH_BREAK=1/0 overrides).
static inline bool heap_fb_depth_break_on(bool is_mali, bool is_turnip, const char *env_copy, const char *env_break) {
    if (env_copy && *env_copy && atoi(env_copy) != 0) return false;
    if (env_break && *env_break) return atoi(env_break) != 0;
    return is_mali || is_turnip;
}

// 3. Smart snap_tex[8] slot picker: prefers any inactive slot (!snap_ok[k]) before round-robin evicting an active one.
static inline int heap_fb_pick_snap_slot(const bool snap_ok[8], uint32_t *rr_cursor) {
    if (snap_ok) {
        for (int k = 0; k < 8; k++) {
            if (!snap_ok[k]) return k;
        }
    }
    uint32_t idx = rr_cursor ? ((*rr_cursor)++ & 7u) : 0u;
    return (int)idx;
}

// 4. Narrow attachment-to-fragment barrier eligibility on same-target feedback pass-breaks:
//    avoids ALL_COMMANDS_BIT / MEMORY_WRITE_BIT flushing unrelated stages/CCUs when the only un-barriered writes
//    belong to the closing pass's attachments.
static inline bool heap_fb_narrow_barrier_allow(bool fb_break_only, bool frag_only, bool prev_elided_barrier,
                                                bool open_reads_dirty, bool force_barrier_next, uint32_t prev_written) {
    return fb_break_only && frag_only && !prev_elided_barrier && !open_reads_dirty &&
           !force_barrier_next && (prev_written != 0u);
}

// 5. Dynamic-rendering pipeline & dynamic-state preservation across same-target feedback pass-breaks:
//    vkCmdEndRendering + vkCmdBeginRendering on identical attachment formats/scales preserves bound pipeline and
//    dynamic state under VK_KHR_dynamic_rendering, skipping redundant rebinds & vkCmdSet* churn.
static inline bool heap_fb_keep_pass_state(bool fb_break_only, bool pass_keep, bool same_attachments_and_scale) {
    return fb_break_only && pass_keep && same_attachments_and_scale;
}

// 6. p18 Turnip in-pass feedback barrier (VK_KHR_dynamic_rendering_local_read):
//    Eliminates the 53,660/2s shrine/interior render-pass break storm by issuing an in-pass BY_REGION barrier
//    for self-feedback color read-modify-write draws ((draw_written & bit) != 0, e.g. shrine & terrain decals)
//    without ending vkCmdBeginRendering, while keeping read-only color/depth passes (!(draw_written & bit), e.g.
//    Ultrahand outline/picking/glow/water) on the single clean pass-break for 100% cross-tile visibility.
static inline bool heap_fb_inpass_barrier_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool heap_fb_inpass_barrier_allow(bool env_on, bool dyn_render, bool dyn_render_local_read,
                                                bool sync2, bool is_turnip, uint32_t bit,
                                                uint32_t draw_written, uint32_t pass_written) {
    if (!env_on || !dyn_render || !dyn_render_local_read || !sync2 || !is_turnip) return false;
    if (!bit || bit >= (1u << 8)) return false;
    return ((pass_written & bit) != 0u) && ((draw_written & bit) != 0u);
}

// ================================================================== p19: Hyrule-Field texture thrash fix,
// 48 MB (3-chunk) loading-ring cap + MRU reuse + 45f retirement, SurfaceFlinger cadence lock,
// event-driven Scudo RSS purge, and unified <= 8 GB RAM caps (GPU-Mem-On & Off)
enum {
    // Hyrule-Field texture thrash elimination (exact p19 tuned thresholds):
    HEAP_TEX_THRASH_REUPLOAD_WINDOW_FRAMES = 300,      // re-uploading within 300f (~10 s) of eviction -> hot texture thrash
    HEAP_TEX_THRASH_HOLD_FRAMES = 300,                 // hold thrash-detected textures 300f (~10 s) against non-OOM eviction
    HEAP_TEX_HIGH_PRESSURE_OVER_MB_P19 = 80,           // high-pressure trigger: eff_live > budget + 80 MB (> 365 MB)
    HEAP_TEX_HIGH_PRESSURE_TARGET_OVER_MB_P19 = 35,    // high-pressure stop target: budget + 35 MB (320 MB instead of 233 MB)
    HEAP_TEX_HIGH_PRESSURE_GPU_MEM_MB_P19 = 580,       // total GPU VRAM > 580 MB also activates high-pressure trim
    HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES_P19 = 90,       // 90 frames (~3 s) idle floor under high pressure (up from p18's 30f!)
    HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 = (2 << 20),  // >= 2 MB pre-alloc floor under high pressure (no 512 KB mid-draw stalls)
    HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT_P19 = 16,      // smooth <= 16 textures/frame under non-OOM high pressure (was 64)
    HEAP_TEX_EVICT_HARD_CAP_SLICE_BYTES_P19 = (16 << 20), // smooth <= 16 MB/frame under non-OOM high pressure (was 48 MB)
    HEAP_TEX_EMERGENCY_WARM_IDLE_FRAMES_P19 = 90,      // 90f (~3 s) warm floor for soft emergency (never 12f outside hard OOM)
    HEAP_TEX_HARD_CAP_WARM_IDLE_FRAMES_P19 = 90,       // 90f (~3 s) idle floor for high-pressure (never 12f/30f thrash)
    HEAP_TEX_HARD_CAP_BACKOFF_FRAMES_P19 = 30,         // bounded 30-frame low-yield backoff under high pressure

    // 48 MB (3-chunk) loading-ring cap + 45f overflow retirement:
    HEAP_RING_MAX_CHUNKS_WORLD_TIGHT = 3,              // 3 x 16 MB = 48 MB soft cap during bursts on <= 8 GB / low-RAM
    HEAP_RING_MAX_CHUNKS_LOAD_TIGHT = 3,               // 3 x 16 MB = 48 MB cap during loading / WARN pressure (kills 96 MB ring)
    HEAP_RING_OVERFLOW_IDLE_WORLD_TIGHT = 45,          // 45 idle frames past keep=2 (preserving vk_completed_seq + guest_copy_flush)
    HEAP_RING_OVERFLOW_IDLE_LOAD_TIGHT = 45,           // 45 idle frames past keep=2 (immediate on CRIT / post-load trim)
    HEAP_RING_OVERSIZED_IDLE_WORLD_TIGHT = 60,         // ~2 s retirement for oversized chunks in world
    HEAP_RING_OVERSIZED_IDLE_LOAD_TIGHT = 45,          // 45f retirement for oversized chunks during loading / WARN
    HEAP_RING_RETIRE_POLL_OVERFLOW_FRAMES = 8,         // poll every 8 frames when nchunks > keep

    // Event-driven Scudo RSS purge (no fordblks >= 48 MB re-trigger spam!):
    HEAP_SCUDO_PURGE_LOW_MEM_THRESH_MB_P19 = 900u,     // periodic purge ONLY when MemAvailable < 900 MB
    HEAP_SCUDO_PURGE_LOW_MEM_PERIOD_MS_P19 = 45000u,   // every 45 s while MemAvailable < 900 MB
    HEAP_SCUDO_PURGE_PRESSURE_PERIOD_MS_P19 = 15000u,  // every 15 s while MemAvailable < 550 MB
};

// p19 SurfaceFlinger frame-rate cadence lock target (ANativeWindow_setFrameRateWithChangeStrategy):
//   - Returns > 0 whenever a target FPS is configured (LARECOMP_S2NFG_TARGET_FPS, Video 30/60/20/40/45/unlocked, or FG).
//   - Returns 0.0f only in unconstrained Auto mode (fps_mode == 0 without S2NFG/FG target).
static inline float heap_window_target_fps_p19(int fps_mode, int between_target, int unlocked_fps,
                                               int s2nfg_target_fps, bool fg_active, int fg_base_mult_fps) {
    if (s2nfg_target_fps > 0) return (float)s2nfg_target_fps;
    if (fg_active && fg_base_mult_fps > 0) return (float)fg_base_mult_fps;
    if (fps_mode == 1) return 30.0f;
    if (fps_mode == 2) return 60.0f;
    if (fps_mode == 3) return 20.0f;
    if (fps_mode == 4 && between_target > 0) return (float)between_target;
    if (fps_mode == 5 && unlocked_fps > 60) return (float)unlocked_fps;
    return 0.0f;
}

// p19 event-driven Scudo periodic fallback (NO fordblks >= 48 MB re-trigger!):
//   - Returns false when MemAvailable >= 900 MB (or unreadable) -> zero idle spam.
//   - Returns true every 45 s when MemAvailable < 900 MB, or every 15 s when MemAvailable < 550 MB.
static inline bool heap_scudo_periodic_purge_due_p19(uint64_t now_ms, uint64_t last_purge_ms, uint64_t avail_mb) {
    if (!avail_mb || avail_mb >= (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_THRESH_MB_P19) return false;
    uint64_t period = (avail_mb < (uint64_t)HEAP_MEM_PRESSURE_WARN_MB)
                          ? (uint64_t)HEAP_SCUDO_PURGE_PRESSURE_PERIOD_MS_P19
                          : (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_PERIOD_MS_P19;
    if (!last_purge_ms || now_ms < last_purge_ms) return now_ms >= period;
    return (now_ms - last_purge_ms) >= period;
}

// p19 gentler MemAvailable pressure budget scaling (prevents WARN from shrinking budget inside Hyrule Field working set):
//   - NONE: 100% (285 MB)
//   - WARN (< 550 MB): 90% (~256 MB)
//   - CRIT (< 380 MB): 80% (~228 MB)
static inline uint64_t heap_tex_effective_budget_bytes_p19(uint64_t base_budget, int mem_pressure) {
    if (!base_budget) return 0ull;
    uint64_t eff = base_budget;
    if (mem_pressure >= HEAP_MEM_PRESSURE_CRIT) eff = (base_budget * 80ull) / 100ull;
    else if (mem_pressure >= HEAP_MEM_PRESSURE_WARN) eff = (base_budget * 90ull) / 100ull;
    uint64_t floor_b = base_budget < (160ull << 20) ? base_budget : (160ull << 20);
    return eff < floor_b ? floor_b : eff;
}

// p19 high-pressure ceiling (budget + 80 MB = 365 MB on 285 MB budget) & stop target (budget + 35 MB = 320 MB).
static inline uint64_t heap_tex_hard_ceiling_bytes_p19(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_HIGH_PRESSURE_OVER_MB_P19 << 20) : 0ull;
}

static inline uint64_t heap_tex_high_pressure_target_bytes_p19(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_HIGH_PRESSURE_TARGET_OVER_MB_P19 << 20) : 0ull;
}

// p19 bounded 30-frame low-yield backoff under high pressure.
static inline uint64_t heap_tex_hard_cap_backoff_frames_p19(uint32_t hard_cap_low_yield_streak) {
    return hard_cap_low_yield_streak > 0u ? (uint64_t)HEAP_TEX_HARD_CAP_BACKOFF_FRAMES_P19 : 0ull;
}

// p19 per-texture Hyrule-Field thrash guard: re-uploading within 300f (~10 s) of eviction activates a 300f non-OOM hold.
static inline bool heap_tex_thrash_should_hold(uint64_t now_frame, uint64_t evicted_frame) {
    if (!evicted_frame || now_frame < evicted_frame) return false;
    return (now_frame - evicted_frame) <= (uint64_t)HEAP_TEX_THRASH_REUPLOAD_WINDOW_FRAMES;
}

static inline bool heap_tex_in_thrash_hold(uint64_t now_frame, uint64_t thrash_hold_until, bool hard_oom) {
    if (hard_oom || !thrash_hold_until) return false;
    return now_frame < thrash_hold_until;
}

// p19 minimum idle floor for eviction candidate collection:
//   - hard_oom: oom_min_idle (12f / 1f) for crash safety.
//   - hard_cap / soft emergency: 90f (~3.0 s) idle floor (eliminates p18's 30f/12f Hyrule Field thrash!).
//   - normal: full normal_idle (150f / ~5 s).
static inline uint64_t heap_tex_min_idle_p19(uint64_t normal_idle, bool hard_cap, bool emergency,
                                             bool hard_oom, uint64_t oom_min_idle) {
    if (hard_oom) return oom_min_idle;
    if (hard_cap || emergency) {
        return normal_idle > (uint64_t)HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES_P19
                   ? (uint64_t)HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES_P19
                   : normal_idle;
    }
    return normal_idle;
}

// p19 high-pressure trigger: eff_live > budget + 80 MB (> 365 MB) OR gpu_mem > 580 MB OR MemAvailable < 550 MB (WARN+).
static inline bool heap_tex_high_pressure_active_p19(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                     uint64_t gpu_mem_bytes, int mem_pressure) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_hard_ceiling_bytes_p19(budget_bytes)) return true;
    if (gpu_mem_bytes > ((uint64_t)HEAP_TEX_HIGH_PRESSURE_GPU_MEM_MB_P19 << 20) && eff_live_bytes > budget_bytes)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_WARN &&
           eff_live_bytes > heap_tex_high_pressure_target_bytes_p19(budget_bytes);
}

static inline void heap_tex_evict_slice_limits_p19(bool hard_cap, bool emergency, bool hard_oom,
                                                   int *out_max_count, uint64_t *out_max_bytes) {
    if (hard_oom) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT;
        if (out_max_bytes) *out_max_bytes = UINT64_MAX;
        return;
    }
    if (hard_cap) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT_P19;
        if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_HARD_CAP_SLICE_BYTES_P19;
        return;
    }
    heap_tex_evict_slice_limits_ex(emergency, false, out_max_count, out_max_bytes);
}

static inline bool heap_tex_evict_slice_should_stop_p19(bool hard_cap, bool emergency, bool hard_oom,
                                                        int evicted, uint64_t freed_bytes) {
    int max_cnt = 0;
    uint64_t max_bytes = 0ull;
    heap_tex_evict_slice_limits_p19(hard_cap, emergency, hard_oom, &max_cnt, &max_bytes);
    return evicted >= max_cnt || (max_bytes != UINT64_MAX && freed_bytes >= max_bytes);
}

// p19 frame slice gate: enforces bounded 30f hard-cap low-yield backoff, 365 MB / 580 MB / <550 MB high-pressure tier.
static inline bool heap_tex_budget_should_evict_slice_p19(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, int mem_pressure,
                                                          uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          uint32_t hard_cap_low_yield_streak, bool draining,
                                                          bool *out_hard_cap, bool *out_emergency,
                                                          bool *out_continue_drain) {
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    if (heap_tex_high_pressure_active_p19(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure)) {
        uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p19(hard_cap_low_yield_streak);
        if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
            now_frame - last_hard_cap_frame < hc_cd)
            return false;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

// p19 pre-allocation guard: 2 MB floor under high pressure (>365 MB / >580 MB / <550 MB) & bounded 30f backoff.
static inline bool heap_tex_prealloc_should_evict_p19(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, int mem_pressure,
                                                      uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, uint32_t hard_cap_low_yield_streak,
                                                      bool *out_hard_cap, bool *out_emergency) {
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 &&
        heap_tex_high_pressure_active_p19(projected, budget_bytes, gpu_mem_bytes, mem_pressure)) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p19(hard_cap_low_yield_streak);
        if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
            now_frame - last_hard_cap_frame < hc_cd)
            return false;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}

// p19 unified <= 8 GB guest texture MADV_PAGEOUT selector (GPU-Mem-On & GPU-Mem-Off):
//   - GPU-Mem-On (heap_placed == true): ALIAS_BASE -> MADV_PAGEOUT (keep in zram); HEAP_BASE -> NONE (device memory).
//   - GPU-Mem-Off (heap_placed == false) on <= 8 GB (tight_8gb == true): BOTH ALIAS_BASE and HEAP_BASE static
//     write-tracked textures -> MADV_PAGEOUT (contents preserved in zram, NEVER MADV_DONTNEED) unless explicitly disabled.
static inline int heap_tex_pageout_kind_p19(uint64_t addr, uint64_t size, uint64_t alias_base, uint64_t alias_size,
                                            uint64_t heap_base, uint64_t heap_max, bool heap_placed, bool vamm_placed,
                                            bool tight_8gb, bool alias_pageout_on, int tex_discard_mode_val,
                                            bool tex_discard_explicit_off) {
    if (!size || tex_discard_explicit_off) return HEAP_TEX_PAGEOUT_NONE;
    if (heap_tex_addr_in_region(addr, size, alias_base, alias_size)) {
        if (vamm_placed || !alias_pageout_on) return HEAP_TEX_PAGEOUT_NONE;
        if (heap_placed || tight_8gb || tex_discard_mode_val > 0) return HEAP_TEX_PAGEOUT_KEEP;
        return HEAP_TEX_PAGEOUT_NONE;
    }
    if (heap_tex_addr_in_region(addr, size, heap_base, heap_max)) {
        if (heap_placed) return HEAP_TEX_PAGEOUT_NONE;
        if (tex_discard_mode_val == 2) return HEAP_TEX_PAGEOUT_ZERO;
        if (tex_discard_mode_val == 1 || tight_8gb) return HEAP_TEX_PAGEOUT_KEEP;
        return HEAP_TEX_PAGEOUT_NONE;
    }
    return HEAP_TEX_PAGEOUT_NONE;
}

// p19 48 MB (3-chunk) loading-ring cap on <= 8 GB / low-RAM devices (0 = uncapped on 12 GB+):
//   - Caps burst growth to 3 chunks (48 MB) during loading & gameplay bursts (chunk 4 allowed ONLY for a single
//     contiguous allocation > chunk_bytes or deadlock-free fallback when no chunk is submitted yet).
//   - Explicit LARECOMP_RING_MAX_MB > 0 overrides.
static inline int heap_ring_max_chunks_p19(bool tight_ram, bool in_world, int mem_pressure,
                                           long env_max_mb, uint64_t chunk_bytes) {
    (void)in_world;
    (void)mem_pressure;
    if (env_max_mb > 0 && chunk_bytes > 0ull) {
        uint64_t c = ((uint64_t)env_max_mb << 20) / chunk_bytes;
        if (c < 2ull) c = 2ull;
        if (c > 32ull) c = 32ull;
        return (int)c;
    }
    if (!tight_ram) return 0;
    return (int)HEAP_RING_MAX_CHUNKS_LOAD_TIGHT;
}

// p19 MRU ring chunk picker: among completed non-active normal-sized chunks that fit `size`, prefers the MOST
// RECENTLY USED chunk (highest chunk_frames[i]) so steady-state gameplay bounces on chunks 0 & 1 (32 MB) while
// overflow burst chunks (#3+) sit completely cold and retire promptly instead of staying warm via round-robin.
static inline int heap_ring_pick_chunk_mru(int nchunks, int active, int keep, int max_chunks, uint64_t size,
                                           uint64_t target_chunk_bytes, uint64_t done_seq,
                                           const uint64_t *chunk_sizes, const uint64_t *chunk_seqs,
                                           const uint64_t *chunk_frames) {
    (void)keep;
    int best_normal = -1;
    uint64_t best_normal_frame = 0ull;
    int fallback_oversized = -1;
    for (int i = 0; i < nchunks; i++) {
        if (i == active || chunk_seqs[i] > done_seq || chunk_sizes[i] < size) continue;
        if (size <= target_chunk_bytes && chunk_sizes[i] > target_chunk_bytes) {
            if (fallback_oversized < 0) fallback_oversized = i;
            continue;
        }
        uint64_t f = chunk_frames ? chunk_frames[i] : 0ull;
        if (best_normal < 0 || f > best_normal_frame) {
            best_normal = i;
            best_normal_frame = f;
        }
    }
    if (best_normal >= 0) return best_normal;
    if (fallback_oversized >= 0 && max_chunks > 0 && nchunks >= max_chunks) return fallback_oversized;
    return -1;
}

// p19 deadlock-free cap-reuse selector: when nchunks >= max_chunks and no free chunk exists, picks the oldest
// already-submitted (chunk_seqs[i] <= submit_seq), non-active, non-frame-pinned chunk that fits `size` to wait on.
static inline int heap_ring_pick_wait_chunk(int nchunks, int active, uint64_t size, uint64_t submit_seq,
                                            const uint64_t *chunk_sizes, const uint64_t *chunk_seqs,
                                            const bool *chunk_pinned) {
    int best = -1;
    for (int i = 0; i < nchunks; i++) {
        if (i == active || chunk_sizes[i] < size || chunk_seqs[i] > submit_seq) continue;
        if (chunk_pinned && chunk_pinned[i]) continue;
        if (best < 0 || chunk_seqs[i] < chunk_seqs[best]) best = i;
    }
    return best;
}

// p19 overflow & oversized ring chunk retirement window on tight RAM:
//   - CRIT pressure: 0 frames (immediate reclaim of completed non-active overflow/oversized chunks).
//   - Overflow (nchunks > keep=2): 45 idle frames (preserving vk_completed_seq() + guest_copy_flush() safety).
//   - Oversized (> target_chunk_bytes): 45f loading/WARN, 60f in-world.
static inline uint64_t heap_ring_effective_idle_frames_p19(int nchunks, int keep, uint64_t base_idle, bool tight,
                                                           bool in_world, int mem_pressure,
                                                           uint64_t chunk_bytes, uint64_t target_chunk_bytes) {
    if (!tight) return base_idle;
    bool over_keep = nchunks > keep;
    bool oversized = chunk_bytes > target_chunk_bytes;
    if (!over_keep && !oversized) return base_idle;
    if (mem_pressure >= HEAP_MEM_PRESSURE_CRIT) return 0ull;
    uint64_t cap = base_idle;
    if (over_keep) {
        uint64_t ov = (uint64_t)HEAP_RING_OVERFLOW_IDLE_WORLD_TIGHT;  // 45 frames
        if (ov < cap) cap = ov;
    } else if (oversized) {
        uint64_t os = (!in_world || mem_pressure >= HEAP_MEM_PRESSURE_WARN)
                          ? (uint64_t)HEAP_RING_OVERSIZED_IDLE_LOAD_TIGHT
                          : (uint64_t)HEAP_RING_OVERSIZED_IDLE_WORLD_TIGHT;
        if (os < cap) cap = os;
    }
    return cap;
}

// ================================================================== p20: Early Shrine/Area Loading-Screen Trim
// (2.5 s / 75f -> <=160 MB live + vcache/ring/Scudo), Overflow Guard (>385 MB live / >570 MB VRAM: 60f idle,
// 32 tex / 24 MB slice, 15f backoff, no mid-drain or 90f lockout), upgraded onTrimMemory(level>=15) relief
// (45f idle -> 260 MB tex + 1400 pipes + immediate Scudo RSS log), and 19.5 MiB 256/48/24/8 write-back pool.
enum {
    // 1. Early area/shrine loading-screen transition trim (triggers before 15 s [synclag] off, skips 0.5-1.5 s menus):
    HEAP_AREA_LOAD_TRIM_AWAY_NS = 2500000000ull,          // >= 2.5 s away from 3D world
    HEAP_AREA_LOAD_TRIM_FRAMES = 75,                      // >= 75 present frames without 3D scene
    HEAP_AREA_LOAD_TRIM_IDLE_FRAMES = 30,                 // evict stale RTs & non-UI/non-font textures unused >= 30f
    HEAP_AREA_LOAD_TRIM_TARGET_MB = 160,                  // drain cleanly to <= 160 MB live during loading screen
    HEAP_AREA_LOAD_TRIM_SLICE_COUNT = 128,                // sliced cleanly on idle loading frames to keep 30 fps

    // 2. Overflow cap tier (> 385 MB live OR > 570 MB VRAM) above p19's smooth 365-385 MB high-pressure tier:
    HEAP_TEX_OVERFLOW_OVER_MB_P20 = 100,                  // overflow trigger: eff_live > budget + 100 MB (> 385 MB on 285 MB)
    HEAP_TEX_OVERFLOW_GPU_MEM_MB_P20 = 570,               // overflow trigger: total GPU VRAM > 570 MB (while eff_live > 320 MB)
    HEAP_TEX_OVERFLOW_IDLE_FRAMES_P20 = 60,               // 60f (~2 s) idle floor (safe from p18's 30f thrash loop!)
    HEAP_TEX_EVICT_OVERFLOW_SLICE_COUNT_P20 = 32,         // 32 tex/frame under overflow (> 385 MB / > 570 MB)
    HEAP_TEX_EVICT_OVERFLOW_SLICE_BYTES_P20 = (24 << 20), // 24 MB/frame under overflow
    HEAP_TEX_OVERFLOW_BACKOFF_FRAMES_P20 = 15,            // bounded 15-frame low-yield backoff under overflow

    // 3. Upgraded Android onTrimMemory(level >= 15) relief thresholds:
    HEAP_TEX_TRIM_MEM_IDLE_FRAMES_P20 = 45,               // evict non-font textures unused >= 45f
    HEAP_TEX_TRIM_MEM_TARGET_MB_P20 = 260,                // drain down to <= 260 MB live
    HEAP_TEX_TRIM_MEM_SLICE_COUNT_P20 = 32,               // <= 32 tex/frame non-blocking relief
    HEAP_PIPE_TRIM_TARGET_P20 = 1400,                     // trim unused graphics pipelines toward 1400 on severity >= 2
};

// p20 early area-load trim gate:
//   - Fires ONCE per loading-screen episode when away from 3D world (not on title, not in menu) for
//     >= 2.5 s (2,500,000,000 ns) AND >= 75 present frames since the last 3D scene frame (skipping quick 0.5-1.5 s menus!).
static inline bool heap_area_load_trim_due(bool in_world, bool on_title, bool in_menu, uint64_t world_since,
                                           uint64_t now_frame, uint64_t scene_frame, uint64_t away_ns,
                                           bool already_trimmed) {
    if (in_world || on_title || in_menu || !world_since || already_trimmed) return false;
    if (away_ns < (uint64_t)HEAP_AREA_LOAD_TRIM_AWAY_NS) return false;
    if (scene_frame && now_frame >= scene_frame && (now_frame - scene_frame) < (uint64_t)HEAP_AREA_LOAD_TRIM_FRAMES)
        return false;
    return true;
}

// Target bytes for area-load transition trim (<= 160 MB live, capped to budget if budget < 160 MB).
static inline uint64_t heap_area_load_trim_target_bytes(uint64_t budget_bytes) {
    uint64_t cap = (uint64_t)HEAP_AREA_LOAD_TRIM_TARGET_MB << 20;
    return (budget_bytes && budget_bytes < cap) ? budget_bytes : cap;
}

// Target bytes for upgraded Android onTrimMemory(level >= 15) texture relief (<= 260 MB live, or low-water if smaller).
static inline uint64_t heap_tex_mem_trim_target_bytes_p20(uint64_t budget_bytes) {
    uint64_t cap = (uint64_t)HEAP_TEX_TRIM_MEM_TARGET_MB_P20 << 20;
    if (!budget_bytes) return cap;
    return budget_bytes < cap ? budget_bytes : cap;
}

// p20 overflow cap ceiling (budget + 100 MB = 385 MB on 285 MB budget).
static inline uint64_t heap_tex_overflow_ceiling_bytes_p20(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_OVERFLOW_OVER_MB_P20 << 20) : 0ull;
}

// p20 overflow cap detector: eff_live > 385 MB (budget + 100 MB) OR (gpu_mem > 570 MB && eff_live > 320 MB stop target)
// OR (MemAvailable CRIT && eff_live > 320 MB).
static inline bool heap_tex_overflow_active_p20(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                uint64_t gpu_mem_bytes, int mem_pressure) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_overflow_ceiling_bytes_p20(budget_bytes)) return true;
    uint64_t stop_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);  // 320 MB
    if (gpu_mem_bytes > ((uint64_t)HEAP_TEX_OVERFLOW_GPU_MEM_MB_P20 << 20) && eff_live_bytes > stop_tgt)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_CRIT && eff_live_bytes > stop_tgt;
}

// p20 bounded low-yield backoff for overflow (15f) vs high-pressure (30f).
static inline uint64_t heap_tex_hard_cap_backoff_frames_p20(bool overflow_cap, uint32_t hard_cap_low_yield_streak) {
    if (hard_cap_low_yield_streak == 0u) return 0ull;
    return overflow_cap ? (uint64_t)HEAP_TEX_OVERFLOW_BACKOFF_FRAMES_P20
                        : (uint64_t)HEAP_TEX_HARD_CAP_BACKOFF_FRAMES_P19;
}

// p20 progressive minimum idle floor:
//   - hard_oom: oom_min_idle (12f / 1f)
//   - overflow_cap (> 385 MB live / > 570 MB VRAM / CRIT): 60f (~2 s, safe from p18's 30f thrash loop!)
//   - hard_cap (365..385 MB) / soft emergency (301..365 MB): 90f (preserves p19's smooth zero-thrash Hyrule Field!)
//   - normal cooldown: normal_idle (150f)
static inline uint64_t heap_tex_min_idle_p20(uint64_t normal_idle, bool overflow_cap, bool hard_cap,
                                             bool emergency, bool hard_oom, uint64_t oom_min_idle) {
    if (hard_oom) return oom_min_idle;
    uint64_t cap = normal_idle;
    if (overflow_cap) cap = (uint64_t)HEAP_TEX_OVERFLOW_IDLE_FRAMES_P20;
    else if (hard_cap || emergency) cap = (uint64_t)HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES_P19;
    return cap < normal_idle ? cap : normal_idle;
}

static inline void heap_tex_evict_slice_limits_p20(bool overflow_cap, bool hard_cap, bool emergency, bool hard_oom,
                                                   int *out_max_count, uint64_t *out_max_bytes) {
    if (hard_oom) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT;
        if (out_max_bytes) *out_max_bytes = UINT64_MAX;
        return;
    }
    if (overflow_cap) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_OVERFLOW_SLICE_COUNT_P20;
        if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_OVERFLOW_SLICE_BYTES_P20;
        return;
    }
    if (hard_cap) {
        if (out_max_count) *out_max_count = HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT_P19;
        if (out_max_bytes) *out_max_bytes = (uint64_t)HEAP_TEX_EVICT_HARD_CAP_SLICE_BYTES_P19;
        return;
    }
    heap_tex_evict_slice_limits_ex(emergency, false, out_max_count, out_max_bytes);
}

static inline bool heap_tex_evict_slice_should_stop_p20(bool overflow_cap, bool hard_cap, bool emergency, bool hard_oom,
                                                        int evicted, uint64_t freed_bytes) {
    int max_cnt = 0;
    uint64_t max_bytes = 0ull;
    heap_tex_evict_slice_limits_p20(overflow_cap, hard_cap, emergency, hard_oom, &max_cnt, &max_bytes);
    return evicted >= max_cnt || (max_bytes != UINT64_MAX && freed_bytes >= max_bytes);
}

// p20 frame slice gate:
//   - Overflow cap (> 385 MB live OR > 570 MB VRAM): bypasses normal-emergency `low_yield_streak` (90f/180f/300f)
//     completely, enforces bounded 15f backoff ONLY when `!draining`, and continues active drains consecutively.
//   - High-pressure cap (365..385 MB live / > 580 MB VRAM / WARN): keeps p19's 16-tex/90f smoothness, enforces
//     bounded 30f backoff ONLY when `!draining` (fixes p19's mid-drain 30f crawl on small textures!).
static inline bool heap_tex_budget_should_evict_slice_p20(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, int mem_pressure,
                                                          uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          uint32_t hard_cap_low_yield_streak, bool draining,
                                                          bool *out_overflow_cap, bool *out_hard_cap,
                                                          bool *out_emergency, bool *out_continue_drain) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    bool overflow = heap_tex_overflow_active_p20(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p19(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure) &&
                   eff_live_bytes > hp_tgt);
    if (high_p) {
        if (!draining) {
            uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
            if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                now_frame - last_hard_cap_frame < hc_cd)
                return false;
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

// p20 pre-allocation guard: exposes overflow_cap (> 385 MB / > 570 MB / CRIT) with 15f backoff alongside hard_cap.
static inline bool heap_tex_prealloc_should_evict_p20(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, int mem_pressure,
                                                      uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, uint32_t hard_cap_low_yield_streak,
                                                      bool *out_overflow_cap, bool *out_hard_cap, bool *out_emergency) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    bool overflow = heap_tex_overflow_active_p20(projected, budget_bytes, gpu_mem_bytes, mem_pressure);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p19(projected, budget_bytes, gpu_mem_bytes, mem_pressure) &&
                   projected > hp_tgt);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 && high_p) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
        if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
            now_frame - last_hard_cap_frame < hc_cd)
            return false;
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}

// p20 upgraded onTrimMemory(level >= 15) pipeline target (trim toward 1400 on severity >= 2).
static inline int heap_pipe_mem_trim_target_p20(int keep, int severity) {
    if (keep <= 0 || severity < 2) return keep;
    return keep > (int)HEAP_PIPE_TRIM_TARGET_P20 ? (int)HEAP_PIPE_TRIM_TARGET_P20 : keep;
}

// ================================================================== p21: Targeted pass for the 4 exact issues
// confirmed in the p20 0.75X Hyrule Field + Shrine log:
//   (1) Proactive sticky <=8 GB survival caps latched on MemAvailable < 1050 MB (gameplay) OR onTrimMemory(sev>=2),
//       released only on reboot or MemAvailable >= 1450 MB continuously for 60 s:
//       pipes <= 1400, progs <= 850, vcache <= 32 MB, tex <= 255 MB (335 MB hp / 355 MB or 520 MB ov / 290 MB tgt),
//       ring <= 48 MB; baseline pre-sticky overflow VRAM tightened 570 -> 540 MB; decoupled overflow escalation.
//   (2) Clamp pipeline burst overshoot (+128 -> +64 slack on <=8 GB, burst slice 32 -> 64/frame, immediate every frame).
//   (3) Stop area-load trim from false-firing inside inventory/pause menus by requiring >= 75 consecutive true
//       loading-screen frames (<= 120 draws/frame AND <= 16 passes/frame, reset immediately on menu/world frames).
//   (4) Keep 3-chunk (48 MB) transient ring cap active through !in_world, the 60-frame (~2 s) post-world-entry
//       streaming burst, sticky survival mode, and MemAvailable WARN/CRIT pressure.
enum {
    // (1) Proactive sticky <=8 GB survival mode thresholds & caps:
    HEAP_STICKY_SURVIVAL_ENTER_AVAIL_MB_P21 = 1050u,      // latch sticky survival when MemAvailable < 1050 MB in play
    HEAP_STICKY_SURVIVAL_EXIT_AVAIL_MB_P21 = 1450u,       // release only if MemAvailable >= 1450 MB for 60 s straight
    HEAP_STICKY_SURVIVAL_EXIT_HOLD_S_P21 = 60u,
    HEAP_STICKY_SURVIVAL_MIN_FRAME_P21 = 300u,            // gameplay gate: in_world || frame > 300
    HEAP_STICKY_PIPE_KEEP_P21 = 1400,                     // locked graphics pipeline cap when sticky (~45-60 MB saved)
    HEAP_STICKY_PROG_KEEP_P21 = 850,                      // locked program cap when sticky (~15-25 MB saved)
    HEAP_STICKY_VC_BUDGET_MB_P21 = 32,                    // locked vcache cap when sticky (down from 48 MB -> -16 MB)
    HEAP_STICKY_TEX_BUDGET_MB_P21 = 255,                  // locked texture budget when sticky (335 hp / 355 ov / 290 tgt)
    HEAP_STICKY_TEX_OVERFLOW_GPU_MEM_MB_P21 = 520,        // sticky overflow VRAM ceiling (> 520 MB)
    HEAP_TEX_OVERFLOW_GPU_MEM_MB_P21 = 540,               // baseline pre-sticky overflow VRAM ceiling (down from 570 MB)
    HEAP_SCUDO_PURGE_LOW_MEM_THRESH_MB_P21 = 1050u,       // periodic 45 s Scudo purge when MemAvailable < 1050 MB

    // (2) Tighter <=8 GB pipeline burst slack (+64) & burst slice cap (64/frame):
    HEAP_PIPE_BURST_SLACK_TIGHT_P21 = 64,
    HEAP_PIPE_EVICT_BURST_SLICE_MAX_P21 = 64,

    // (3) True loading-screen vs menu frame classifier (loading ~36d/2p vs menus 300-760d/50-180p):
    HEAP_AREA_LOAD_MAX_FRAME_DRAWS_P21 = 120u,
    HEAP_AREA_LOAD_MAX_FRAME_PASSES_P21 = 16u,
    HEAP_AREA_LOAD_TRIM_STREAK_FRAMES_P21 = 75u,

    // (4) Post-world-entry 60-frame (~2 s) transient ring 3-chunk (48 MB) burst cap:
    HEAP_RING_WORLD_ENTRY_BURST_FRAMES_P21 = 60u,
    HEAP_RING_MAX_CHUNKS_WORLD_STEADY_P21 = 4,            // steady non-sticky non-WARN gameplay ceiling (64 MB)
};

// (1) Sticky <=8 GB survival mode state machine (triggered by onTrimMemory(sev>=2) OR MemAvailable < 1050 MB).
typedef struct {
    bool active;
    uint32_t high_since_s;
} HeapStickySurvivalState;

// Steps sticky survival mode. Returns true ONLY on the rising edge (false -> true) so the caller logs once
// and performs immediate relief (vcache/ring/snaps/Scudo). Sets *out_reason on rising edge.
static inline bool heap_sticky_survival_step_p21(HeapStickySurvivalState *st, bool tight_ram_8gb,
                                                 bool trim_sev2, uint64_t avail_mb, bool in_world,
                                                 uint64_t frame, uint32_t now_s, const char **out_reason) {
    if (out_reason) *out_reason = NULL;
    if (!st || !tight_ram_8gb) return false;
    if (trim_sev2) {
        bool entered = !st->active;
        st->active = true;
        st->high_since_s = 0u;
        if (entered && out_reason) *out_reason = "onTrimMemory";
        return entered;
    }
    if (!st->active) {
        bool in_gameplay = in_world || frame > (uint64_t)HEAP_STICKY_SURVIVAL_MIN_FRAME_P21;
        if (in_gameplay && avail_mb > 0ull && avail_mb < (uint64_t)HEAP_STICKY_SURVIVAL_ENTER_AVAIL_MB_P21) {
            st->active = true;
            st->high_since_s = 0u;
            if (out_reason) *out_reason = "MemAvailable<1050MB";
            return true;
        }
        return false;
    }
    if (avail_mb >= (uint64_t)HEAP_STICKY_SURVIVAL_EXIT_AVAIL_MB_P21) {
        if (!st->high_since_s) {
            st->high_since_s = now_s ? now_s : 1u;
        } else if (now_s >= st->high_since_s &&
                   (now_s - st->high_since_s) >= (uint32_t)HEAP_STICKY_SURVIVAL_EXIT_HOLD_S_P21) {
            st->active = false;
            st->high_since_s = 0u;
        }
    } else {
        st->high_since_s = 0u;
    }
    return false;
}

static inline int heap_sticky_pipe_keep_p21(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PIPE_KEEP_P21 ? (int)HEAP_STICKY_PIPE_KEEP_P21 : base_keep;
}

static inline int heap_sticky_prog_keep_p21(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PROG_KEEP_P21 ? (int)HEAP_STICKY_PROG_KEEP_P21 : base_keep;
}

static inline uint64_t heap_sticky_vc_budget_bytes_p21(uint64_t base_budget, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || !base_budget) return base_budget;
    uint64_t cap = (uint64_t)HEAP_STICKY_VC_BUDGET_MB_P21 << 20;
    return base_budget > cap ? cap : base_budget;
}

// Sticky texture budget: 285 MB -> 255 MB when sticky (yielding 335 MB hp, 355 MB ov, 290 MB stop target!).
static inline uint64_t heap_sticky_tex_budget_bytes_p21(uint64_t base_budget, bool tight_ram_8gb,
                                                        bool sticky, int mem_pressure) {
    if (!base_budget) return 0ull;
    uint64_t eff_base = base_budget;
    if (tight_ram_8gb && sticky) {
        uint64_t cap = (uint64_t)HEAP_STICKY_TEX_BUDGET_MB_P21 << 20;
        if (eff_base > cap) eff_base = cap;
    }
    return heap_tex_effective_budget_bytes_p19(eff_base, mem_pressure);
}

// p21 overflow VRAM ceiling: 520 MB when sticky, 540 MB baseline (tightened from p20's 570 MB).
static inline uint64_t heap_tex_overflow_gpu_mem_bytes_p21(bool sticky) {
    return (uint64_t)(sticky ? HEAP_STICKY_TEX_OVERFLOW_GPU_MEM_MB_P21 : HEAP_TEX_OVERFLOW_GPU_MEM_MB_P21) << 20;
}

static inline bool heap_tex_overflow_active_p21(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                uint64_t gpu_mem_bytes, int mem_pressure, bool sticky) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_overflow_ceiling_bytes_p20(budget_bytes)) return true;
    uint64_t stop_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);  // 290 MB sticky / 320 MB base
    if (gpu_mem_bytes > heap_tex_overflow_gpu_mem_bytes_p21(sticky) && eff_live_bytes > stop_tgt)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_CRIT && eff_live_bytes > stop_tgt;
}

static inline bool heap_tex_high_pressure_active_p21(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                     uint64_t gpu_mem_bytes, int mem_pressure, bool sticky) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_hard_ceiling_bytes_p19(budget_bytes)) return true;  // 335 MB sticky / 365 MB base
    if (gpu_mem_bytes > heap_tex_overflow_gpu_mem_bytes_p21(sticky) && eff_live_bytes > budget_bytes)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_WARN &&
           eff_live_bytes > heap_tex_high_pressure_target_bytes_p19(budget_bytes);
}

// p21 frame slice gate: preserves p20's smooth 60f/32-tex/24MB/15f overflow & 90f/16-tex/16MB/30f high-pressure
// (never mid-drain backoff!), uses tightened 520 MB (sticky) / 540 MB (base) VRAM trigger, and bypasses stale
// high-pressure 30f low-yield backoff immediately if we escalate into overflow (fixes 09:16:03 610 MB spike!).
static inline bool heap_tex_budget_should_evict_slice_p21(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                          uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          uint32_t hard_cap_low_yield_streak, bool prev_was_overflow,
                                                          bool draining,
                                                          bool *out_overflow_cap, bool *out_hard_cap,
                                                          bool *out_emergency, bool *out_continue_drain) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    bool overflow = heap_tex_overflow_active_p21(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p21(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   eff_live_bytes > hp_tgt);
    if (high_p) {
        if (!draining) {
            bool escalated = overflow && !prev_was_overflow;
            if (!escalated) {
                uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
                if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                    now_frame - last_hard_cap_frame < hc_cd)
                    return false;
            }
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

static inline bool heap_tex_prealloc_should_evict_p21(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                      uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, uint32_t hard_cap_low_yield_streak,
                                                      bool prev_was_overflow,
                                                      bool *out_overflow_cap, bool *out_hard_cap, bool *out_emergency) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    bool overflow = heap_tex_overflow_active_p21(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p19(budget_bytes);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p21(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   projected > hp_tgt);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 && high_p) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        bool escalated = overflow && !prev_was_overflow;
        if (!escalated) {
            uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
            if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                now_frame - last_hard_cap_frame < hc_cd)
                return false;
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}

// p21 periodic Scudo purge: runs every 45 s when MemAvailable < 1050 MB (or sticky), every 15 s when < 550 MB.
static inline bool heap_scudo_periodic_purge_due_p21(uint64_t now_ms, uint64_t last_purge_ms,
                                                     uint64_t avail_mb, bool sticky) {
    bool low = sticky || (avail_mb > 0ull && avail_mb < (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_THRESH_MB_P21);
    if (!low) return false;
    uint64_t period = (avail_mb > 0ull && avail_mb < (uint64_t)HEAP_MEM_PRESSURE_WARN_MB)
                          ? (uint64_t)HEAP_SCUDO_PURGE_PRESSURE_PERIOD_MS_P19
                          : (uint64_t)HEAP_SCUDO_PURGE_LOW_MEM_PERIOD_MS_P19;
    if (!last_purge_ms || now_ms < last_purge_ms) return now_ms >= period;
    return (now_ms - last_purge_ms) >= period;
}

// (2) Clamped pipeline burst slack (+64 on <=8 GB vs +128 default) & burst slice cap (64/frame during >keep+64 burst).
static inline int heap_pipe_burst_slack_p21(bool tight_ram_8gb) {
    return tight_ram_8gb ? (int)HEAP_PIPE_BURST_SLACK_TIGHT_P21 : (int)HEAP_PIPE_BURST_SLACK;
}

static inline int heap_pipe_evict_slice_cap_p21(bool oom, bool tight_ram_8gb, int live_pipes, int keep_limit) {
    if (oom) return 0;
    if (tight_ram_8gb && keep_limit > 0 && live_pipes > keep_limit + (int)HEAP_PIPE_BURST_SLACK_TIGHT_P21)
        return (int)HEAP_PIPE_EVICT_BURST_SLICE_MAX_P21;
    return (int)HEAP_PIPE_EVICT_SLICE_MAX;
}

static inline bool heap_pipe_should_evict_slice_p21(int live_pipes, int keep, bool oom, bool tight_ram_8gb,
                                                    uint32_t now_s, uint32_t next_s,
                                                    uint64_t now_frame, uint64_t last_slice_frame, bool draining,
                                                    int drain_target, bool *out_burst, bool *out_continue_drain) {
    if (out_burst) *out_burst = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (oom) return live_pipes > 0;
    if (keep <= 0) return false;
    int slack = heap_pipe_burst_slack_p21(tight_ram_8gb);
    bool burst = live_pipes > keep + slack;
    if (out_burst) *out_burst = burst;
    if (draining) {
        if (live_pipes <= drain_target && !burst) return false;
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    if (live_pipes <= keep) return false;
    if (burst) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        return true;
    }
    return now_s >= next_s;
}

// (3) True loading-screen vs menu classifier (real loading ~36 draws / 2 passes vs menus 300-760 draws / 50-180 passes):
static inline bool heap_frame_is_true_loading_p21(bool in_world, bool on_title, bool in_menu,
                                                  uint32_t last_frame_draws, uint32_t last_frame_passes) {
    if (in_world || on_title || in_menu) return false;
    return last_frame_draws <= (uint32_t)HEAP_AREA_LOAD_MAX_FRAME_DRAWS_P21 &&
           last_frame_passes <= (uint32_t)HEAP_AREA_LOAD_MAX_FRAME_PASSES_P21;
}

static inline uint32_t heap_loading_streak_step_p21(uint32_t prev_streak, bool in_world, bool on_title, bool in_menu,
                                                    uint32_t last_frame_draws, uint32_t last_frame_passes) {
    if (!heap_frame_is_true_loading_p21(in_world, on_title, in_menu, last_frame_draws, last_frame_passes))
        return 0u;
    return prev_streak < 100000u ? (prev_streak + 1u) : 100000u;
}

// Guarded p21 area-load trim gate: requires >= 75 consecutive true-loading-screen frames (draws<=120, passes<=16)
// AND >= 2.5 s / >= 75f away from 3D world, stopping false-fires inside inventory/pause menus.
static inline bool heap_area_load_trim_due_p21(bool in_world, bool on_title, bool in_menu, uint64_t world_since,
                                               uint64_t now_frame, uint64_t scene_frame, uint64_t away_ns,
                                               uint32_t last_frame_draws, uint32_t last_frame_passes,
                                               uint32_t true_loading_streak, bool already_trimmed) {
    if (!heap_frame_is_true_loading_p21(in_world, on_title, in_menu, last_frame_draws, last_frame_passes))
        return false;
    if (true_loading_streak < (uint32_t)HEAP_AREA_LOAD_TRIM_STREAK_FRAMES_P21) return false;
    return heap_area_load_trim_due(in_world, on_title, in_menu, world_since, now_frame, scene_frame, away_ns,
                                   already_trimmed);
}

// (4) Track !in_world -> in_world transition frame & enforce 3-chunk (48 MB) transient ring cap during !in_world,
//     the 60-frame (~2 s) post-world-entry burst, sticky survival mode, and MemAvailable WARN/CRIT pressure.
static inline void heap_ring_track_world_entry_p21(bool *prev_in_world, uint64_t *world_enter_frame,
                                                   bool in_world, uint64_t now_frame) {
    if (!prev_in_world || !world_enter_frame) return;
    if (in_world && !*prev_in_world)
        *world_enter_frame = now_frame ? now_frame : 1ull;
    *prev_in_world = in_world;
}

static inline bool heap_ring_in_world_entry_burst_p21(bool in_world, uint64_t now_frame, uint64_t world_enter_frame) {
    if (!in_world) return true;
    if (!world_enter_frame || now_frame < world_enter_frame) return false;
    return (now_frame - world_enter_frame) < (uint64_t)HEAP_RING_WORLD_ENTRY_BURST_FRAMES_P21;
}

static inline int heap_ring_max_chunks_p21(bool tight_ram, bool in_world, uint64_t now_frame,
                                           uint64_t world_enter_frame, bool sticky_survival, int mem_pressure,
                                           long env_max_mb, uint64_t chunk_bytes) {
    if (env_max_mb > 0 && chunk_bytes > 0ull) {
        uint64_t c = ((uint64_t)env_max_mb << 20) / chunk_bytes;
        if (c < 2ull) c = 2ull;
        if (c > 32ull) c = 32ull;
        return (int)c;
    }
    if (!tight_ram) return 0;
    if (sticky_survival || mem_pressure >= HEAP_MEM_PRESSURE_WARN ||
        heap_ring_in_world_entry_burst_p21(in_world, now_frame, world_enter_frame))
        return (int)HEAP_RING_MAX_CHUNKS_LOAD_TIGHT;  // 3 chunks = 48 MB!
    return (int)HEAP_RING_MAX_CHUNKS_WORLD_STEADY_P21;
}

// ================================================================== p22: Targeted pass for Samsung Game Hub survival
// endurance on 8 GB S22 (7220 MB, Android 16 API 36, GPU-Mem-On, RAM Plus Off) during Hyrule Field horse-sprinting
// and autosaves while preserving 26-30 fps frame pacing:
//   (1) Lower full-res normal-map exemption ceiling from 512 -> 128 px on <= 8 GB tight RAM (overridable via
//       LARECOMP_HALF_TEX_NRM_MAX_DIM; 12 GB+ keeps 512 px) so 256/512 normal maps with mip chains skip mip 0
//       (75% normal-map VRAM cut) while keeping <= 128 px normals, non-mipmapped, UI/font, and RTs untouched.
//   (2) Drop clean romfs.bin OS page cache on <= 8 GB Android via POSIX_FADV_DONTNEED after every >= 32 MB of
//       cumulative romfs.bin reads (rate-limited to >= 2 s) and on area-load / post-load / sticky-survival entry
//       (opt-out via LARECOMP_ROMFS_DROP_CACHE=0).
//   (3) Tighten sticky <= 8 GB survival caps (MemAvailable < 1050 MB or onTrimMemory sev>=2):
//       pipes <= 1150 (+64 burst slack), progs <= 700, vcache <= 24 MB, tex <= 220 MB (300 MB hp / 320 MB live or
//       460 MB VRAM overflow / 250 MB stop target; keeping p20's 60f/32-tex/24MB/15f smoothness), stale RT trim 30f.
enum {
    // (1) Normal-map half-texture exemption ceiling on <= 8 GB tight RAM:
    HEAP_HALF_TEX_NORMAL_PROTECT_MAX_DIM_TIGHT_P22 = 128,

    // (2) Clean romfs.bin OS page-cache drop thresholds on <= 8 GB Android:
    HEAP_ROMFS_DROP_BYTES_P22 = (32u << 20),              // >= 32 MB cumulative romfs.bin reads per periodic drop
    HEAP_ROMFS_DROP_MIN_GAP_NS_P22 = 2000000000ull,       // >= 2.0 s minimum gap between periodic drops

    // (3) Tightened sticky <= 8 GB survival caps:
    HEAP_STICKY_PIPE_KEEP_P22 = 1150,                     // down from 1400 (~30-40 MB Turnip RSS saved; +64 burst slack)
    HEAP_STICKY_PROG_KEEP_P22 = 700,                      // down from 850 (~15-20 MB saved)
    HEAP_STICKY_VC_BUDGET_MB_P22 = 24,                    // down from 32 MB (-8 MB VRAM)
    HEAP_STICKY_TEX_BUDGET_MB_P22 = 220,                  // down from 255 MB (300 hp / 320 ov / 460 VRAM / 250 target)
    HEAP_STICKY_TEX_TARGET_OVER_MB_P22 = 30,              // sticky stop target: budget + 30 MB = 250 MB
    HEAP_STICKY_TEX_OVERFLOW_GPU_MEM_MB_P22 = 460,        // sticky overflow VRAM ceiling (down from 520 MB)
    HEAP_STICKY_STALE_RT_IDLE_FRAMES_P22 = 30,            // stale RT idle threshold while sticky (down from 60f)
};

// (1) Normal-map full-res protection ceiling (LARECOMP_HALF_TEX_NRM_MAX_DIM):
//     - Unset/empty/invalid: 128 px on <= 8 GB tight RAM, 512 px on 12 GB+.
//     - "0" (or <= 0): 0 (no normal-map exemption).
//     - Positive integer: clamped to <= 16384 px.
static inline uint32_t heap_half_tex_normal_max_dim_p22(bool tight_ram_8gb, const char *env_val) {
    uint32_t def = tight_ram_8gb ? (uint32_t)HEAP_HALF_TEX_NORMAL_PROTECT_MAX_DIM_TIGHT_P22
                                 : (uint32_t)HEAP_HALF_TEX_NORMAL_PROTECT_MAX_DIM;
    if (!env_val || !*env_val) return def;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val) return def;
    if (v <= 0) return 0u;
    if (v > HEAP_HALF_TEX_MIN_DIM_CEIL) v = HEAP_HALF_TEX_MIN_DIM_CEIL;
    return (uint32_t)v;
}

static inline bool heap_tex_should_half_skip_p22(bool half_enabled, uint32_t min_dim, uint32_t nrm_max_dim,
                                                 uint32_t nvn_fmt, bool compressed, bool is_depth, uint8_t rs_group,
                                                 uint32_t flags, bool is_2d, uint32_t samples, uint32_t levels,
                                                 uint32_t layout_levels, uint32_t tw, uint32_t th) {
    if (!half_enabled || min_dim == 0u || !compressed || is_depth || rs_group != 0u) return false;
    if ((flags & (8u | 0x50u)) != 0u || !is_2d || samples != 1u || levels < 2u || layout_levels < 2u) return false;
    if (tw < 128u || th < 128u) return false;
    uint32_t max_dim = tw > th ? tw : th;
    if (max_dim < min_dim) return false;
    if (heap_tex_is_normal_or_terrain_fmt(nvn_fmt) && max_dim <= nrm_max_dim) return false;
    return true;
}

// (2) Clean romfs.bin OS page-cache drop policy (LARECOMP_ROMFS_DROP_CACHE=0 opts out; default ON on <= 8 GB Android).
static inline bool heap_romfs_drop_cache_env_on_p22(bool tight_ram_8gb, const char *env_val) {
    if (env_val && *env_val) return atoi(env_val) != 0;
    return tight_ram_8gb;
}

static inline bool heap_romfs_drop_due_p22(bool enabled, uint64_t pending_bytes, uint64_t now_ns,
                                           uint64_t last_drop_ns, bool force) {
    if (!enabled) return false;
    if (force) return true;
    if (pending_bytes < (uint64_t)HEAP_ROMFS_DROP_BYTES_P22) return false;
    if (!last_drop_ns || now_ns < last_drop_ns) return true;
    return (now_ns - last_drop_ns) >= (uint64_t)HEAP_ROMFS_DROP_MIN_GAP_NS_P22;
}

// (3) Tightened sticky <= 8 GB survival caps (1150 pipes, 700 progs, 24 MB vcache, 220 MB tex / 460 MB VRAM / 250 MB tgt, 30f RT):
static inline int heap_sticky_pipe_keep_p22(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PIPE_KEEP_P22 ? (int)HEAP_STICKY_PIPE_KEEP_P22 : base_keep;
}

static inline int heap_sticky_prog_keep_p22(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PROG_KEEP_P22 ? (int)HEAP_STICKY_PROG_KEEP_P22 : base_keep;
}

static inline uint64_t heap_sticky_vc_budget_bytes_p22(uint64_t base_budget, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || !base_budget) return base_budget;
    uint64_t cap = (uint64_t)HEAP_STICKY_VC_BUDGET_MB_P22 << 20;
    return base_budget > cap ? cap : base_budget;
}

// Sticky texture budget: 285 MB -> 220 MB when sticky (yielding 300 MB hp, 320 MB ov, 460 MB VRAM ov, 250 MB target).
static inline uint64_t heap_sticky_tex_budget_bytes_p22(uint64_t base_budget, bool tight_ram_8gb,
                                                        bool sticky, int mem_pressure) {
    if (!base_budget) return 0ull;
    uint64_t eff_base = base_budget;
    if (tight_ram_8gb && sticky) {
        uint64_t cap = (uint64_t)HEAP_STICKY_TEX_BUDGET_MB_P22 << 20;
        if (eff_base > cap) eff_base = cap;
    }
    return heap_tex_effective_budget_bytes_p19(eff_base, mem_pressure);
}

static inline uint64_t heap_tex_high_pressure_target_bytes_p22(uint64_t budget_bytes, bool sticky) {
    if (!budget_bytes) return 0ull;
    uint64_t over = sticky ? (uint64_t)HEAP_STICKY_TEX_TARGET_OVER_MB_P22
                           : (uint64_t)HEAP_TEX_HIGH_PRESSURE_TARGET_OVER_MB_P19;
    return budget_bytes + (over << 20);
}

static inline uint64_t heap_tex_overflow_gpu_mem_bytes_p22(bool sticky) {
    return (uint64_t)(sticky ? HEAP_STICKY_TEX_OVERFLOW_GPU_MEM_MB_P22 : HEAP_TEX_OVERFLOW_GPU_MEM_MB_P21) << 20;
}

static inline bool heap_tex_overflow_active_p22(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                uint64_t gpu_mem_bytes, int mem_pressure, bool sticky) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_overflow_ceiling_bytes_p20(budget_bytes)) return true;  // 320 MB sticky / 385 MB base
    uint64_t stop_tgt = heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);    // 250 MB sticky / 320 MB base
    if (gpu_mem_bytes > heap_tex_overflow_gpu_mem_bytes_p22(sticky) && eff_live_bytes > stop_tgt)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_CRIT && eff_live_bytes > stop_tgt;
}

static inline bool heap_tex_high_pressure_active_p22(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                     uint64_t gpu_mem_bytes, int mem_pressure, bool sticky) {
    if (!budget_bytes) return false;
    if (eff_live_bytes > heap_tex_hard_ceiling_bytes_p19(budget_bytes)) return true;      // 300 MB sticky / 365 MB base
    if (gpu_mem_bytes > heap_tex_overflow_gpu_mem_bytes_p22(sticky) && eff_live_bytes > budget_bytes)
        return true;
    return mem_pressure >= HEAP_MEM_PRESSURE_WARN &&
           eff_live_bytes > heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);
}

static inline bool heap_tex_budget_should_evict_slice_p22(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                          uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          uint32_t hard_cap_low_yield_streak, bool prev_was_overflow,
                                                          bool draining,
                                                          bool *out_overflow_cap, bool *out_hard_cap,
                                                          bool *out_emergency, bool *out_continue_drain) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    bool overflow = heap_tex_overflow_active_p22(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p22(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   eff_live_bytes > hp_tgt);
    if (high_p) {
        if (!draining) {
            bool escalated = overflow && !prev_was_overflow;
            if (!escalated) {
                uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
                if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                    now_frame - last_hard_cap_frame < hc_cd)
                    return false;
            }
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

static inline bool heap_tex_prealloc_should_evict_p22(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                      uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, uint32_t hard_cap_low_yield_streak,
                                                      bool prev_was_overflow,
                                                      bool *out_overflow_cap, bool *out_hard_cap, bool *out_emergency) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    bool overflow = heap_tex_overflow_active_p22(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p22(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   projected > hp_tgt);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 && high_p) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        bool escalated = overflow && !prev_was_overflow;
        if (!escalated) {
            uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p20(overflow, hard_cap_low_yield_streak);
            if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                now_frame - last_hard_cap_frame < hc_cd)
                return false;
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}

// Stale RT idle threshold: 30f while sticky survival is active on <= 8 GB (down from 60f); env override respected.
static inline uint64_t heap_stale_rt_idle_frames_p22(bool tight_ram_8gb, bool sticky, const char *env_val) {
    if (env_val && *env_val) return heap_stale_rt_idle_frames(tight_ram_8gb, env_val);
    if (tight_ram_8gb && sticky) return (uint64_t)HEAP_STICKY_STALE_RT_IDLE_FRAMES_P22;
    return heap_stale_rt_idle_frames(tight_ram_8gb, env_val);
}

// Upgraded onTrimMemory(level >= 15) pipeline target on <= 8 GB (trim toward 1150 on severity >= 2).
static inline int heap_pipe_mem_trim_target_p22(int keep, int severity, bool tight_ram_8gb) {
    if (keep <= 0 || severity < 2) return keep;
    int cap = tight_ram_8gb ? (int)HEAP_STICKY_PIPE_KEEP_P22 : (int)HEAP_PIPE_TRIM_TARGET_P20;
    return keep > cap ? cap : keep;
}

// ================================================================== p23: Targeted pass fixing the 4 exact issues
// confirmed in the p22 Lookout Landing + Hyrule Castle Ruins log (S22 SM-S901E, 7220 MB, API 36, GPU-Mem-On, 0.75X SGSR 1):
//   (1) Raise sticky <=8 GB vcache cap 24 MB -> 40 MB (baseline stays 48 MB), eliminating the 500-681 MB/2s transient
//       ring spill in Lookout Landing / Castle Ruins and dropping ring back from 48 MB (3 chunks) -> 32 MB (2 chunks).
//   (2) Cut 70-74 MB VMA fragmentation slack by lowering <=8 GB VMA preferredLargeHeapBlockSize 2 MB -> 1 MB
//       (keeping >= 256 KB non-RT textures dedicated via heap_tex_dedicated_alloc_ex and < 256 KB pooled in 1 MB blocks).
//   (3) Make sticky prog_evict() actually hold 700 programs: while tight_ram_8gb && sticky && live > keep + 32,
//       run every 3 s, free up to 64 unused programs/tick with >= 45 s idle floor (never < 45 s!), and purge Scudo
//       (non-blocking) whenever >= 16 programs are freed.
//   (4) Wall-clock ~2.0 s cap on overflow texture idle floor: keep 60f at >= 22 fps, scale to clamp(fps * 2, 24, 60)
//       below 20 fps (smooth ramp 20..22 fps, hard floor 24f) so low-FPS dense bursts never stall eviction for 7-10 s.
enum {
    // (1) Sticky <=8 GB vcache cap raised 24 -> 40 MB (0 MB net VRAM vs 48 MB ring spill; restores 20-30 fps):
    HEAP_STICKY_VC_BUDGET_MB_P23 = 40,

    // (3) Sticky prog_evict() burst parameters (holds 700-program cap without freeing active < 45 s shaders):
    HEAP_PROG_STICKY_BURST_SLACK_P23 = 32,          // live > keep + 32 engages sticky prog_evict burst
    HEAP_PROG_STICKY_BURST_INTERVAL_S_P23 = 3u,     // 3 s interval during sticky burst (vs 10 s normal / 5 s WARN)
    HEAP_PROG_STICKY_BURST_MAX_FREE_P23 = 64,       // up to 64 unused programs freed per tick (vs 32 normal)
    HEAP_PROG_STICKY_BURST_MIN_AGE_S_P23 = 45u,     // >= 45 s idle floor during sticky burst (NEVER < 45 s!)
    HEAP_PROG_PURGE_SCUDO_MIN_FREED_P23 = 16,       // >= 16 freed programs triggers vk_purge_scudo("prog-evict", false)

    // (4) Wall-clock ~2.0 s FPS-scaled overflow texture idle floor:
    HEAP_TEX_OVERFLOW_FPS_FULL_X10_P23 = 220u,      // >= 22.0 fps keeps full 60f overflow floor (zero thrash)
    HEAP_TEX_OVERFLOW_FPS_SCALE_X10_P23 = 200u,     // < 20.0 fps scales to round(fps * 2.0 s), clamped to [24, 60]
    HEAP_TEX_OVERFLOW_IDLE_MIN_FRAMES_P23 = 24,     // never evict overflow textures newer than 24 frames
};

// (1) Sticky <=8 GB vcache budget: 48 MB baseline -> 40 MB when sticky (up from p22's 24 MB).
static inline uint64_t heap_sticky_vc_budget_bytes_p23(uint64_t base_budget, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || !base_budget) return base_budget;
    uint64_t cap = (uint64_t)HEAP_STICKY_VC_BUDGET_MB_P23 << 20;
    return base_budget > cap ? cap : base_budget;
}

// (3) Sticky prog_evict() cadence, per-tick cap, and minimum idle age:
//     - Returns true during sticky burst (tight_ram_8gb && sticky && keep > 0 && live > keep + 32):
//       3 s interval, up to 64 programs freed per tick, >= 45 s idle floor (never < 45 s).
//     - Outside sticky burst: gentle 10 s (or 5 s under WARN/CRIT pressure) / 32-program pruning.
static inline bool heap_prog_evict_policy_p23(int live, int keep, bool tight_ram_8gb, bool sticky, int mem_p,
                                              uint32_t *out_interval_s, int *out_max_free, uint32_t *out_min_age_s) {
    bool sticky_burst = tight_ram_8gb && sticky && keep > 0 &&
                        live > keep + (int)HEAP_PROG_STICKY_BURST_SLACK_P23;
    if (sticky_burst) {
        if (out_interval_s) *out_interval_s = (uint32_t)HEAP_PROG_STICKY_BURST_INTERVAL_S_P23;
        if (out_max_free) *out_max_free = (int)HEAP_PROG_STICKY_BURST_MAX_FREE_P23;
        if (out_min_age_s) *out_min_age_s = (uint32_t)HEAP_PROG_STICKY_BURST_MIN_AGE_S_P23;
        return true;
    }
    if (out_interval_s) *out_interval_s = (mem_p >= HEAP_MEM_PRESSURE_WARN) ? 5u : 10u;
    if (out_max_free) *out_max_free = 32;
    if (out_min_age_s) *out_min_age_s = (mem_p > HEAP_MEM_PRESSURE_NONE || (keep > 0 && live > keep + 64)) ? 60u : 120u;
    return false;
}

// (4) Wall-clock capped overflow texture idle floor:
//     - hard_oom: oom_min_idle (12f / 1f)
//     - overflow_cap: 60f at >= 22.0 fps (or unknown recent_fps_x10 == 0); below 20.0 fps scales to ~2.0 s
//       (round(fps * 2), clamped to [24, 60] frames — never below 24f!); smooth ramp 40..60f across 20.0..22.0 fps.
//     - hard_cap / soft emergency: 90f (preserves p19's smooth zero-thrash Hyrule Field).
//     - normal cooldown: normal_idle (150f).
static inline uint64_t heap_tex_min_idle_p23(uint64_t normal_idle, bool overflow_cap, bool hard_cap,
                                             bool emergency, bool hard_oom, uint64_t oom_min_idle,
                                             uint32_t recent_fps_x10) {
    if (hard_oom) return oom_min_idle;
    uint64_t cap = normal_idle;
    if (overflow_cap) {
        cap = (uint64_t)HEAP_TEX_OVERFLOW_IDLE_FRAMES_P20;
        if (recent_fps_x10 > 0u && recent_fps_x10 < (uint32_t)HEAP_TEX_OVERFLOW_FPS_FULL_X10_P23) {
            uint64_t scaled = 0ull;
            if (recent_fps_x10 < (uint32_t)HEAP_TEX_OVERFLOW_FPS_SCALE_X10_P23) {
                scaled = ((uint64_t)recent_fps_x10 * 2ull + 5ull) / 10ull;
            } else {
                scaled = 40ull + (uint64_t)(recent_fps_x10 - (uint32_t)HEAP_TEX_OVERFLOW_FPS_SCALE_X10_P23);
            }
            if (scaled < (uint64_t)HEAP_TEX_OVERFLOW_IDLE_MIN_FRAMES_P23)
                scaled = (uint64_t)HEAP_TEX_OVERFLOW_IDLE_MIN_FRAMES_P23;
            if (scaled > (uint64_t)HEAP_TEX_OVERFLOW_IDLE_FRAMES_P20)
                scaled = (uint64_t)HEAP_TEX_OVERFLOW_IDLE_FRAMES_P20;
            cap = scaled;
        }
    } else if (hard_cap || emergency) {
        cap = (uint64_t)HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES_P19;
    }
    return cap < normal_idle ? cap : normal_idle;
}

// ================================================================== p24: Targeted Lookout Landing & Hyrule Castle Town
// Ruins FPS / frame-time + Game Booster survival pass on 8 GB S22 (7220 MB, API 36, Turnip R4, 0.75X SGSR 1):
//   (1) Sticky <=8 GB vcache raised 40 MB -> 48 MB (keeps full 48 MB vcache even while sticky, eliminating 468-540 MB/2s
//       transient ring spills in Hyrule Castle Town Ruins).
//   (2) 30-frame (~1 s) low-yield backoff in pipe_evict() whenever a non-OOM burst pass finishes having freed < 8
//       pipelines (stops 1, 2, 2, 5, 1, 1 per-frame burst scan thrash when live sits just above 1150 + 64).
//   (3) Sticky burst prog_evict() minimum idle age raised 45 s -> 60 s (keeps 3 s cadence & 64 max free so active
//       town/castle shaders stay warm while stale shrine/field shaders still clear promptly).
//   (4) Defer mid-gameplay vk_pipelines.bin autosave while tight_ram_8gb && sticky && in_world (always allow on
//       loading screens / menus [!in_world] and on background/exit [force_bg_or_exit]) to prevent 46 MB RSS spikes
//       that trigger Samsung SLMK kills of Game Booster.
enum {
    HEAP_STICKY_VC_BUDGET_MB_P24 = 48,                    // p24: full 48 MB vcache kept even when sticky
    HEAP_PIPE_BURST_LOW_YIELD_MIN_FREED_P24 = 8,          // < 8 pipelines freed in a non-OOM burst pass -> backoff
    HEAP_PIPE_BURST_LOW_YIELD_BACKOFF_FRAMES_P24 = 30,    // 30-frame (~1 s) backoff after low-yield pipe burst scan
    HEAP_PROG_STICKY_BURST_MIN_AGE_S_P24 = 60u,           // >= 60 s idle floor during sticky prog_evict burst
};

// (1) Sticky <=8 GB vcache budget: keeps full 48 MB even while sticky (up from p23's 40 MB).
static inline uint64_t heap_sticky_vc_budget_bytes_p24(uint64_t base_budget, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || !base_budget) return base_budget;
    uint64_t cap = (uint64_t)HEAP_STICKY_VC_BUDGET_MB_P24 << 20;
    return base_budget > cap ? cap : base_budget;
}

// (2) Low-yield burst backoff for pipe_evict(): returns 30 frames when a non-OOM burst pass finishes having freed
//     fewer than 8 pipelines; 0 otherwise (OOM, non-burst, or >= 8 freed).
static inline uint64_t heap_pipe_burst_low_yield_backoff_p24(bool oom, bool burst, int freed_total) {
    if (oom || !burst) return 0ull;
    return freed_total < (int)HEAP_PIPE_BURST_LOW_YIELD_MIN_FREED_P24
               ? (uint64_t)HEAP_PIPE_BURST_LOW_YIELD_BACKOFF_FRAMES_P24
               : 0ull;
}

// p24 slice gate for pipe_evict(): enforces burst_backoff_until_frame on new non-OOM burst starts while keeping
// active multi-frame drains, OOM passes, and periodic 10 s checks responsive.
static inline bool heap_pipe_should_evict_slice_p24(int live_pipes, int keep, bool oom, bool tight_ram_8gb,
                                                    uint32_t now_s, uint32_t next_s,
                                                    uint64_t now_frame, uint64_t last_slice_frame,
                                                    uint64_t burst_backoff_until_frame,
                                                    bool draining, int drain_target,
                                                    bool *out_burst, bool *out_continue_drain) {
    if (out_burst) *out_burst = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (oom) return live_pipes > 0;
    if (keep <= 0) return false;
    int slack = heap_pipe_burst_slack_p21(tight_ram_8gb);
    bool burst = live_pipes > keep + slack;
    if (out_burst) *out_burst = burst;
    if (draining) {
        if (live_pipes <= drain_target && !burst) return false;
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (out_continue_drain) *out_continue_drain = true;
        return true;
    }
    if (live_pipes <= keep) return false;
    if (burst) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        if (burst_backoff_until_frame && now_frame < burst_backoff_until_frame &&
            (burst_backoff_until_frame - now_frame) <= (uint64_t)HEAP_PIPE_BURST_LOW_YIELD_BACKOFF_FRAMES_P24)
            return false;
        return true;
    }
    return now_s >= next_s;
}

// (3) Sticky prog_evict() policy: 3 s cadence, 64 max free, >= 60 s idle floor during sticky burst (up from 45 s).
static inline bool heap_prog_evict_policy_p24(int live, int keep, bool tight_ram_8gb, bool sticky, int mem_p,
                                              uint32_t *out_interval_s, int *out_max_free, uint32_t *out_min_age_s) {
    bool sticky_burst = tight_ram_8gb && sticky && keep > 0 &&
                        live > keep + (int)HEAP_PROG_STICKY_BURST_SLACK_P23;
    if (sticky_burst) {
        if (out_interval_s) *out_interval_s = (uint32_t)HEAP_PROG_STICKY_BURST_INTERVAL_S_P23;
        if (out_max_free) *out_max_free = (int)HEAP_PROG_STICKY_BURST_MAX_FREE_P23;
        if (out_min_age_s) *out_min_age_s = (uint32_t)HEAP_PROG_STICKY_BURST_MIN_AGE_S_P24;
        return true;
    }
    if (out_interval_s) *out_interval_s = (mem_p >= HEAP_MEM_PRESSURE_WARN) ? 5u : 10u;
    if (out_max_free) *out_max_free = 32;
    if (out_min_age_s) *out_min_age_s = (mem_p > HEAP_MEM_PRESSURE_NONE || (keep > 0 && live > keep + 64)) ? 60u : 120u;
    return false;
}

// (4) Defer mid-gameplay vk_pipelines.bin autosave while tight_ram_8gb && sticky && in_world:
//     - Always returns true on backgrounding/exit (force_bg_or_exit) OR outside 3D gameplay (!in_world: loading/menus).
//     - Returns false during active 3D gameplay (in_world) when tight_ram_8gb && sticky is active.
static inline bool heap_pcache_autosave_allow_p24(bool tight_ram_8gb, bool sticky,
                                                  bool in_world, bool force_bg_or_exit) {
    if (force_bg_or_exit || !in_world) return true;
    return !(tight_ram_8gb && sticky);
}

// ================================================================== p25: Targeted pass cutting 80-120 MB from the
// ACTIVE, un-evictable Lookout Landing texture working set on 8 GB Galaxy S22 (7220 MB, API 36, GPU-Mem-On,
// 0.75X SGSR 1, RAM Plus Off) to drop below Samsung SLMK's ~4.5 GB Game Booster kill wall and stop SLMK direct
// reclaim FPS drops, while preserving ALL p17-p24 wins:
//   (1) Quarter-size (skip=2) ONLY >= 1024 px compressed 2D world diffuse textures on <= 8 GB tight RAM
//       (LARECOMP_HALF_TEX_BIG_MIN_DIM, default 1024 on <= 8 GB / 0 on 12 GB+; requires levels >= 3, layout_levels >= 3,
//       tw >= 256 && th >= 256 so post-skip stays >= 64 px, and !heap_tex_is_normal_or_terrain_fmt so terrain
//       height/splat/normal maps and 5120x5120 fmt 0x49 partial uploads stay at skip=1).
//   (2) Two-tier sticky prog_evict() minimum idle age: 60 s for moderate drift (keep+32 < live <= keep+100, e.g.
//       733..800), tightening to 45 s (never < 45 s) when live > keep+100 (> 800) with 3 s cadence / 64 max free.
//   (3) Raise default pipe_probe frame budget from 3 ms -> 5 ms (5000 us, overridable via LARECOMP_PIPE_PROBE_US)
//       on Turnip so world-entry / menu bursts clear more cached pipelines inline without worker queue overflow.
enum {
    // (1) Quarter-size (skip=2) diffuse texture thresholds on <= 8 GB tight RAM:
    HEAP_HALF_TEX_BIG_MIN_DIM_TIGHT_P25 = 1024,          // >= 1024 px compressed 2D diffuse -> skip=2 on <= 8 GB
    HEAP_HALF_TEX_BIG_MIN_SIDE_P25 = 256,                // both tw and th >= 256 so >> 2 stays >= 64 px (>> 4x4 BC)
    HEAP_HALF_TEX_BIG_MIN_DIM_FLOOR_P25 = 256,           // minimum positive LARECOMP_HALF_TEX_BIG_MIN_DIM override

    // (2) Two-tier sticky prog_evict() burst thresholds (keeps 60 s for 733..800, 45 s for > 800):
    HEAP_PROG_STICKY_HIGH_BURST_SLACK_P25 = 100,         // live > keep + 100 (> 800) tightens min_age 60 s -> 45 s
    HEAP_PROG_STICKY_HIGH_MIN_AGE_S_P25 = 45u,           // >= 45 s idle floor during high drift (never < 45 s)

    // (3) Default pipe_probe per-frame budget (us):
    HEAP_PIPE_PROBE_BUDGET_US_DEFAULT_P25 = 5000u,       // 5 ms default (up from 3 ms; LARECOMP_PIPE_PROBE_US overrides)
};

// (1) Quarter-size (skip=2) threshold parser (LARECOMP_HALF_TEX_BIG_MIN_DIM):
//     - Unset/empty/invalid: 1024 px on <= 8 GB tight RAM, 0 (disabled) on 12 GB+.
//     - "0" (or <= 0): 0 (disables skip=2).
//     - Positive integer: clamped to 256..16384 px.
static inline uint32_t heap_half_tex_big_min_dim_p25(bool tight_ram_8gb, const char *env_val) {
    uint32_t def = tight_ram_8gb ? (uint32_t)HEAP_HALF_TEX_BIG_MIN_DIM_TIGHT_P25 : 0u;
    if (!env_val || !*env_val) return def;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val) return def;
    if (v <= 0) return 0u;
    if (v < HEAP_HALF_TEX_BIG_MIN_DIM_FLOOR_P25) v = HEAP_HALF_TEX_BIG_MIN_DIM_FLOOR_P25;
    if (v > HEAP_HALF_TEX_MIN_DIM_CEIL) v = HEAP_HALF_TEX_MIN_DIM_CEIL;
    return (uint32_t)v;
}

// (1) Returns guest mip-level skip count (0, 1, or 2):
//     - First enforces exact p22 eligibility (heap_tex_should_half_skip_p22); ineligible textures return 0.
//     - On <= 8 GB tight RAM, eligible >= big_min_dim (default 1024 px) compressed 2D diffuse textures with
//       tw >= 256 && th >= 256, levels >= 3 && layout_levels >= 3, and !heap_tex_is_normal_or_terrain_fmt
//       return 2 (skipping mip 0 and mip 1: 1024 -> 256, 2048 -> 512).
//     - All other eligible textures (256-512 px diffuse, normal/terrain formats including 5120x5120 fmt 0x49,
//       levels == 2, narrow strips < 256 on one side, or 12 GB+) return 1.
static inline uint8_t heap_tex_half_skip_levels_p25(bool half_enabled, bool tight_ram_8gb,
                                                    uint32_t min_dim, uint32_t nrm_max_dim, uint32_t big_min_dim,
                                                    uint32_t nvn_fmt, bool compressed, bool is_depth, uint8_t rs_group,
                                                    uint32_t flags, bool is_2d, uint32_t samples, uint32_t levels,
                                                    uint32_t layout_levels, uint32_t tw, uint32_t th) {
    if (!heap_tex_should_half_skip_p22(half_enabled, min_dim, nrm_max_dim, nvn_fmt, compressed, is_depth, rs_group,
                                       flags, is_2d, samples, levels, layout_levels, tw, th))
        return 0u;
    if (tight_ram_8gb && big_min_dim > 0u && levels >= 3u && layout_levels >= 3u &&
        tw >= (uint32_t)HEAP_HALF_TEX_BIG_MIN_SIDE_P25 && th >= (uint32_t)HEAP_HALF_TEX_BIG_MIN_SIDE_P25 &&
        !heap_tex_is_normal_or_terrain_fmt(nvn_fmt)) {
        uint32_t max_dim = tw > th ? tw : th;
        if (max_dim >= big_min_dim) return 2u;
    }
    return 1u;
}

// (2) Two-tier sticky prog_evict() policy:
//     - tight_ram_8gb && sticky && keep > 0 && live > keep + 100 (> 800): 3 s cadence, 64 max free, 45 s min age.
//     - tight_ram_8gb && sticky && keep > 0 && live > keep + 32 (733..800): 3 s cadence, 64 max free, 60 s min age.
//     - Outside sticky burst: gentle 5 s (WARN/CRIT) / 10 s normal cadence, 32 max free, 60 s / 120 s min age.
static inline bool heap_prog_evict_policy_p25(int live, int keep, bool tight_ram_8gb, bool sticky, int mem_p,
                                              uint32_t *out_interval_s, int *out_max_free, uint32_t *out_min_age_s) {
    bool sticky_burst = tight_ram_8gb && sticky && keep > 0 &&
                        live > keep + (int)HEAP_PROG_STICKY_BURST_SLACK_P23;
    if (sticky_burst) {
        bool high_drift = live > keep + (int)HEAP_PROG_STICKY_HIGH_BURST_SLACK_P25;
        if (out_interval_s) *out_interval_s = (uint32_t)HEAP_PROG_STICKY_BURST_INTERVAL_S_P23;
        if (out_max_free) *out_max_free = (int)HEAP_PROG_STICKY_BURST_MAX_FREE_P23;
        if (out_min_age_s)
            *out_min_age_s = high_drift ? (uint32_t)HEAP_PROG_STICKY_HIGH_MIN_AGE_S_P25
                                        : (uint32_t)HEAP_PROG_STICKY_BURST_MIN_AGE_S_P24;
        return true;
    }
    if (out_interval_s) *out_interval_s = (mem_p >= HEAP_MEM_PRESSURE_WARN) ? 5u : 10u;
    if (out_max_free) *out_max_free = 32;
    if (out_min_age_s) *out_min_age_s = (mem_p > HEAP_MEM_PRESSURE_NONE || (keep > 0 && live > keep + 64)) ? 60u : 120u;
    return false;
}

// (3) pipe_probe per-frame budget in microseconds (default 5000 us = 5 ms; LARECOMP_PIPE_PROBE_US > 0 overrides).
static inline uint64_t heap_pipe_probe_budget_us_p25(const char *env_val) {
    if (env_val && *env_val) {
        long v = atol(env_val);
        if (v > 0) return (uint64_t)v;
    }
    return (uint64_t)HEAP_PIPE_PROBE_BUDGET_US_DEFAULT_P25;
}

// ================================================================== p26: Reclaim another 100-160 MB of RAM during
// shrine exits and Lookout Landing gameplay on 8 GB Galaxy S22 (7220 MB, API 36, GPU-Mem-On, 0.75X SGSR 1,
// RAM Plus Off) so Samsung SLMK stops killing Game Booster (com.samsung.android.game.gametools), while preserving
// p25's 25-30 fps Lookout Landing performance:
//   (1) Deeper area-load trim on <= 8 GB true loading screens (75f <=120d/<=16p guard): textures <= 96 MB (down from
//       160 MB), plus one-shot loading-screen prune of unused pipelines -> 400 (>= 5 s age) and programs -> 250
//       (>= 10 s age), followed by vk_purge_scudo("area-load", true) once drained.
//   (2) Shrink transient ring chunks 16 MB -> 8 MB on <= 8 GB (keep=2 -> 16 MB steady, max=3 -> 24 MB burst).
//   (3) Lower sticky <= 8 GB caps to 850 pipelines / 550 programs (pipe_probe rebuilds in ~0.08 ms), and fix the
//       10-second pipeline overhang by adding a 5 s severe-burst pass when tight8 && sticky && live > keep + 128.
//   (4) Extend skip=2 to >= 1024 px BC5 normal maps (0x4B/0x4C) on <= 8 GB while strictly keeping BC4 0x49/0x4A
//       terrain heightmaps (e.g. 5120x5120) and <= 512 px BC5 normals at skip <= 1 (<= 128 px normals at skip=0).
enum {
    // (1) Deeper area-load loading-screen trim caps on <= 8 GB tight RAM:
    HEAP_AREA_LOAD_TRIM_TARGET_TIGHT_8GB_MB_P26 = 96,   // <= 96 MB live textures on <= 8 GB loading screens
    HEAP_AREA_LOAD_PIPE_KEEP_P26 = 400,                 // one-shot loading-screen prune of unused pipelines to 400
    HEAP_AREA_LOAD_PIPE_MIN_AGE_S_P26 = 5u,             // >= 5 s idle age floor on loading screens
    HEAP_AREA_LOAD_PROG_KEEP_P26 = 250,                 // one-shot loading-screen prune of unused programs to 250
    HEAP_AREA_LOAD_PROG_MIN_AGE_S_P26 = 10u,            // >= 10 s idle age floor on loading screens
    HEAP_AREA_LOAD_PIPE_SLICE_MAX_P26 = 128,            // sliced at <= 128 pipelines/frame during loading screens
    HEAP_AREA_LOAD_PROG_SLICE_MAX_P26 = 128,            // sliced at <= 128 programs/frame during loading screens

    // (3) Tightened sticky <= 8 GB pipeline/program caps & severe burst 5 s pass:
    HEAP_STICKY_PIPE_KEEP_P26 = 850,                    // down from 1150 (pipe_probe resolves cached Turnip pipes ~0.08 ms)
    HEAP_STICKY_PROG_KEEP_P26 = 550,                    // down from 700 (keeps two-tier 60 s / 45 s burst policy)
    HEAP_PIPE_SEVERE_BURST_SLACK_P26 = 128,             // live > keep + 128 while tight8 && sticky unlocks 5 s burst pass
    HEAP_PIPE_SEVERE_BURST_MIN_AGE_S_P26 = 5u,          // >= 5 s idle age floor during severe sticky burst (never < 5 s!)
};

// (1) Area-load transition texture target: <= 96 MB on <= 8 GB tight RAM, <= 160 MB on 12 GB+ (capped to budget if lower).
static inline uint64_t heap_area_load_trim_target_bytes_p26(uint64_t budget_bytes, bool tight_ram_8gb) {
    uint64_t cap = (uint64_t)(tight_ram_8gb ? HEAP_AREA_LOAD_TRIM_TARGET_TIGHT_8GB_MB_P26
                                            : HEAP_AREA_LOAD_TRIM_TARGET_MB) << 20;
    return (budget_bytes && budget_bytes < cap) ? budget_bytes : cap;
}

// (1) One-shot loading-screen pipeline & program targets on <= 8 GB tight RAM (respects base_keep == 0 opt-out).
static inline int heap_area_load_pipe_keep_p26(int base_keep, bool tight_ram_8gb) {
    if (!tight_ram_8gb || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_AREA_LOAD_PIPE_KEEP_P26 ? (int)HEAP_AREA_LOAD_PIPE_KEEP_P26 : base_keep;
}

static inline int heap_area_load_prog_keep_p26(int base_keep, bool tight_ram_8gb) {
    if (!tight_ram_8gb || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_AREA_LOAD_PROG_KEEP_P26 ? (int)HEAP_AREA_LOAD_PROG_KEEP_P26 : base_keep;
}

// (3) Tightened sticky <= 8 GB pipeline/program caps (850 pipes / 550 progs) & onTrimMemory target:
static inline int heap_sticky_pipe_keep_p26(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PIPE_KEEP_P26 ? (int)HEAP_STICKY_PIPE_KEEP_P26 : base_keep;
}

static inline int heap_sticky_prog_keep_p26(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PROG_KEEP_P26 ? (int)HEAP_STICKY_PROG_KEEP_P26 : base_keep;
}

static inline int heap_pipe_mem_trim_target_p26(int keep, int severity, bool tight_ram_8gb) {
    if (keep <= 0 || severity < 2) return keep;
    int cap = tight_ram_8gb ? (int)HEAP_STICKY_PIPE_KEEP_P26 : (int)HEAP_PIPE_TRIM_TARGET_P20;
    return keep > cap ? cap : keep;
}

// (3) Severe sticky burst overshoot (tight8 && sticky && live > keep + 128) allows a final 5 s idle-age burst pass
//     (still NEVER evicting < 5 s active/in-flight pipelines, and always respecting done/pend GPU fence safety).
static inline bool heap_pipe_severe_burst_5s_allow_p26(bool oom, bool tight_ram_8gb, bool sticky,
                                                       int live_pipes, int keep) {
    return !oom && tight_ram_8gb && sticky && keep > 0 &&
           live_pipes > keep + (int)HEAP_PIPE_SEVERE_BURST_SLACK_P26;
}

static inline int heap_pipe_evict_pass_count_p26(bool oom, bool severe_burst_5s) {
    if (oom) return HEAP_PIPE_EVICT_OOM_PASSES;
    return severe_burst_5s ? (HEAP_PIPE_EVICT_NON_OOM_PASSES + 1) : HEAP_PIPE_EVICT_NON_OOM_PASSES;
}

static inline uint32_t heap_pipe_evict_pass_age_s_p26(int pass, bool oom, bool severe_burst_5s) {
    if (!oom && severe_burst_5s && pass == HEAP_PIPE_EVICT_NON_OOM_PASSES)
        return (uint32_t)HEAP_PIPE_SEVERE_BURST_MIN_AGE_S_P26;
    return heap_pipe_evict_pass_age_s(pass);
}

// (4) Identifies BC4 terrain/heightmap formats (0x49 BC4_UNORM, 0x4A BC4_SNORM) which MUST stay at skip <= 1
//     (protects 5120x5120 fmt 0x49 partial terrain heightmap uploads from over-downsampling).
static inline bool heap_tex_is_terrain_height_fmt_p26(uint32_t nvn_fmt) {
    return nvn_fmt == 0x49u || nvn_fmt == 0x4Au;
}

static inline bool heap_tex_is_bc5_normal_fmt_p26(uint32_t nvn_fmt) {
    return nvn_fmt == 0x4Bu || nvn_fmt == 0x4Cu;
}

// (4) Extended mip-level skip count (0, 1, or 2):
//     - Enforces p22 eligibility first (ineligible textures, uncompressed, UI/font, RTs, <= 128 px normals -> 0).
//     - On <= 8 GB tight RAM with big_min_dim > 0, levels >= 3, layout_levels >= 3, tw >= 256, th >= 256:
//         * Non-normal/non-terrain compressed diffuse >= big_min_dim (default 1024 px) -> skip=2.
//         * BC5 normal maps (0x4B / 0x4C) >= max(big_min_dim, 1024) -> skip=2 (1024->256, 2048->512),
//           keeping <= 512 px BC5 normals at skip=1 and <= 128 px normals at skip=0.
//         * BC4 terrain heightmaps (0x49 / 0x4A) ALWAYS stay strictly at skip <= 1.
static inline uint8_t heap_tex_half_skip_levels_p26(bool half_enabled, bool tight_ram_8gb,
                                                    uint32_t min_dim, uint32_t nrm_max_dim, uint32_t big_min_dim,
                                                    uint32_t nvn_fmt, bool compressed, bool is_depth, uint8_t rs_group,
                                                    uint32_t flags, bool is_2d, uint32_t samples, uint32_t levels,
                                                    uint32_t layout_levels, uint32_t tw, uint32_t th) {
    if (!heap_tex_should_half_skip_p22(half_enabled, min_dim, nrm_max_dim, nvn_fmt, compressed, is_depth, rs_group,
                                       flags, is_2d, samples, levels, layout_levels, tw, th))
        return 0u;
    if (tight_ram_8gb && big_min_dim > 0u && levels >= 3u && layout_levels >= 3u &&
        tw >= (uint32_t)HEAP_HALF_TEX_BIG_MIN_SIDE_P25 && th >= (uint32_t)HEAP_HALF_TEX_BIG_MIN_SIDE_P25) {
        uint32_t max_dim = tw > th ? tw : th;
        if (!heap_tex_is_normal_or_terrain_fmt(nvn_fmt)) {
            if (max_dim >= big_min_dim) return 2u;
        } else if (!heap_tex_is_terrain_height_fmt_p26(nvn_fmt) &&
                   heap_tex_is_bc5_normal_fmt_p26(nvn_fmt)) {
            uint32_t nrm_big_min = big_min_dim >= (uint32_t)HEAP_HALF_TEX_BIG_MIN_DIM_TIGHT_P25
                                       ? big_min_dim
                                       : (uint32_t)HEAP_HALF_TEX_BIG_MIN_DIM_TIGHT_P25;
            if (max_dim >= nrm_big_min) return 2u;
        }
    }
    return 1u;
}

// ================================================================== p27: Targeted cleanup pass fixing the 3 exact
// regressions/traps exposed in the p26 Lookout Landing log (S22 SM-S901E, 7220 MB, API 36, GPU-Mem-On, 0.75X SGSR 1,
// RAM Plus Off):
//   (1) Stop road/town pipeline-rebuild stutter: raise sticky <= 8 GB graphics pipeline cap 850 -> 1050 (matching
//       Hyrule Field + Lookout Landing's ~980-1050 active working set) and disable the 5 s gameplay burst pass in
//       pipe_evict() (stays on the safe 180 s -> 60 s -> 30 s -> 15 s 4-pass non-OOM ladder; 5 s / 400-pipe prune
//       remains ONLY in area_load_trim_pipes_slice() on true loading screens).
//   (2) Stop futile 3-second prog_evict() scans: restore sticky <= 8 GB program cap 550 -> 700 (area-load trim still
//       prunes to 250 on shrine exits) and back off 15 s whenever a sticky burst scan frees < 8 programs.
//   (3) Reclaim ~60 MB of trapped VMA slab slack: lower <= 8 GB dedicated non-RT texture threshold 256 KB -> 64 KB
//       so evicted 87 KB (1024 px skip=2 & 512 px skip=1) and 174 KB textures return physical pages to KGSL/Android
//       immediately instead of pinning 76 MB of dead 1 MB VMA slabs (keeping < 64 KB pooled, RTs > 2 MB dedicated,
//       and non-8GB low-RAM at 256 KB).
enum {
    HEAP_STICKY_PIPE_KEEP_P27 = 1050,                    // raised from 850 to hold road/town active working set
    HEAP_STICKY_PROG_KEEP_P27 = 700,                     // restored from 550 (p25 sweet spot; area-load still trims -> 250)
    HEAP_PROG_EVICT_LOW_YIELD_MIN_FREED_P27 = 8,         // sticky burst scan freeing < 8 programs triggers 15 s backoff
    HEAP_PROG_EVICT_LOW_YIELD_INTERVAL_S_P27 = 15u,      // 15 s backoff after low-yield sticky prog_evict() scan
    HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P27 = 65536,        // >= 64 KB non-RT textures get dedicated VkDeviceMemory on <= 8 GB
};

// (1) Sticky <= 8 GB graphics pipeline cap (1050) and onTrimMemory(severity >= 2) target:
static inline int heap_sticky_pipe_keep_p27(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PIPE_KEEP_P27 ? (int)HEAP_STICKY_PIPE_KEEP_P27 : base_keep;
}

static inline int heap_pipe_mem_trim_target_p27(int keep, int severity, bool tight_ram_8gb) {
    if (keep <= 0 || severity < 2) return keep;
    int cap = tight_ram_8gb ? (int)HEAP_STICKY_PIPE_KEEP_P27 : (int)HEAP_PIPE_TRIM_TARGET_P20;
    return keep > cap ? cap : keep;
}

// (2) Sticky <= 8 GB program cap (700) and 15 s low-yield backoff for futile sticky burst scans (< 8 freed):
static inline int heap_sticky_prog_keep_p27(int base_keep, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || base_keep <= 0) return base_keep;
    return base_keep > (int)HEAP_STICKY_PROG_KEEP_P27 ? (int)HEAP_STICKY_PROG_KEEP_P27 : base_keep;
}

static inline uint32_t heap_prog_evict_low_yield_interval_p27(bool sticky_burst, uint32_t base_interval_s,
                                                              int freed) {
    if (sticky_burst && freed < (int)HEAP_PROG_EVICT_LOW_YIELD_MIN_FREED_P27)
        return base_interval_s > (uint32_t)HEAP_PROG_EVICT_LOW_YIELD_INTERVAL_S_P27
                   ? base_interval_s
                   : (uint32_t)HEAP_PROG_EVICT_LOW_YIELD_INTERVAL_S_P27;
    return base_interval_s;
}

// (3) Dedicated VkDeviceMemory allocation rule for textures on <= 8 GB tight RAM vs non-8GB low-RAM:
//     - 12 GB+ (!low_ram && !tight_ram_8gb): suballocated in VMA blocks (false).
//     - Render targets (is_rt): unchanged (> 2 MB dedicated; <= 2 MB UI/blur RTs stay in VMA blocks).
//     - <= 8 GB tight RAM non-RT: >= 64 KB dedicated (reclaims evicted 87 KB / 174 KB slabs immediately; < 64 KB pooled).
//     - Non-8GB low-RAM non-RT: unchanged (>= 256 KB dedicated).
static inline bool heap_tex_dedicated_alloc_p27(bool low_ram, bool tight_ram_8gb, bool is_rt, uint64_t est_bytes) {
    if (!(low_ram || tight_ram_8gb)) return false;
    if (is_rt) return est_bytes > (uint64_t)HEAP_RT_DEDICATED_MIN_BYTES;
    if (tight_ram_8gb) return est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P27;
    return est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES;
}

// ================================================================== p28: Smoothness & VMA-slack polish pass for 8 GB
// Galaxy S22 (7220 MB, API 36, GPU-Mem-On, 0.75X SGSR 1, RAM Plus Off) targeting Lookout Landing, Central Square, and
// Hyrule Castle micro-stutters exposed in p27 logs:
//   (1) Keep 2 background compiler workers through 42.1-42.9 C / thermal 3 (eco_cpu.h: ECO_CPU_COMP_THERM_DROP_MC_P28
//       = 43000; render-thread Prime shed stays strictly at >= 42.0 C / thermal >= 4).
//   (2) Lower <= 8 GB dedicated non-RT texture threshold 64 KB -> 32 KB (32768 B) so evicted 43.7 KB (512x512 BC1
//       skip=1) and 32-63 KB textures return physical pages to KGSL/Android immediately instead of pinning 50-61 MB of
//       dead 1 MB VMA slabs (keeping < 32 KB pooled, RTs > 2 MB dedicated, non-8GB low-RAM at 256 KB, 12 GB+ pooled).
//   (3) Raise BOTH base and sticky <= 8 GB vcache cap 48 MB -> 56 MB (eliminates Lookout Landing / Central Square
//       21-37 MB/2s transient ring overflow spikes when active vertex working set reaches ~52-54 MB).
//   (4) Lengthen overflow texture-eviction low-yield backoff 15f -> 45f (~1.5 s) so futile 2 Hz full-table scans stop
//       when active textures are pinned on screen (keeping emergency 90f and onTrimMemory eviction unchanged).
enum {
    HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P28 = 32768,        // >= 32 KB non-RT textures get dedicated VkDeviceMemory on <= 8 GB
    HEAP_VC_BUDGET_TIGHT_8GB_MB_P28 = 56,                // raised from 48 MB to hold Lookout Landing / Central Square working set
    HEAP_STICKY_VC_BUDGET_MB_P28 = 56,                   // raised from 48 MB so sticky never clamps base 56 MB back down
    HEAP_TEX_OVERFLOW_LOW_YIELD_BACKOFF_FRAMES_P28 = 45, // raised from 15f (~0.5 s) -> 45f (~1.5 s) under overflow low-yield
};

// (2) Dedicated VkDeviceMemory allocation rule for textures on <= 8 GB tight RAM vs non-8GB low-RAM:
//     - 12 GB+ (!low_ram && !tight_ram_8gb): suballocated in VMA blocks (false).
//     - Render targets (is_rt): unchanged (> 2 MB dedicated; <= 2 MB UI/blur RTs stay in VMA blocks).
//     - <= 8 GB tight RAM non-RT: >= 32 KB dedicated (reclaims evicted 43.7 KB & 32-63 KB slabs immediately; < 32 KB pooled).
//     - Non-8GB low-RAM non-RT: unchanged (>= 256 KB dedicated).
static inline bool heap_tex_dedicated_alloc_p28(bool low_ram, bool tight_ram_8gb, bool is_rt, uint64_t est_bytes) {
    if (!(low_ram || tight_ram_8gb)) return false;
    if (is_rt) return est_bytes > (uint64_t)HEAP_RT_DEDICATED_MIN_BYTES;
    if (tight_ram_8gb) return est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P28;
    return est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES;
}

// (3) Base & sticky <= 8 GB vcache budget raised 48 MB -> 56 MB (LARECOMP_VC_BUDGET_MB override & non-8GB/12 GB+ intact):
static inline uint64_t heap_vc_budget_bytes_p28(bool gmem_placed, bool host_import, bool low_ram,
                                                uint64_t total_ram_bytes, long env_budget_mb) {
    (void)gmem_placed;
    if (env_budget_mb > 0) return (uint64_t)env_budget_mb << 20;
    uint64_t b = host_import ? ((uint64_t)HEAP_VC_BUDGET_IMPORT_MB << 20)
                             : ((uint64_t)HEAP_VC_BUDGET_DEFAULT_MB << 20);
    if (!host_import && heap_tight_ram_8gb(total_ram_bytes)) {
        uint64_t cap = (uint64_t)HEAP_VC_BUDGET_TIGHT_8GB_MB_P28 << 20;
        if (cap < b) b = cap;
    }
    if (low_ram && total_ram_bytes > 0 && total_ram_bytes / 12 < b) {
        b = total_ram_bytes / 12;
    }
    return b;
}

static inline uint64_t heap_sticky_vc_budget_bytes_p28(uint64_t base_budget, bool tight_ram_8gb, bool sticky) {
    if (!tight_ram_8gb || !sticky || !base_budget) return base_budget;
    uint64_t cap = (uint64_t)HEAP_STICKY_VC_BUDGET_MB_P28 << 20;
    return base_budget > cap ? cap : base_budget;
}

// (4) Overflow texture-eviction low-yield backoff lengthened 15f -> 45f (~1.5 s); non-overflow high-pressure stays 30f:
static inline uint64_t heap_tex_hard_cap_backoff_frames_p28(bool overflow_cap, uint32_t hard_cap_low_yield_streak) {
    if (hard_cap_low_yield_streak == 0u) return 0ull;
    return overflow_cap ? (uint64_t)HEAP_TEX_OVERFLOW_LOW_YIELD_BACKOFF_FRAMES_P28
                        : (uint64_t)HEAP_TEX_HARD_CAP_BACKOFF_FRAMES_P19;
}

static inline bool heap_tex_budget_should_evict_slice_p28(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                          uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                          uint64_t target_bytes,
                                                          uint64_t now_frame, uint64_t last_evict_frame,
                                                          uint64_t last_slice_frame, uint64_t menu_exit_frame,
                                                          uint32_t low_yield_streak, uint64_t last_hard_cap_frame,
                                                          uint32_t hard_cap_low_yield_streak, bool prev_was_overflow,
                                                          bool draining,
                                                          bool *out_overflow_cap, bool *out_hard_cap,
                                                          bool *out_emergency, bool *out_continue_drain) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (out_continue_drain) *out_continue_drain = false;
    if (!budget_bytes) return false;
    if (last_slice_frame && now_frame == last_slice_frame) return false;
    bool overflow = heap_tex_overflow_active_p22(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p22(eff_live_bytes, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   eff_live_bytes > hp_tgt);
    if (high_p) {
        if (!draining) {
            bool escalated = overflow && !prev_was_overflow;
            if (!escalated) {
                uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p28(overflow, hard_cap_low_yield_streak);
                if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                    now_frame - last_hard_cap_frame < hc_cd)
                    return false;
            }
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        if (out_continue_drain) *out_continue_drain = draining;
        return true;
    }
    return heap_tex_budget_should_evict_slice_v2(eff_live_bytes, budget_bytes, target_bytes, now_frame,
                                                 last_evict_frame, last_slice_frame, menu_exit_frame,
                                                 low_yield_streak, draining, out_emergency, out_continue_drain);
}

static inline bool heap_tex_prealloc_should_evict_p28(uint64_t eff_live_bytes, uint64_t budget_bytes,
                                                      uint64_t gpu_mem_bytes, int mem_pressure, bool sticky,
                                                      uint64_t req_bytes,
                                                      uint64_t now_frame, uint64_t last_evict_frame,
                                                      uint64_t last_slice_frame, uint32_t low_yield_streak,
                                                      uint64_t last_hard_cap_frame, uint32_t hard_cap_low_yield_streak,
                                                      bool prev_was_overflow,
                                                      bool *out_overflow_cap, bool *out_hard_cap, bool *out_emergency) {
    if (out_overflow_cap) *out_overflow_cap = false;
    if (out_hard_cap) *out_hard_cap = false;
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || !req_bytes) return false;
    uint64_t projected = (UINT64_MAX - eff_live_bytes < req_bytes) ? UINT64_MAX : (eff_live_bytes + req_bytes);
    bool overflow = heap_tex_overflow_active_p22(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky);
    uint64_t hp_tgt = heap_tex_high_pressure_target_bytes_p22(budget_bytes, sticky);
    bool high_p = overflow ||
                  (heap_tex_high_pressure_active_p22(projected, budget_bytes, gpu_mem_bytes, mem_pressure, sticky) &&
                   projected > hp_tgt);
    if (req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_HARD_MIN_BYTES_P19 && high_p) {
        if (last_slice_frame && now_frame == last_slice_frame) return false;
        bool escalated = overflow && !prev_was_overflow;
        if (!escalated) {
            uint64_t hc_cd = heap_tex_hard_cap_backoff_frames_p28(overflow, hard_cap_low_yield_streak);
            if (hc_cd > 0ull && last_hard_cap_frame && now_frame >= last_hard_cap_frame &&
                now_frame - last_hard_cap_frame < hc_cd)
                return false;
        }
        if (out_overflow_cap) *out_overflow_cap = overflow;
        if (out_hard_cap) *out_hard_cap = true;
        if (out_emergency) *out_emergency = true;
        return true;
    }
    return heap_tex_prealloc_should_evict_v3(eff_live_bytes, budget_bytes, req_bytes, now_frame,
                                             last_evict_frame, last_slice_frame, low_yield_streak, out_emergency);
}
