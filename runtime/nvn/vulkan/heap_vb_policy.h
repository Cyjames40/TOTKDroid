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
    HEAP_RING_CHUNK_DEFAULT_MB = 64,      // normal transient ring chunk size
    HEAP_RING_CHUNK_TIGHT_MB = 16,        // transient ring chunk size on low-RAM or <10 GB GPU-placed heap (avoids +192 MB bursts)
    HEAP_RING_KEEP_DEFAULT = 4,           // normal transient ring kept chunk count
    HEAP_RING_KEEP_TIGHT = 2,             // kept chunk count on low-RAM or <10 GB GPU-placed heap (32 MB steady state vs 256 MB)
    HEAP_RING_IDLE_FRAMES_DEFAULT = 300,  // ~10 s at 30 fps
    HEAP_RING_IDLE_FRAMES_TIGHT = 150,    // ~5 s at 30 fps (~2.5 s at 60 fps menus) to reclaim menu bursts promptly
    HEAP_VMA_BLOCK_TIGHT_MB = 32,         // VMA preferredLargeHeapBlockSize on low-RAM or <10 GB GPU-placed heap (vs 256 MB default)
    HEAP_TEX_BUDGET_PLACED_8GB_MB = 320,  // default 320 MB GPU texture/RT cap on <10 GB placed-heap (82% target ~262 MB keeps GameHub alive)
    HEAP_TEX_EVICT_LOW_WATER_PCT = 82,    // budget eviction low-water target (82% of budget: ~262 MB at 320 MB) to avoid cliff thrashing
    HEAP_TEX_EMERGENCY_OVER_MB = 16,      // live_bytes > budget + 16 MB (336 MB) immediately bypasses 90-frame cooldown
    HEAP_TEX_PREALLOC_EVICT_MIN_BYTES = (4 << 20), // >= 4 MB texture/RT alloc while already over budget triggers immediate pre-alloc eviction
    HEAP_TEX_EVICT_COOLDOWN_FRAMES = 90,  // minimum frames between non-emergency general texture budget eviction passes
    HEAP_TEX_EVICT_IDLE_FRAMES_DEFAULT = 150,  // ~5 s at 30 fps (~2.5 s at 60 fps menus) before normal general texture eviction
    HEAP_TEX_EMERGENCY_IDLE_FRAMES = 12,  // fallback emergency idle floor (still fence-completed & non-pinned) during Scope/Map spikes
    HEAP_STALE_RT_IDLE_FRAMES_PLACED_8GB = 60, // ~2 s at 30 fps before trimming stale >512x512 menu/map/scope RTs on <10 GB placed-heap
    HEAP_RELOAD_RT_IDLE_FRAMES = 12,      // prompt stale-RT trim idle floor on [synclag] off save-reload transitions
    HEAP_TEX_DEDICATED_MIN_BYTES = (1 << 20),  // >= 1 MB images get dedicated VkDeviceMemory on tight RAM so eviction releases memory immediately
    HEAP_VC_DEDICATED_MIN_BYTES = (2 << 20),   // >= 2 MB vcache buffers get dedicated VkDeviceMemory on tight RAM to avoid pinning 32 MB image blocks
    HEAP_TEX_SMALL_ICON_MAX_DIM = 512,    // protect small offscreen 3D icon renders (e.g. fused weapon icons <= 512x512) from RT eviction
    HEAP_FONT_ATLAS_MIN_DIM = 1024,       // CPU-written 2D R8 font glyph atlases (fmt 0x1, !gpu_owned, >= 1024x1024)
    HEAP_FONT_ATLAS_HASH_FRAMES = 20,     // periodic full-hash interval (frames) when bound so new pop-up glyphs never stay unseen
    HEAP_PIPE_KEEP_PLACED_8GB = 1500,     // default graphics pipeline cap on <10 GB placed-heap (matches prog_keep)
    HEAP_PIPE_BURST_SLACK = 64,           // overshoot above pipe_keep that triggers immediate burst LRU pruning without waiting 10 s
    HEAP_TEX_PAGEOUT_NONE = 0,            // do not advise/reclaim guest texture pages
    HEAP_TEX_PAGEOUT_KEEP = 1,            // MADV_PAGEOUT (fallback MADV_COLD): move to swap/zram, contents preserved
    HEAP_TEX_PAGEOUT_ZERO = 2,            // MADV_DONTNEED: zero pages (never permitted for ALIAS_BASE or placed HEAP_BASE)
};

// True when a GPU-placed guest heap (~2.1 GB pinned up front) runs on < 10 GB RAM (e.g. 8 GB devices reporting ~7.4 GB).
static inline bool heap_placed_tight_ram(bool gmem_placed, uint64_t total_ram_bytes) {
    return gmem_placed && total_ram_bytes > 0 &&
           total_ram_bytes < ((uint64_t)HEAP_PLACED_LOW_RAM_THRESH_GB << 30);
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
    if (min_ubo_align > 1 && (off % min_ubo_align) != 0) return false;
    if (!is_const_bank && sync_lag_active && !force_all_direct) return false;
    return true;
}

// Whether cbwin (submission-scoped 64 KB UBO snapshot + tiny per-draw row patch buffer) should be active:
//   - Explicit LARECOMP_CB_WINDOW (cbwin_env == 0 or 1) wins when gmem_placed or gcopy_mode is active.
//   - Otherwise enabled automatically on Mali copy mode AND on GPU-placed heap when LARECOMP_HEAP_DIRECT_UBO=1 so
//     inline UpdateUniformBuffer writes stop invalidating and re-uploading 64 KB UBOs on every draw.
static inline bool heap_cbwin_placed_should_enable(int cbwin_env, bool direct_ubo_on, bool gmem_placed,
                                                   bool gcopy_mode, bool mali_prop) {
    if (cbwin_env >= 0) return cbwin_env != 0 && (gmem_placed || gcopy_mode);
    if (gmem_placed && direct_ubo_on) return true;
    return !gmem_placed && gcopy_mode && mali_prop;
}

// Graphics pipeline keep limit (LARECOMP_PIPE_KEEP):
//   - Explicit env var overrides (0 = never evict, >0 = exact cap).
//   - Mali with >= 7 GB RAM (or RAM saving off): 3800.
//   - Non-Adreno, low-RAM, OR < 10 GB placed-heap (placed_tight_ram): 1500 (prevents unbounded Turnip pipeline growth).
//   - 12 GB+ Adreno: 0 (unlimited).
static inline int heap_pipe_keep_limit(bool is_mali, bool is_adreno, bool low_ram, bool placed_tight_ram,
                                       long total_mb, const char *env_val) {
    if (env_val && *env_val) {
        int v = atoi(env_val);
        return v > 0 ? v : 0;
    }
    if (is_mali && (!low_ram || total_mb >= 7000)) return 3800;
    if (!is_adreno || low_ram || placed_tight_ram) return HEAP_PIPE_KEEP_PLACED_8GB;
    return 0;
}

// True when pipe_evict() should run now: immediately on OOM or when live pipelines burst past keep + 64 (so Scope/Map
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

// Transient ring chunk size (LARECOMP_RING_CHUNK_MB overrides when > 0, clamped to 4..256 MB).
// On low-RAM (<= 4 GB) or < 10 GB RAM with GPU-placed guest heap, use 16 MB chunks instead of 64 MB so menu/map
// texture bursts do not spike GPU memory by +192 MB (3 x 64 MB).
static inline uint64_t heap_ring_chunk_size_bytes(bool low_ram, bool placed_tight_ram, long env_chunk_mb) {
    if (env_chunk_mb > 0) {
        long mb = env_chunk_mb < 4 ? 4 : (env_chunk_mb > 256 ? 256 : env_chunk_mb);
        return (uint64_t)mb << 20;
    }
    return (uint64_t)((low_ram || placed_tight_ram) ? HEAP_RING_CHUNK_TIGHT_MB : HEAP_RING_CHUNK_DEFAULT_MB) << 20;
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

// Use dedicated VMA allocations for transient ring chunks on low-RAM or < 10 GB GPU-placed heap so destroying idle
// burst chunks immediately returns VkDeviceMemory to the driver/OS instead of remaining pinned in shared VMA blocks.
static inline bool heap_ring_dedicated_alloc(bool low_ram, bool placed_tight_ram) {
    return low_ram || placed_tight_ram;
}

// VMA preferredLargeHeapBlockSize (LARECOMP_VMA_BLOCK_MB overrides when > 0, clamped to 8..256 MB; 0 = VMA default 256 MB).
// On low-RAM or < 10 GB RAM with GPU-placed guest heap, cap VMA blocks at 32 MB so temporary Purah Pad map, inventory,
// and pause menu allocations cannot grab and permanently pin a 256 MB VMA block.
static inline uint64_t heap_vma_block_size_bytes(bool low_ram, bool placed_tight_ram, long env_block_mb) {
    if (env_block_mb > 0) {
        long mb = env_block_mb < 8 ? 8 : (env_block_mb > 256 ? 256 : env_block_mb);
        return (uint64_t)mb << 20;
    }
    return (low_ram || placed_tight_ram) ? ((uint64_t)HEAP_VMA_BLOCK_TIGHT_MB << 20) : 0ull;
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
//   - Unset/empty: 320 MB on < 10 GB GPU-placed heap (82% target ~262 MB, emergency ceiling 336 MB so Scope/Map bursts
//     never push total gpu mem to 745 MB and kill Samsung GameHub); 0 (disabled) on 12 GB+ or non-placed mode.
//   - Explicit "0" (or <= 0): disabled.
//   - Explicit > 0: cap in MB (clamped to 64..2048 MB), with 82% low-water hysteresis, 90-frame normal cooldown, and
//     +16 MB emergency cooldown bypass.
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

// 82% low-water target for general texture budget eviction (~262 MB at 320 MB budget) so residency drops cleanly below cap.
static inline uint64_t heap_tex_evict_low_water_bytes(uint64_t budget_bytes) {
    return (budget_bytes * (uint64_t)HEAP_TEX_EVICT_LOW_WATER_PCT) / 100ull;
}

// Emergency ceiling (budget + 16 MB): crossing this immediately bypasses the 90-frame cooldown.
static inline uint64_t heap_tex_emergency_ceiling_bytes(uint64_t budget_bytes) {
    return budget_bytes ? budget_bytes + ((uint64_t)HEAP_TEX_EMERGENCY_OVER_MB << 20) : 0ull;
}

// True when general texture budget eviction should run:
//   - Immediately (bypassing the 90-frame cooldown) when live_bytes > budget_bytes + 16 MB (emergency ceiling).
//   - Otherwise when live_bytes > budget_bytes and at least 90 frames have elapsed since last_evict_frame.
static inline bool heap_tex_budget_should_evict_ex(uint64_t live_bytes, uint64_t budget_bytes,
                                                   uint64_t now_frame, uint64_t last_evict_frame,
                                                   bool *out_emergency) {
    if (out_emergency) *out_emergency = false;
    if (!budget_bytes || live_bytes <= budget_bytes) return false;
    bool emergency = live_bytes > heap_tex_emergency_ceiling_bytes(budget_bytes);
    if (out_emergency) *out_emergency = emergency;
    if (emergency) return true;
    if (last_evict_frame && now_frame >= last_evict_frame &&
        now_frame - last_evict_frame < (uint64_t)HEAP_TEX_EVICT_COOLDOWN_FRAMES)
        return false;
    return true;
}

static inline bool heap_tex_budget_should_evict(uint64_t live_bytes, uint64_t budget_bytes,
                                                uint64_t now_frame, uint64_t last_evict_frame) {
    return heap_tex_budget_should_evict_ex(live_bytes, budget_bytes, now_frame, last_evict_frame, NULL);
}

// True before allocating a >= 4 MB texture/RT when live_bytes is already over budget: triggers immediate pre-allocation
// LRU eviction (bypassing cooldown) so back-to-back large Scope/Map textures/RTs reclaim memory before vmaCreateImage.
static inline bool heap_tex_prealloc_should_evict(uint64_t live_bytes, uint64_t budget_bytes, uint64_t req_bytes) {
    return budget_bytes > 0 && req_bytes >= (uint64_t)HEAP_TEX_PREALLOC_EVICT_MIN_BYTES && live_bytes > budget_bytes;
}

// LARECOMP_FONT_ATLAS_HASH (default 1): exempts CPU-written 2D R8 font atlases from low-RAM periodic hash suppression
// (hashing every 20 frames when bound) and protects them from GPU texture budget eviction.
static inline bool heap_font_atlas_hash_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Matches CPU-written 2D R8 font glyph atlases (e.g. TotK's 2048x4096 R8 fmt 0x1 glyph sheet):
// fmt == 0x1 (R8), target == 1 (2D), !gpu_owned, width >= 1024, height >= 1024.
static inline bool heap_tex_is_font_atlas(uint32_t nvn_fmt, uint8_t target, bool gpu_owned,
                                          uint32_t width, uint32_t height) {
    return nvn_fmt == 0x1u && target == 1u && !gpu_owned &&
           width >= (uint32_t)HEAP_FONT_ATLAS_MIN_DIM && height >= (uint32_t)HEAP_FONT_ATLAS_MIN_DIM;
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

// Use dedicated VMA allocations for >= 1 MB textures/RTs on low-RAM or < 10 GB GPU-placed heap so destroying or
// evicting map/inventory/pause textures and render targets immediately calls vkFreeMemory instead of remaining
// pinned inside shared 32 MB VMA blocks alongside long-lived open-world textures.
static inline bool heap_tex_dedicated_alloc(bool low_ram, bool placed_tight_ram, uint64_t est_bytes) {
    return (low_ram || placed_tight_ram) && est_bytes >= (uint64_t)HEAP_TEX_DEDICATED_MIN_BYTES;
}

// Use dedicated VMA allocations for >= 2 MB vcache buffers on low-RAM or < 10 GB GPU-placed heap so buffer-cache
// allocations never pin shared 32 MB texture slabs.
static inline bool heap_vc_dedicated_alloc(bool low_ram, bool placed_tight_ram, uint64_t buf_bytes) {
    return (low_ram || placed_tight_ram) && buf_bytes >= (uint64_t)HEAP_VC_DEDICATED_MIN_BYTES;
}

typedef struct {
    uint64_t alloc_bytes;
    uint64_t last_seq;
    uint64_t last_frame;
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
    bool presented;
    bool pinned;           // currently bound RT, copy-alias, feedback, band, keep_screen, or writeback
    bool has_pending_cpu;  // pending_rgba, WriteTexels rect, or bc_shadow
    bool is_font_atlas;    // CPU-written 2D R8 >=1024x1024 font glyph atlas (strictly protected from eviction)
} HeapTexEvictInfo;

// Lightweight stale menu/map/scope render-target eligibility (LARECOMP_STALE_RT_IDLE_FRAMES):
//   - ONLY evicts GPU-owned render targets (never touches sampled CPU-uploaded textures -> zero open-world thrashing).
//   - Strictly requires non-pinned, non-presented, non-font-atlas, no pending CPU work, last_seq <= done_seq, idle >= idle_frames.
//   - Strictly protects persistent targets (arrays/layers>1, mipmapped/levels>1, 3D/cubemaps/target!=1, unscaled
//     non-depth RS_NONE targets), final composition / loading-screen RS_OUT targets (rs_group == 2), and small
//     offscreen 3D renders (fused weapon icons <= 512x512).
static inline bool heap_stale_rt_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                                uint64_t now_frame, uint64_t idle_frames) {
    if (!t || !idle_frames || !t->has_image || !t->alloc_bytes || !t->gpu_owned) return false;
    if (t->pinned || t->presented || t->has_pending_cpu || t->is_font_atlas) return false;
    if (t->last_seq > done_seq) return false;
    if (now_frame >= t->last_frame && now_frame - t->last_frame < idle_frames) return false;
    if (t->target != 1 || t->levels > 1 || t->layers > 1) return false;
    if (t->rs_group == 2) return false;  // protect RS_OUT (1920x1080 final composition / UI / save-load backdrop RTs)
    if (t->rs_group == 0 && !t->is_depth) return false;
    if (t->width <= HEAP_TEX_SMALL_ICON_MAX_DIM && t->height <= HEAP_TEX_SMALL_ICON_MAX_DIM) return false;
    return true;
}

// Strictly safe eligibility check for LRU texture/RT budget eviction:
//   - Never evicts protected CPU-written 2D R8 font atlases (t->is_font_atlas).
//   - GPU-owned render targets delegate to heap_stale_rt_evict_eligible (same strict icon/RS_OUT/persistent protections).
//   - Sampled CPU-uploaded textures (!gpu_owned): eligible when uploaded, backed by guest RAM, not zero-discarded,
//     non-pinned, fence-completed (last_seq <= done_seq), and idle >= idle_frames.
static inline bool heap_tex_evict_eligible(const HeapTexEvictInfo *t, uint64_t done_seq,
                                           uint64_t now_frame, uint64_t idle_frames) {
    if (!t || !t->has_image || !t->alloc_bytes || t->is_font_atlas) return false;
    if (t->gpu_owned) return heap_stale_rt_evict_eligible(t, done_seq, now_frame, idle_frames);
    if (t->pinned || t->presented || t->has_pending_cpu) return false;
    if (t->last_seq > done_seq) return false;
    if (now_frame >= t->last_frame && now_frame - t->last_frame < idle_frames) return false;
    return t->uploaded && t->has_guest_addr && !t->discarded;
}
