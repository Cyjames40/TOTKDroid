// Unit tests for S22 thermal/stability policies:
//   1. Smart 64-page vc_flush coalescing (vc_coalesce.h: LARECOMP_VC_SMART_COALESCE)
//   2. GPU-bound-only gpufloor auto gating, missed-frame tracking, and thermal ceiling (gpu_floor_smart.h)
//   3. Eco CPU 3-cluster Big+Prime render mask (0xF0) + non-prime bg mask (0x7F) + thermal compile cap (eco_cpu.h)
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "nvn/vulkan/gpu_floor_smart.h"
#include "nvn/vulkan/heap_vb_policy.h"
#include "nvn/vulkan/snap_large.h"
#include "nvn/vulkan/vc_coalesce.h"
#include "platform/android_game_hooks.h"
#include "platform/eco_cpu.h"

typedef struct {
    uint64_t cooled_lo;
    uint64_t cooled_hi;
    int calls;
} MockCooledRange;

static bool mock_has_cooled(uint64_t start_off, uint64_t end_off, void *ctx) {
    MockCooledRange *m = (MockCooledRange *)ctx;
    m->calls++;
    return start_off < m->cooled_hi && end_off > m->cooled_lo;
}

static bool near_f(float a, float b) {
    float d = a - b;
    return d > -1e-5f && d < 1e-5f;
}

typedef struct {
    uint64_t addr[64];
    uint64_t size[64];
    bool live[64];
    int visits;
} MockGcopyTable;

static bool mock_gcopy_drop(uint16_t slot, uint64_t lo, uint64_t hi, void *ctx) {
    MockGcopyTable *m = (MockGcopyTable *)ctx;
    m->visits++;
    if (!m->live[slot]) return true;
    if (heap_ubo_range_overlaps(m->addr[slot], m->size[slot], lo, hi)) {
        m->live[slot] = false;
        return true;
    }
    return false;
}

int main(void) {
    // --- 1. vc_coalesce.h (LARECOMP_VC_SMART_COALESCE) ---
    assert(vc_smart_coalesce_env_on(NULL) == true);
    assert(vc_smart_coalesce_env_on("") == true);
    assert(vc_smart_coalesce_env_on("1") == true);
    assert(vc_smart_coalesce_env_on("0") == false);

    const uint64_t PG = 4096ull;
    const uint64_t GAP = 64ull * PG;
    MockCooledRange cool = {.cooled_lo = 200 * PG, .cooled_hi = 204 * PG, .calls = 0};

    // Overlapping or adjacent ranges always merge, without querying cooled range.
    assert(vc_coalesce_should_merge(100 * PG, 100 * PG, GAP, true, false, mock_has_cooled, &cool) == true);
    assert(vc_coalesce_should_merge(100 * PG, 96 * PG, GAP, true, true, mock_has_cooled, &cool) == true);
    assert(cool.calls == 0);

    // Hot cooldown OFF: merges up to 64 pages, splits past 64 pages, never checks cooled range.
    assert(vc_coalesce_should_merge(100 * PG, 164 * PG, GAP, false, true, mock_has_cooled, &cool) == true);
    assert(vc_coalesce_should_merge(100 * PG, 165 * PG, GAP, false, true, mock_has_cooled, &cool) == false);
    assert(cool.calls == 0);

    // Hot cooldown ON, smart_coalesce OFF (LARECOMP_VC_SMART_COALESCE=0): legacy gap=0 splits any gap > 0.
    assert(vc_coalesce_should_merge(100 * PG, 101 * PG, GAP, true, false, mock_has_cooled, &cool) == false);
    assert(cool.calls == 0);

    // Hot cooldown ON, smart_coalesce ON: merges clean gap <= 64 pages, splits gap containing cooled hot page.
    assert(vc_coalesce_should_merge(100 * PG, 164 * PG, GAP, true, true, mock_has_cooled, &cool) == true);
    assert(cool.calls == 1);
    assert(vc_coalesce_should_merge(190 * PG, 210 * PG, GAP, true, true, mock_has_cooled, &cool) == false);
    assert(cool.calls == 2);
    // Gap strictly > 64 pages splits before querying cooled range.
    assert(vc_coalesce_should_merge(100 * PG, 165 * PG, GAP, true, true, mock_has_cooled, &cool) == false);
    assert(cool.calls == 2);

    // Coalescing gap policy: 64 pages (256 KB) full-heap, 4 pages (16 KB) alias-only, env overrides.
    assert(vc_coalesce_gap_bytes(false, NULL, PG) == 64 * PG);
    assert(vc_coalesce_gap_bytes(true, NULL, PG) == 4 * PG);
    assert(vc_coalesce_gap_bytes(true, "", PG) == 4 * PG);
    assert(vc_coalesce_gap_bytes(true, "0", PG) == 0);
    assert(vc_coalesce_gap_bytes(true, "16", PG) == 16 * PG);
    assert(vc_coalesce_gap_bytes(false, "2048", PG) == 1024 * PG);

    // Write-tracking fault reopen window: 256 KB (64 pages) alias-only, 1024 KB (256 pages) full-heap, env precedence.
    assert(wt_reopen_pages(true, NULL, NULL) == 64);
    assert(wt_reopen_pages(false, NULL, NULL) == 256);
    assert(wt_reopen_pages(true, "128", "512") == 32);    // LARECOMP_WT_REOPEN_KB beats legacy LARECOMP_WT_FAULT_RUN_KB
    assert(wt_reopen_pages(true, NULL, "512") == 128);    // legacy fallback
    assert(wt_reopen_pages(true, "", "512") == 128);
    assert(wt_reopen_pages(true, "0", NULL) == 1);        // clamped to >= 1 page (4 KB)

    // Hot-bypass size cap & draw-start probe window for > cap shared alias pools.
    assert(vc_hot_bypass_max_bytes(NULL) == (4ull << 20));
    assert(vc_hot_bypass_max_bytes("") == (4ull << 20));
    assert(vc_hot_bypass_max_bytes("0") == (4ull << 20));
    assert(vc_hot_bypass_max_bytes("8") == (8ull << 20));
    assert(vc_hot_bypass_max_bytes("128") == (64ull << 20));
    uint64_t plo = 0, psz = 0;
    vc_hot_probe_range(0x10000, 0x200000, 0x50000, 4ull << 20, PG, &plo, &psz);
    assert(plo == 0x10000 && psz == 0x1F0000);            // <= 4 MB probes whole entry
    vc_hot_probe_range(0x100000, 0x1100000, 0x302340, 4ull << 20, PG, &plo, &psz);
    assert(plo == 0x302000 && psz == 2 * PG);             // > 4 MB probes 8 KB draw-start window
    vc_hot_probe_range(0x100000, 0x1100000, 0x10FF000, 4ull << 20, PG, &plo, &psz);
    assert(plo == 0x10FF000 && psz == PG);                // clamped to hi
    vc_hot_probe_range(0x100000, 0x1100000, 0x50000, 4ull << 20, PG, &plo, &psz);
    assert(plo == 0x100000 && psz == 2 * PG);             // out-of-range probe falls back to lo

    // --- 2. gpu_floor_smart.h (LARECOMP_GPUFLOOR_SMART / LARECOMP_GPUFLOOR_MAX_TEMP) ---
    assert(gpufloor_parse_max_temp_mc(NULL, GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 43000);
    assert(gpufloor_parse_max_temp_mc("", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 43000);
    assert(gpufloor_parse_max_temp_mc("43", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 43000);
    assert(gpufloor_parse_max_temp_mc("45000", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 45000);
    assert(gpufloor_parse_max_temp_mc("0", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 0);
    assert(gpufloor_parse_max_temp_mc("-1", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 0);
    assert(gpufloor_parse_max_temp_mc("abc", GPUFLOOR_DEFAULT_MAX_TEMP_MC) == 43000);

    GpuFloorSmart s = {0};
    const uint64_t MS = 1000000ull;
    // Init window at t = 1000 ms, cum_wait = 0.
    assert(!gpufloor_smart_update(&s, 1000 * MS, 0, 38000, 1, 500, 43000));
    assert(!gpufloor_smart_allow_auto(&s));

    // CPU-bound window: 0 ms GPU wait in 500 ms (0% < 5%) -> stays CPU-bound (floor 0).
    assert(!gpufloor_smart_update(&s, 1500 * MS, 0 * MS, 38000, 1, 500, 43000));
    assert(s.gpuwait_pct == 0 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // Still CPU-bound at 8% (40 ms / 500 ms < 10% enter threshold).
    assert(!gpufloor_smart_update(&s, 2000 * MS, 40 * MS, 38000, 1, 500, 43000));
    assert(s.gpuwait_pct == 8 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // GPU-bound window: 50 ms GPU wait in 500 ms (10% >= 10%) -> gentle recovery enters gpu_bound!
    assert(gpufloor_smart_update(&s, 2500 * MS, 90 * MS, 38000, 1, 500, 43000));
    assert(s.gpuwait_pct == 10 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Deadband window: 35 ms in 500 ms (7%, between 5% and 10%) -> holds gpu_bound (no oscillation).
    assert(!gpufloor_smart_update(&s, 3000 * MS, 125 * MS, 39000, 1, 600, 43000));
    assert(s.gpuwait_pct == 7 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Single low window (4% < 5%): still held by 2-window exit hysteresis.
    assert(!gpufloor_smart_update(&s, 3500 * MS, 145 * MS, 39000, 1, 600, 43000));
    assert(s.gpuwait_pct == 4 && s.gpu_bound && s.low_streak == 1);

    // Second consecutive low window (4% < 5%): drops back to CPU-bound (floor 0).
    assert(gpufloor_smart_update(&s, 4000 * MS, 165 * MS, 39000, 1, 600, 43000));
    assert(s.gpuwait_pct == 4 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // S22 thermal 3 (SEVERE) at 39.5 C with gpuwait >= 10% (20%): MUST allow gentle floor recovery (not locked off!).
    assert(gpufloor_smart_update(&s, 4500 * MS, 265 * MS, 39500, 3, 1050, 43000));
    assert(s.gpuwait_pct == 20 && s.gpu_bound && !s.temp_hot && gpufloor_smart_allow_auto(&s));

    // Still allowed at thermal 3 and 41.7 C (< 41.8 C p18 cap).
    assert(!gpufloor_smart_update(&s, 4550 * MS, 265 * MS, 41700, 3, 1050, 43000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // Blocked at thermal 3 once battery reaches 41.8 C (>= 41.8 C p18 cap), stays blocked at 40.8 C (legacy 2 C hysteresis), clears <= 39.8 C.
    assert(gpufloor_smart_update(&s, 4600 * MS, 265 * MS, 41800, 3, 1050, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(!gpufloor_smart_update(&s, 4650 * MS, 265 * MS, 40800, 3, 1050, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(gpufloor_smart_update(&s, 4700 * MS, 265 * MS, 39800, 3, 1050, 43000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // Hard-disable at batt >= 43.0 C even when thermal == 1; cools at <= 41.0 C (2 C hysteresis).
    assert(gpufloor_smart_update(&s, 4750 * MS, 265 * MS, 43000, 1, 700, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(!gpufloor_smart_update(&s, 4800 * MS, 265 * MS, 42000, 1, 700, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(gpufloor_smart_update(&s, 4850 * MS, 265 * MS, 41000, 1, 700, 43000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // Hard-disable at thermal >= 4 (CRITICAL) even at cool battery 38.0 C; clears when thermal drops < 4.
    assert(gpufloor_smart_update(&s, 4900 * MS, 265 * MS, 38000, 4, 1100, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(gpufloor_smart_update(&s, 4950 * MS, 265 * MS, 38000, 3, 1050, 43000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // Missing battery sensor (-1) + thermal 3 falls back safely to temp_hot; clears when thermal < 3 & headroom <= 0.85.
    assert(gpufloor_smart_update(&s, 5000 * MS, 265 * MS, -1, 3, 950, 43000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(!gpufloor_smart_update(&s, 5025 * MS, 265 * MS, -1, 2, 900, 43000));
    assert(s.temp_hot);
    assert(gpufloor_smart_update(&s, 5040 * MS, 265 * MS, -1, 2, 850, 43000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // max_temp_mc == 0 disables both battery and PowerManager thermal ceilings.
    assert(!gpufloor_smart_update(&s, 5050 * MS, 265 * MS, 50000, 4, 1200, 0));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // --- 2b. GpuFloorAuto missed-frame tracking & smart gating order ---
    const uint64_t PERIOD_30 = 33333333ull;
    const uint64_t DT_GOOD = 33000000ull;
    const uint64_t DT_MISS = 42000000ull;  // > 33.33 ms * 1.125 = 37.5 ms
    GpuFloorAuto a = {0};

    // Missed frames while auto_allow == false (CPU-bound / initial 500 ms window) MUST still be counted!
    for (uint64_t f = 1; f <= 8; f++) {
        assert(gpufloor_auto_step(&a, f, DT_MISS, PERIOD_30, false) == false);
    }
    assert(a.misses_total == 8 && !a.boost);

    // Once auto_allow turns true (e.g. GPU wait crosses 20% -> 25%), boost engages immediately on recent misses.
    assert(gpufloor_auto_step(&a, 9, DT_MISS, PERIOD_30, true) == true);
    assert(a.misses_total == 9 && a.boost && a.hold == 300 && a.hold_until == 309);

    // Thermal ceiling / CPU-bound drops boost cleanly without setting dropped_at or escalating hold backoff.
    assert(gpufloor_auto_step(&a, 10, DT_GOOD, PERIOD_30, false) == false);
    assert(!a.boost && a.dropped_at == 0 && a.hold == 300);

    // Cool down while smooth -> stays at floor 0 once recent_bad_until expires.
    for (uint64_t f = 11; f <= 50; f++) {
        assert(gpufloor_auto_step(&a, f, DT_GOOD, PERIOD_30, false) == false);
    }
    assert(gpufloor_auto_step(&a, 51, DT_GOOD, PERIOD_30, true) == false);
    assert(!a.boost);

    // Trigger boost while auto_allow == true, then run 300+ smooth frames -> normal release sets dropped_at.
    for (uint64_t f = 52; f <= 57; f++) gpufloor_auto_step(&a, f, DT_MISS, PERIOD_30, true);
    assert(a.boost && a.hold == 300);
    uint64_t release_f = a.hold_until;
    for (uint64_t f = 58; f < release_f; f++) {
        assert(gpufloor_auto_step(&a, f, DT_GOOD, PERIOD_30, true) == true);
    }
    assert(gpufloor_auto_step(&a, release_f, DT_GOOD, PERIOD_30, true) == false);
    assert(!a.boost && a.dropped_at == release_f);

    // Relapse within 300 frames of normal release -> hold doubles (300 -> 600).
    for (uint64_t f = release_f + 1; f <= release_f + 6; f++) gpufloor_auto_step(&a, f, DT_MISS, PERIOD_30, true);
    assert(a.boost && a.hold == 600);

    // --- 3. eco_cpu.h (LARECOMP_ECO_CPU) ---
    assert(eco_cpu_env_on(NULL) == true);
    assert(eco_cpu_env_on("") == true);
    assert(eco_cpu_env_on("1") == true);
    assert(eco_cpu_env_on("0") == false);

    // Snapdragon 8 Gen 1: 4x 1785.6 MHz + 3x 2496 MHz + 1x 2995.2 MHz
    // -> render (Big+Prime) = 0xF0 (2496..2995 MHz, 4 cores), Big-only = 0x70 (2496 MHz, 3 cores), non-prime bg = 0x7F (7 cores).
    const long s22_freqs[8] = {1785600, 1785600, 1785600, 1785600, 2496000, 2496000, 2496000, 2995200};
    uint64_t mask = 0, big_mask = 0;
    long min_mhz = 0, max_mhz = 0, bmin_mhz = 0, bmax_mhz = 0;
    int cnt = 0, bcnt = 0;
    assert(eco_cpu_render_mask(s22_freqs, 8, &mask, &min_mhz, &max_mhz, &cnt) == true);
    assert(mask == 0xF0ull && min_mhz == 2496 && max_mhz == 2995 && cnt == 4);
    assert(eco_cpu_big_only_mask(s22_freqs, 8, &big_mask, &bmin_mhz, &bmax_mhz, &bcnt) == true);
    assert(big_mask == 0x70ull && bmin_mhz == 2496 && bmax_mhz == 2496 && bcnt == 3);
    assert(eco_cpu_bg_mask(s22_freqs, 8, &mask, &cnt) == true);
    assert(mask == 0x7Full && cnt == 7);

    // Adaptive 0xF0 -> 0x70 thermal render-thread shedding (LARECOMP_ECO_SHED_PRIME):
    assert(eco_cpu_shed_prime_env_on(NULL) == true);
    assert(eco_cpu_shed_prime_env_on("") == true);
    assert(eco_cpu_shed_prime_env_on("1") == true);
    assert(eco_cpu_shed_prime_env_on("0") == false);
    {
        bool shed = false;
        // p24: Cool & S22 thermal 3 below 42.0 C (including 38.6 C/t1, 40.1 C/t3, 41.9 C/t3) holds Big+Prime (0xF0).
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 38600, 1, &shed) == 0xF0ull && !shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40100, 3, &shed) == 0xF0ull && !shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 41900, 3, &shed) == 0xF0ull && !shed);
        // Battery hits 42.0 C -> sheds Prime to 3 Big cores only (0x70).
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 42000, 3, &shed) == 0x70ull && shed);
        // 1.5 C cool-down hysteresis holds 0x70 at 41.5 C, 41.0 C, and 40.6 C.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 41500, 3, &shed) == 0x70ull && shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 41000, 3, &shed) == 0x70ull && shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40600, 3, &shed) == 0x70ull && shed);
        // Cooled to <= 40.5 C with thermal <= 3 -> restores Big+Prime (0xF0).
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40500, 3, &shed) == 0xF0ull && !shed);
        // PowerManager thermal >= 4 (CRITICAL) sheds Prime even when battery is cool.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 38500, 4, &shed) == 0x70ull && shed);
        // Stays on 0x70 while thermal == 4 even at 40.5 C.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40500, 4, &shed) == 0x70ull && shed);
        // Thermal drops to <= 3 while batt <= 40.5 C -> restores 0xF0.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40500, 3, &shed) == 0xF0ull && !shed);
        // Unavailable battery (-1) + thermal 4 sheds, thermal 3 restores; unavailable thermal (-1) + 42.0 C sheds.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, -1, 4, &shed) == 0x70ull && shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, -1, 3, &shed) == 0xF0ull && !shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 42000, -1, &shed) == 0x70ull && shed);
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, true, 40500, -1, &shed) == 0xF0ull && !shed);
        // LARECOMP_ECO_SHED_PRIME=0 disables shedding and keeps 0xF0 even when hot.
        assert(eco_cpu_active_render_mask(0xF0ull, 0x70ull, false, 42500, 4, &shed) == 0xF0ull && !shed);
    }

    // 4-cluster SoC (e.g. Snapdragon 8 Gen 3: 2x little + 2x mid-low + 3x mid-high + 1x prime):
    // -> render selects all non-little clusters = 0xFC (6 cores), Big-only = 0x7C (5 cores), non-prime bg = 0x7F (7 cores).
    const long four_cluster[8] = {2265600, 2265600, 2956800, 2956800, 3148800, 3148800, 3148800, 3302400};
    assert(eco_cpu_render_mask(four_cluster, 8, &mask, &min_mhz, &max_mhz, &cnt) == true);
    assert(mask == 0xFCull && min_mhz == 2956 && max_mhz == 3302 && cnt == 6);
    assert(eco_cpu_big_only_mask(four_cluster, 8, &big_mask, &bmin_mhz, &bmax_mhz, &bcnt) == true);
    assert(big_mask == 0x7Cull && bmin_mhz == 2956 && bmax_mhz == 3148 && bcnt == 5);
    assert(eco_cpu_bg_mask(four_cluster, 8, &mask, &cnt) == true);
    assert(mask == 0x7Full && cnt == 7);

    // 2-cluster SoC (e.g. 6x little + 2x big): returns false (not a 3+ cluster SoC).
    const long two_cluster[8] = {1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 2200000, 2200000};
    assert(eco_cpu_render_mask(two_cluster, 8, &mask, &min_mhz, &max_mhz, &cnt) == false);
    assert(eco_cpu_big_only_mask(two_cluster, 8, &big_mask, &bmin_mhz, &bmax_mhz, &bcnt) == false);
    assert(eco_cpu_bg_mask(two_cluster, 8, &mask, &cnt) == false);

    // Compiler concurrency throttling (p14): capped at 2, stays at 2 while batt < 42.0 C && thermal < 4
    // (Samsung S22 reports SEVERE (3) at ~38.0 C), dropping to 1 only at batt >= 42.0 C, thermal >= 4 (CRITICAL),
    // or fallback headroom >= 0.90 when thermal status is unavailable (< 0).
    bool hot = false;
    assert(eco_cpu_compile_slots(4, 38000, 3, 950, &hot) == 2 && !hot);  // S22 38.0 C + SEVERE (3) + noisy headroom -> stays 2!
    assert(eco_cpu_compile_slots(2, 41900, 3, 950, &hot) == 2 && !hot);  // 41.9 C + SEVERE (3) -> still 2!
    assert(eco_cpu_compile_slots(4, 42000, 3, 700, &hot) == 1 && hot);   // 42.0 C -> drops to 1
    assert(eco_cpu_compile_slots(4, 41500, 3, 700, &hot) == 1 && hot);   // 1 C hysteresis holds 1 worker
    assert(eco_cpu_compile_slots(4, 41000, 3, 950, &hot) == 2 && !hot);  // cooled to 41.0 C + thermal < 4 -> back to 2
    assert(eco_cpu_compile_slots(4, 39000, 4, 700, &hot) == 1 && hot);   // PowerManager CRITICAL (4) drops to 1
    assert(eco_cpu_compile_slots(4, 39000, 4, 500, &hot) == 1 && hot);   // stays 1 while still CRITICAL
    assert(eco_cpu_compile_slots(4, 39000, 3, 950, &hot) == 2 && !hot);  // drops below CRITICAL while temp <= 41.0 C -> back to 2
    assert(eco_cpu_compile_slots(2, 36400, -1, 920, &hot) == 1 && hot);  // fallback when thermal status unavailable (-1)
    assert(eco_cpu_compile_slots(2, 36400, -1, 850, &hot) == 1 && hot);  // fallback headroom > 0.80 holds 1
    assert(eco_cpu_compile_slots(2, 36400, -1, 800, &hot) == 2 && !hot); // fallback headroom <= 0.80 clears
    assert(eco_cpu_compile_slots(1, 35000, 0, 200, &hot) == 1 && !hot);  // respects lower memory/maps cap of 1

    // MemAvailable gate under eco-cpu (p14): keeps 2 workers while MemAvailable >= 700 MB (Turnip) / >= 300 MB (Mali).
    assert(eco_cpu_gate_mem_slots(2, 1050, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 930, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 700, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 699, false, true, 0) == 1);
    assert(eco_cpu_gate_mem_slots(2, 400, true, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 299, true, true, 0) == 1);
    assert(eco_cpu_gate_mem_slots(2, 700, false, true, 750) == 1);      // LARECOMP_GATE_ONE_MB override

    // --- 4. heap_vb_policy.h (LARECOMP_HEAP_DIRECT_VB & LARECOMP_ASYNC_SKIP_BLENDED) ---
    assert(heap_direct_vb_env_on(NULL) == true);
    assert(heap_direct_vb_env_on("") == true);
    assert(heap_direct_vb_env_on("1") == true);
    assert(heap_direct_vb_env_on("0") == false);

    // 8 GB S22 placed heap (vamm budget == 0) enables alias-only vcache; 12 GB+ (vamm > 0) keeps it off.
    assert(heap_alias_vcache_should_enable(true, true, false, false, true, 0) == true);
    assert(heap_alias_vcache_should_enable(false, true, false, false, true, 0) == false);
    assert(heap_alias_vcache_should_enable(true, true, false, false, true, 1024ull << 20) == false);
    assert(heap_alias_vcache_should_enable(true, false, false, false, true, 0) == false);
    assert(heap_alias_vcache_should_enable(true, true, true, false, true, 0) == false);
    assert(heap_alias_vcache_should_enable(true, true, false, true, true, 0) == false);
    assert(heap_alias_vcache_should_enable(true, true, false, false, false, 0) == false);

    // Vertex cache budget: p15 caps 8 GB placed heap at 64 MB (-32 MB GPU VMA); 12 GB placed stays 768 MB; env overrides.
    assert(heap_vc_budget_bytes(true, false, false, 7400ull << 20, 0) == (48ull << 20));
    assert(heap_vc_budget_bytes(true, false, false, 11500ull << 20, 0) == (768ull << 20));
    assert(heap_vc_budget_bytes(false, false, false, 7400ull << 20, 0) == (48ull << 20));
    assert(heap_vc_budget_bytes(false, false, false, 11500ull << 20, 0) == (768ull << 20));
    assert(heap_vc_budget_bytes(true, false, true, 960ull << 20, 0) == (48ull << 20));
    assert(heap_vc_budget_bytes(true, false, true, 480ull << 20, 0) == (40ull << 20));
    assert(heap_vc_budget_bytes(true, false, false, 7400ull << 20, 384) == (384ull << 20));

    // Non-blocking async skip for blended no-depth VFX draws (LARECOMP_ASYNC_SKIP_BLENDED).
    assert(async_skip_blended_mode_parse(NULL) == 1);
    assert(async_skip_blended_mode_parse("") == 1);
    assert(async_skip_blended_mode_parse("0") == 0);
    assert(async_skip_blended_mode_parse("1") == 1);
    assert(async_skip_blended_mode_parse("2") == 2);
    // Strict targets (persistent/one-off/small-offscreen) NEVER skip, even in mode 2.
    assert(async_skip_nodepth_allow(1, true, true, true) == false);
    assert(async_skip_nodepth_allow(2, true, true, true) == false);
    // Mode 1 (safe default): blended no-depth draws skip 1 frame; opaque full-screen composites still wait.
    assert(async_skip_nodepth_allow(1, false, true, true) == true);
    assert(async_skip_nodepth_allow(1, false, true, false) == false);
    assert(async_skip_nodepth_allow(1, false, false, true) == false);
    // Mode 0: never relaxes wait_no_depth; Mode 2: skips both blended and opaque non-strict no-depth draws.
    assert(async_skip_nodepth_allow(0, false, true, true) == false);
    assert(async_skip_nodepth_allow(2, false, true, false) == true);

    // Program cache keep limit (p16: 1200 default on placed-heap -> 1080 gentle target; 1000 legacy).
    assert(heap_prog_keep_limit(1800, true, NULL) == 1000);
    assert(heap_prog_keep_limit(1800, true, "") == 1000);
    assert(heap_prog_keep_limit(1800, false, NULL) == 1000);
    assert(heap_prog_keep_limit(0, true, NULL) == 0);
    assert(heap_prog_keep_limit(1800, true, "0") == 0);
    assert(heap_prog_keep_limit(1800, true, "2000") == 2000);
    assert(heap_prog_evict_target_count(1200) == 1080);
    assert(heap_prog_evict_target_count(1250) == 1125);
    assert(heap_prog_evict_target_count(1000) == 900);
    assert(heap_prog_evict_target_count(0) == 0);

    // --- 4b. Placed-heap 8 GB transient ring & VMA block policy (Purah Pad map / inventory / pause menu spike fix) ---
    assert(heap_placed_tight_ram(true, 7400ull << 20) == true);       // 8 GB phone with placed heap
    assert(heap_placed_tight_ram(true, 11233ull << 20) == false);     // 12 GB phone with placed heap
    assert(heap_placed_tight_ram(false, 7400ull << 20) == false);     // 8 GB phone without placed heap
    assert(heap_placed_tight_ram(true, 0) == false);                  // unknown RAM

    // Chunk size: 8 MB on <=8 GB tight RAM (p26), 16 MB on non-8GB low_ram, 64 MB on 12 GB+; env overrides & clamps.
    assert(heap_ring_chunk_size_bytes(false, true, 0) == (8ull << 20));
    assert(heap_ring_chunk_size_bytes(true, true, 0) == (8ull << 20));
    assert(heap_ring_chunk_size_bytes(true, false, 0) == (16ull << 20));
    assert(heap_ring_chunk_size_bytes(false, false, 0) == (64ull << 20));
    assert(heap_ring_chunk_size_bytes(false, true, 32) == (32ull << 20));
    assert(heap_ring_chunk_size_bytes(false, true, 1) == (4ull << 20));
    assert(heap_ring_chunk_size_bytes(false, true, 512) == (256ull << 20));

    // Kept chunks: 2 (32 MB steady state) on low_ram or <10 GB placed-heap vs 4 (256 MB) default; env overrides & clamps.
    assert(heap_ring_keep_count(false, true, 0) == 2);
    assert(heap_ring_keep_count(true, false, 0) == 2);
    assert(heap_ring_keep_count(false, false, 0) == 4);
    assert(heap_ring_keep_count(false, true, 3) == 3);
    assert(heap_ring_keep_count(false, true, 99) == 16);

    // Idle retirement frames: 150 (~5 s at 30 fps) on tight RAM vs 300 (~10 s) default; env overrides & clamps.
    assert(heap_ring_idle_frames(false, true, 0) == 150);
    assert(heap_ring_idle_frames(true, false, 0) == 150);
    assert(heap_ring_idle_frames(false, false, 0) == 300);
    assert(heap_ring_idle_frames(false, true, 10) == 30);
    assert(heap_ring_idle_frames(false, true, 240) == 240);
    assert(heap_ring_idle_frames(false, true, 99999) == 3600);

    // Dedicated VMA allocations & 1 MB VMA block cap (p23) on <=8 GB tight RAM (2 MB on non-8GB low_ram, 0 = 256 MB default).
    assert(heap_ring_dedicated_alloc(false, true) == true);
    assert(heap_ring_dedicated_alloc(true, false) == true);
    assert(heap_ring_dedicated_alloc(false, false) == false);
    assert(heap_vma_block_size_bytes(false, true, 0) == (1ull << 20));
    assert(heap_vma_block_size_bytes(true, true, 0) == (1ull << 20));
    assert(heap_vma_block_size_bytes(true, false, 0) == (2ull << 20));
    assert(heap_vma_block_size_bytes(false, false, 0) == 0);
    assert(heap_vma_block_size_bytes(false, true, 64) == (64ull << 20));
    assert(heap_vma_block_size_bytes(false, true, 1) == (1ull << 20));
    assert(heap_vma_block_size_bytes(false, true, 2) == (2ull << 20));
    assert(heap_vma_block_size_bytes(false, true, 1024) == (256ull << 20));

    // Retirement predicate: active / in-flight never retired; >keep or oversized retired once idle; reboot wrap safe.
    const uint64_t MB = 1ull << 20;
    assert(heap_ring_should_retire_chunk(4, 2, 16 * MB, 16 * MB, true, 10, 20, 100, 300, 150) == false);   // active
    assert(heap_ring_should_retire_chunk(4, 2, 16 * MB, 16 * MB, false, 25, 20, 100, 300, 150) == false);  // in-flight
    assert(heap_ring_should_retire_chunk(4, 2, 16 * MB, 16 * MB, false, 10, 20, 100, 249, 150) == false);  // idle < 150
    assert(heap_ring_should_retire_chunk(4, 2, 16 * MB, 16 * MB, false, 10, 20, 100, 250, 150) == true);   // >keep & idle
    assert(heap_ring_should_retire_chunk(2, 2, 16 * MB, 16 * MB, false, 10, 20, 100, 500, 150) == false);  // <=keep & normal
    assert(heap_ring_should_retire_chunk(2, 2, 48 * MB, 16 * MB, false, 10, 20, 100, 250, 150) == true);   // oversized & idle
    assert(heap_ring_should_retire_chunk(3, 2, 16 * MB, 16 * MB, false, 10, 20, 500, 10, 150) == true);    // reboot reset

    // Chunk picking: prefers normal chunk over oversized chunk; spawns normal chunk when <=keep so oversized retires.
    {
        uint64_t sz2[2] = {16 * MB, 48 * MB};
        uint64_t sq2[2] = {10, 9};
        // Only oversized chunk 1 is free and nchunks (2) <= keep (2) -> return -1 to allocate a normal 16 MB chunk.
        assert(heap_ring_pick_chunk(2, 0, 2, 4096, 16 * MB, 10, sz2, sq2) == -1);
        // Oversized request (32 MB) still reuses oversized chunk 1.
        assert(heap_ring_pick_chunk(2, 0, 2, 32 * MB, 16 * MB, 10, sz2, sq2) == 1);

        uint64_t sz3[3] = {16 * MB, 48 * MB, 16 * MB};
        uint64_t sq3[3] = {12, 9, 10};
        // Normal chunk 2 is free -> prefers normal chunk 2 over oversized chunk 1 (leaving chunk 1 to age out).
        assert(heap_ring_pick_chunk(3, 0, 2, 4096, 16 * MB, 11, sz3, sq3) == 2);
        // If normal chunk 2 is still in-flight (seq 12 > done 11) and nchunks (3) > keep (2), reuse chunk 1 temporarily.
        sq3[2] = 12;
        assert(heap_ring_pick_chunk(3, 0, 2, 4096, 16 * MB, 11, sz3, sq3) == 1);
    }

    // End-to-end simulation of a Purah Pad map / inventory / pause menu burst on 8 GB placed heap:
    // 5 chunks active during burst (4 x 8 MB + 1 x 16 MB oversized = 48 MB peak, vs 256+ MB legacy),
    // retiring cleanly back to 2 x 8 MB = 16 MB (0 permanent retention) after closing the menu.
    {
        uint64_t csize = heap_ring_chunk_size_bytes(false, true, 0);
        int keep = heap_ring_keep_count(false, true, 0);
        uint64_t idle = heap_ring_idle_frames(false, true, 0);
        assert(csize == 8 * MB && keep == 2 && idle == 150);
        struct { uint64_t size, seq, frame; } sim[8] = {
            {8 * MB, 100, 1000}, {16 * MB, 101, 1001}, {8 * MB, 102, 1002},
            {8 * MB, 103, 1003}, {8 * MB, 104, 1004},
        };
        int n = 5, act = 0;
        // 150 frames later (menu closed, GPU caught up to seq 104): chunks 2,3,4 (>keep) and chunk 1 (oversized) retire,
        // leaving 2 normal chunks once a second 8 MB chunk is used (or 1 active + 1 kept = 16 MB max).
        uint64_t now = 1200, done = 104;
        for (int i = n - 1; i >= 0; i--) {
            if (!heap_ring_should_retire_chunk(n, keep, sim[i].size, csize, i == act, sim[i].seq, done, sim[i].frame, now, idle))
                continue;
            sim[i] = sim[--n];
            if (act == n) act = i;
        }
        // Only active chunk 0 (8 MB) remains because chunks 2..4 were >keep and chunk 1 was oversized (16 MB > 8 MB).
        assert(n == 1 && sim[0].size == 8 * MB);
    }

    // --- 4c. Placed-heap 8 GB alias guest texture pageout (LARECOMP_ALIAS_TEX_PAGEOUT) ---
    assert(heap_alias_tex_pageout_env_on(NULL) == true);
    assert(heap_alias_tex_pageout_env_on("") == true);
    assert(heap_alias_tex_pageout_env_on("1") == true);
    assert(heap_alias_tex_pageout_env_on("0") == false);
    {
        const uint64_t ALIAS_LO = 0x200000000ull, ALIAS_SZ = 0x100000000ull;
        const uint64_t HEAP_LO  = 0x340000000ull, HEAP_SZ  = 0x0D0000000ull;
        // Placed-heap mode: ALIAS_BASE textures get MADV_PAGEOUT (KEEP), NEVER MADV_DONTNEED (ZERO).
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 1, false) == HEAP_TEX_PAGEOUT_KEEP);
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 0, false) == HEAP_TEX_PAGEOUT_KEEP);  // even with vk_low_ram off
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 2, false) == HEAP_TEX_PAGEOUT_KEEP);  // NEVER DONTNEED for alias!
        // LARECOMP_ALIAS_TEX_PAGEOUT=0 or LARECOMP_TEX_DISCARD=0 disables alias pageout.
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, false, 1, false) == HEAP_TEX_PAGEOUT_NONE);
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 0, true) == HEAP_TEX_PAGEOUT_NONE);
        // GPU-placed vk_vamm alias chunk (12 GB+ phones) MUST be skipped.
        assert(heap_tex_pageout_kind(ALIAS_LO + (1536ull << 20), 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, true, true, 1, false) == HEAP_TEX_PAGEOUT_NONE);
        // GPU-placed HEAP_BASE (0x340000000+) MUST ALWAYS be skipped in placed-heap mode.
        assert(heap_tex_pageout_kind(HEAP_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 1, false) == HEAP_TEX_PAGEOUT_NONE);
        assert(heap_tex_pageout_kind(HEAP_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 2, false) == HEAP_TEX_PAGEOUT_NONE);
        // Copy mode (heap_placed == false): preserves legacy HEAP_BASE discard modes 0/1/2, and alias stays KEEP.
        assert(heap_tex_pageout_kind(HEAP_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     false, false, true, 1, false) == HEAP_TEX_PAGEOUT_KEEP);
        assert(heap_tex_pageout_kind(HEAP_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     false, false, true, 2, false) == HEAP_TEX_PAGEOUT_ZERO);
        assert(heap_tex_pageout_kind(HEAP_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     false, false, true, 0, false) == HEAP_TEX_PAGEOUT_NONE);
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     false, false, true, 2, false) == HEAP_TEX_PAGEOUT_KEEP);
        assert(heap_tex_pageout_kind(ALIAS_LO + 0x100000, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     false, false, true, 0, false) == HEAP_TEX_PAGEOUT_NONE);
        // Boundary/out-of-range/overflow addresses MUST be skipped.
        assert(heap_tex_pageout_kind(ALIAS_LO + ALIAS_SZ - 4096, 8192, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 1, false) == HEAP_TEX_PAGEOUT_NONE);
        assert(heap_tex_pageout_kind(0x100000000ull, 4 * MB, ALIAS_LO, ALIAS_SZ, HEAP_LO, HEAP_SZ,
                                     true, false, true, 1, false) == HEAP_TEX_PAGEOUT_NONE);
    }

    // --- 4d. Placed-heap 285 MB texture budget (p16), 82% low-water, 45f emergency / 90f low-yield backoff, & stale RT trimmer ---
    // General budget: default 285 MB on <10 GB placed-heap (-45 MB vs p14's 330 MB; proactive 260 -> 245 MB, emergency > 301 MB);
    // 0 (OFF) on >=10 GB or non-placed unless LARECOMP_TEX_BUDGET_MB opts in.
    assert(heap_tex_budget_bytes(true, NULL) == (285ull << 20));
    assert(heap_tex_budget_bytes(true, "") == (285ull << 20));
    assert(heap_tex_budget_bytes(false, NULL) == 0);
    assert(heap_tex_budget_bytes(true, "0") == 0);
    assert(heap_tex_budget_bytes(true, "-1") == 0);
    assert(heap_tex_budget_bytes(true, "32") == (64ull << 20));      // clamped >= 64 MB
    assert(heap_tex_budget_bytes(false, "340") == (340ull << 20));   // explicit opt-in on any device
    assert(heap_tex_budget_bytes(true, "9999") == (2048ull << 20));  // clamped <= 2048 MB

    // Budget 82% low-water target (~295.2 MB at 360 MB), 90-frame normal cooldown, 45-frame emergency cooldown,
    // 90-frame low-yield (< 4 MB freed) backoff, & cooldown-gated pre-alloc eviction.
    assert(heap_tex_evict_low_water_bytes(400 * MB) == 328 * MB);
    assert(heap_tex_evict_low_water_bytes(360 * MB) == (360 * MB * 82) / 100);
    assert(heap_tex_emergency_ceiling_bytes(0) == 0);
    assert(heap_tex_emergency_ceiling_bytes(360 * MB) == 376 * MB);
    assert(heap_tex_evict_cooldown_frames(false, false) == 90);
    assert(heap_tex_evict_cooldown_frames(true, false) == 45);
    assert(heap_tex_evict_cooldown_frames(true, true) == 90);
    assert(heap_tex_evict_cooldown_frames(false, true) == 90);
    assert(heap_tex_budget_should_evict(380 * MB, 0, 500, 0) == false);          // disabled
    assert(heap_tex_budget_should_evict(360 * MB, 360 * MB, 500, 0) == false);   // not above budget
    assert(heap_tex_budget_should_evict(361 * MB, 360 * MB, 500, 0) == true);    // first trigger
    assert(heap_tex_budget_should_evict(376 * MB, 360 * MB, 589, 500) == false); // <= budget + 16 MB respects 90-frame cooldown
    assert(heap_tex_budget_should_evict(376 * MB, 360 * MB, 590, 500) == true);  // cooldown elapsed (>= 90)
    assert(heap_tex_budget_should_evict(361 * MB, 360 * MB, 10, 500) == true);   // reboot frame wrap
    {
        bool emerg = true;
        // Emergency (> 376 MB) MUST still enforce a minimum 45-frame cooldown (prevents 52+ 0 MB microdip storm)!
        assert(heap_tex_budget_should_evict_cooldown(376 * MB + 1, 360 * MB, 501, 500, false, &emerg) == false && emerg);
        assert(heap_tex_budget_should_evict_cooldown(376 * MB + 1, 360 * MB, 544, 500, false, &emerg) == false && emerg);
        assert(heap_tex_budget_should_evict_cooldown(376 * MB + 1, 360 * MB, 545, 500, false, &emerg) == true && emerg);
        // Low-yield (< 4 MB freed) previous pass enforces a 90-frame backoff even while > budget + 16 MB!
        assert(heap_tex_budget_should_evict_cooldown(390 * MB, 360 * MB, 545, 500, true, &emerg) == false && emerg);
        assert(heap_tex_budget_should_evict_cooldown(390 * MB, 360 * MB, 589, 500, true, &emerg) == false && emerg);
        assert(heap_tex_budget_should_evict_cooldown(390 * MB, 360 * MB, 590, 500, true, &emerg) == true && emerg);
        // Reboot frame wrap clears cooldown safely.
        assert(heap_tex_budget_should_evict_cooldown(390 * MB, 360 * MB, 5, 500, true, &emerg) == true && emerg);
    }
    // Pre-allocation eviction before >= 4 MB texture/RT creation when live + req exceeds budget:
    //   - Respects 45f cooldown when <= budget + 16 MB, and 90f backoff whenever prev_low_yield is true.
    //   - Bypasses 45f cooldown when !prev_low_yield and live + req > budget + 16 MB (emergency ceiling),
    //     while rejecting redundant same-frame scans (now_frame == last_evict_frame).
    //   - < 4 MB menu/equipment textures/RTs never trigger emergency prealloc purges!
    assert(heap_tex_prealloc_should_evict_ex(361 * MB, 360 * MB, 4 * MB, 500, 0, false) == true);
    assert(heap_tex_prealloc_should_evict_ex(361 * MB, 360 * MB, 4 * MB, 544, 500, false) == false); // <= 376 MB: 45f cooldown
    assert(heap_tex_prealloc_should_evict_ex(361 * MB, 360 * MB, 4 * MB, 545, 500, false) == true);
    assert(heap_tex_prealloc_should_evict_ex(375 * MB, 360 * MB, 4 * MB, 501, 500, false) == true);  // 379 MB > 376 MB bypasses 45f
    assert(heap_tex_prealloc_should_evict_ex(375 * MB, 360 * MB, 4 * MB, 500, 500, false) == false); // same-frame dedup guard
    assert(heap_tex_prealloc_should_evict_ex(375 * MB, 360 * MB, 4 * MB, 545, 500, true) == false);  // prev_low_yield enforces 90f even > 376 MB
    assert(heap_tex_prealloc_should_evict_ex(361 * MB, 360 * MB, 4 * MB, 589, 500, true) == false);  // 90f low-yield backoff
    assert(heap_tex_prealloc_should_evict_ex(361 * MB, 360 * MB, 4 * MB, 590, 500, true) == true);
    assert(heap_tex_prealloc_should_evict(356 * MB, 360 * MB, 4 * MB) == false);  // 360 MB not over budget yet
    assert(heap_tex_prealloc_should_evict(357 * MB, 360 * MB, 4 * MB) == true);   // 361 MB > 360 MB with >= 4 MB req
    assert(heap_tex_prealloc_should_evict(390 * MB, 360 * MB, 3 * MB) == false);  // < 4 MB skips pre-alloc pass (no menu purges)
    assert(heap_tex_prealloc_should_evict(390 * MB, 360 * MB, 1 * MB) == false);
    assert(heap_tex_prealloc_should_evict(390 * MB, 0, 16 * MB) == false);        // budget disabled

    // Stale menu/map/scope RT trimmer (LARECOMP_STALE_RT_IDLE_FRAMES): default 60 on <10 GB placed-heap, 0 elsewhere.
    assert(heap_stale_rt_idle_frames(true, NULL) == 60);
    assert(heap_stale_rt_idle_frames(true, "") == 60);
    assert(heap_stale_rt_idle_frames(false, NULL) == 0);
    assert(heap_stale_rt_idle_frames(true, "0") == 0);
    assert(heap_stale_rt_idle_frames(true, "-5") == 0);
    assert(heap_stale_rt_idle_frames(true, "10") == 30);
    assert(heap_stale_rt_idle_frames(false, "90") == 90);
    assert(heap_stale_rt_idle_frames(true, "9999") == 3600);

    // Eviction idle window (LARECOMP_TEX_EVICT_IDLE_FRAMES): default 150 frames (~5 s), clamped 30..3600.
    assert(heap_tex_evict_idle_frames(NULL) == 150);
    assert(heap_tex_evict_idle_frames("") == 150);
    assert(heap_tex_evict_idle_frames("10") == 30);
    assert(heap_tex_evict_idle_frames("180") == 180);
    assert(heap_tex_evict_idle_frames("9999") == 3600);

    // Dedicated VMA slabs for >= 256 KB sampled textures, > 2 MB RTs (<= 2 MB transient UI/blur RTs stay in VMA blocks),
    // >= 256 KB vcache, and 16 MB wb_buf (LARECOMP_WB_MB) on <10 GB placed-heap.
    assert(heap_tex_dedicated_alloc(false, true, 256 * 1024) == true);
    assert(heap_tex_dedicated_alloc(false, true, 128 * 1024) == false);
    assert(heap_tex_dedicated_alloc_ex(false, true, true, 128 * 1024) == false);   // <= 2 MB RT stays in VMA block
    assert(heap_tex_dedicated_alloc_ex(false, true, true, 1 * MB) == false);       // <= 2 MB UI/blur RT stays in VMA block
    assert(heap_tex_dedicated_alloc_ex(false, true, true, 2 * MB) == false);       // exact 2 MB RT stays in VMA block
    assert(heap_tex_dedicated_alloc_ex(false, true, true, 2 * MB + 1) == true);    // > 2 MB RT gets dedicated alloc
    assert(heap_tex_dedicated_alloc_ex(false, true, true, 4 * MB) == true);        // > 2 MB RT gets dedicated alloc
    assert(heap_tex_dedicated_alloc_ex(false, false, true, 8 * MB) == false);      // 12 GB+ non-tight RAM stays suballocated
    assert(heap_tex_dedicated_alloc(true, false, 4 * MB) == true);
    assert(heap_tex_dedicated_alloc(false, false, 8 * MB) == false);
    assert(heap_vc_dedicated_alloc(false, true, 256 * 1024) == true);
    assert(heap_vc_dedicated_alloc(false, true, 128 * 1024) == false);
    assert(heap_vc_dedicated_alloc(false, false, 16 * MB) == false);
    assert(HEAP_WB_SMALL_SLOTS == 256);
    assert(heap_wb_med_slots(true) == 48);              // p20: 48 x 64 KB = 3.0 MB on <=8 GB (BOTH modes)
    assert(heap_wb_med_slots(false) == 96);             // 96 x 64 KB = 6.0 MB on 12 GB+
    assert(HEAP_WB_LARGE_SLOT_BYTES == (320 << 10));    // 320 KB large slots (covers 260x260 terrain tiles)
    assert(heap_wb_large_slots(true) == 24);            // p20: 24 x 320 KB = 7.5 MB on <=8 GB (24+8=32 terrain tile slots)
    assert(heap_wb_large_slots(false) == 64);           // 64 x 320 KB = 20.0 MB on 12 GB+
    assert(heap_wb_big_slots(true, NULL) == 8);         // p20: 1 + 3 + 7.5 + 8 = 19.5 MiB exact on <=8 GB (2x big slots vs p19!)
    assert(heap_wb_big_slots(true, "") == 8);
    assert(heap_wb_big_slots(false, NULL) == 12);       // 1 + 6 + 20 + 12 = 39.0 MB exact on 12 GB+
    assert(heap_wb_big_slots(true, "24") == 24);        // LARECOMP_WB_MB override
    assert(heap_wb_big_slots(true, "1") == 4);          // clamped >= 4
    assert(heap_wb_big_slots(true, "200") == 64);       // clamped <= 64

    // Stale menu/map/scope RT-only trimmer & opt-in LRU eviction eligibility:
    {
        // 1. Sampled open-world / map texture (4 MB, CPU-uploaded):
        //    - NEVER evicted by stale RT trimmer (zero open-world thrashing!).
        //    - Eligible ONLY under opt-in general budget eviction (heap_tex_evict_eligible) once idle >= 150.
        HeapTexEvictInfo map_tile = {
            .alloc_bytes = 4 * MB, .last_seq = 50, .last_frame = 100,
            .width = 2048, .height = 2048, .levels = 11, .layers = 1, .target = 1, .rs_group = 0,
            .has_image = true, .gpu_owned = false, .uploaded = true, .discarded = false,
            .has_guest_addr = true, .is_depth = false, .presented = false, .pinned = false, .has_pending_cpu = false,
        };
        assert(heap_stale_rt_evict_eligible(&map_tile, 50, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&map_tile, 50, 250, 150) == true);
        // Still in-flight (last_seq 51 > done 50) -> BLOCKED.
        map_tile.last_seq = 51;
        assert(heap_tex_evict_eligible(&map_tile, 50, 250, 150) == false);
        map_tile.last_seq = 50;
        // Too recent (idle 149 < 150) -> BLOCKED.
        assert(heap_tex_evict_eligible(&map_tile, 50, 249, 150) == false);
        // Guest bytes zero-discarded (MADV_DONTNEED) -> BLOCKED (cannot safely re-upload).
        map_tile.discarded = true;
        assert(heap_tex_evict_eligible(&map_tile, 50, 250, 150) == false);
        map_tile.discarded = false;
        // Pinned or pending CPU update -> BLOCKED.
        map_tile.pinned = true;
        assert(heap_tex_evict_eligible(&map_tile, 50, 250, 150) == false);
        map_tile.pinned = false;
        map_tile.has_pending_cpu = true;
        assert(heap_tex_evict_eligible(&map_tile, 50, 250, 150) == false);
        map_tile.has_pending_cpu = false;

        // 2. Stale Inventory/Map/Scope 16:9 scaled render target (1280x720 RS_SCENE, 8 MB):
        //    - Trimmed once idle >= 60 frames and last_seq <= done_seq; blocked at 59 frames or in-flight.
        HeapTexEvictInfo menu_rt = {
            .alloc_bytes = 8 * MB, .last_seq = 40, .last_frame = 100,
            .width = 1280, .height = 720, .levels = 1, .layers = 1, .target = 1, .rs_group = 1,
            .has_image = true, .gpu_owned = true, .uploaded = false, .discarded = false,
            .has_guest_addr = true, .is_depth = false, .presented = false, .pinned = false, .has_pending_cpu = false,
        };
        assert(heap_stale_rt_evict_eligible(&menu_rt, 50, 159, 60) == false);  // idle 59 < 60
        assert(heap_stale_rt_evict_eligible(&menu_rt, 39, 160, 60) == false);  // last_seq 40 > done 39
        assert(heap_stale_rt_evict_eligible(&menu_rt, 40, 160, 60) == true);   // idle 60, done -> TRIMMED!
        assert(heap_stale_rt_evict_eligible(&menu_rt, 50, 160, 0) == false);   // trimmer disabled (0)
        assert(heap_tex_evict_eligible(&menu_rt, 50, 250, 150) == true);
        // Currently bound/pinned RT -> BLOCKED.
        menu_rt.pinned = true;
        assert(heap_stale_rt_evict_eligible(&menu_rt, 50, 250, 60) == false);
        assert(heap_tex_evict_eligible(&menu_rt, 50, 250, 150) == false);
        menu_rt.pinned = false;
        // Presented swapchain target -> BLOCKED.
        menu_rt.presented = true;
        assert(heap_stale_rt_evict_eligible(&menu_rt, 50, 250, 60) == false);
        assert(heap_tex_evict_eligible(&menu_rt, 50, 250, 150) == false);
        menu_rt.presented = false;

        // 2b. <= 4 MB UI/blur RT keeps 300-frame (~10 s) idle grace for D-pad quick-switch reuse,
        //     while reload/emergency trims (12f) still work promptly.
        HeapTexEvictInfo ui_blur_rt = menu_rt;
        ui_blur_rt.alloc_bytes = 4 * MB;
        assert(heap_stale_rt_effective_idle(4 * MB, false, 60) == 300);
        assert(heap_stale_rt_effective_idle(2 * MB, false, 60) == 300);
        assert(heap_stale_rt_effective_idle(4 * MB + 1, false, 60) == 60);
        assert(heap_stale_rt_effective_idle(2 * MB, true, 60) == 60);
        assert(heap_stale_rt_effective_idle(2 * MB, false, 12) == 12);
        assert(heap_stale_rt_evict_eligible(&ui_blur_rt, 50, 160, 60) == false);  // 60 < 300 -> kept warm!
        assert(heap_stale_rt_evict_eligible(&ui_blur_rt, 50, 399, 60) == false);  // 299 < 300 -> kept warm!
        assert(heap_stale_rt_evict_eligible(&ui_blur_rt, 50, 400, 60) == true);   // 300 >= 300 -> trimmed!
        assert(heap_stale_rt_evict_eligible(&ui_blur_rt, 50, 112, 12) == true);   // reload/emergency 12f -> trimmed!

        // 3. Stale large depth target (1600x900 D32S8, RS_NONE, idle 60 frames) -> ELIGIBLE.
        HeapTexEvictInfo depth_rt = menu_rt;
        depth_rt.rs_group = 0; depth_rt.is_depth = true; depth_rt.width = 1600; depth_rt.height = 900;
        assert(heap_stale_rt_evict_eligible(&depth_rt, 50, 160, 60) == true);
        assert(heap_tex_evict_eligible(&depth_rt, 50, 250, 150) == true);

        // 4. Fused weapon / shield offscreen 3D icon (256x256 or 512x512, gpu_owned, RS_NONE) -> STRICTLY PROTECTED!
        HeapTexEvictInfo fused_icon = {
            .alloc_bytes = 1 * MB, .last_seq = 10, .last_frame = 50,
            .width = 256, .height = 256, .levels = 1, .layers = 1, .target = 1, .rs_group = 0,
            .has_image = true, .gpu_owned = true, .uploaded = false, .discarded = false,
            .has_guest_addr = true, .is_depth = false, .presented = false, .pinned = false, .has_pending_cpu = false,
        };
        assert(heap_stale_rt_evict_eligible(&fused_icon, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&fused_icon, 100, 5000, 150) == false);
        fused_icon.width = 512; fused_icon.height = 512;
        assert(heap_stale_rt_evict_eligible(&fused_icon, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&fused_icon, 100, 5000, 150) == false);
        // Even a small 512x512 depth buffer (e.g. icon/shadow depth) is protected by <= 512 check.
        fused_icon.is_depth = true;
        assert(heap_stale_rt_evict_eligible(&fused_icon, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&fused_icon, 100, 5000, 150) == false);

        // 5. Persistent terrain height array (1024x1024x8, layers=8), mipmapped, 3D/cubemap, and unscaled non-depth -> STRICTLY PROTECTED!
        HeapTexEvictInfo terrain_arr = menu_rt;
        terrain_arr.layers = 8;
        assert(heap_stale_rt_evict_eligible(&terrain_arr, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&terrain_arr, 100, 5000, 150) == false);
        HeapTexEvictInfo mip_rt = menu_rt;
        mip_rt.levels = 5;
        assert(heap_stale_rt_evict_eligible(&mip_rt, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&mip_rt, 100, 5000, 150) == false);
        HeapTexEvictInfo lut3d = menu_rt;
        lut3d.target = 2;
        assert(heap_stale_rt_evict_eligible(&lut3d, 100, 5000, 60) == false);
        assert(heap_tex_evict_eligible(&lut3d, 100, 5000, 150) == false);
        HeapTexEvictInfo unscaled_persistent = menu_rt;
        unscaled_persistent.rs_group = 0; unscaled_persistent.is_depth = false;
        assert(heap_stale_rt_evict_eligible(&unscaled_persistent, 100, 5000, 60) == false);
    }

    // --- 5. snap_large.h (LARECOMP_INPLACE_HOLD hysteresis) ---
    assert(snap_large_hold_parse(NULL) == 30);
    assert(snap_large_hold_parse("") == 30);
    assert(snap_large_hold_parse("0") == 0);
    assert(snap_large_hold_parse("15") == 15);
    assert(snap_large_hold_parse("9999") == SNAP_LARGE_HOLD_MAX);

    SnapLarge sl = {0};
    // Open-world frame 100: reaches 8 large draws -> enters busy (in-place mode) on frame 101.
    for (int d = 0; d < 8; d++) {
        assert(snap_large_may_copy_ex(&sl, 100, true, 30) == true);
        snap_large_count(&sl);
    }
    assert(snap_large_may_copy_ex(&sl, 101, true, 30) == false && sl.busy && sl.calm == 0);
    for (int d = 0; d < 8; d++) snap_large_count(&sl);

    // Brief 1-2 frame menu/ability transition dipping below 8 draws (2 draws) MUST NOT flip out of in-place mode.
    assert(snap_large_may_copy_ex(&sl, 102, true, 30) == false && sl.busy);
    snap_large_count(&sl);
    snap_large_count(&sl);
    assert(snap_large_may_copy_ex(&sl, 103, true, 30) == false && sl.busy && sl.calm == 1);
    snap_large_count(&sl);
    assert(snap_large_may_copy_ex(&sl, 104, true, 30) == false && sl.busy && sl.calm == 2);
    for (int d = 0; d < 8; d++) snap_large_count(&sl);
    assert(snap_large_may_copy_ex(&sl, 105, true, 30) == false && sl.busy && sl.calm == 0);  // back to 8+ resets calm!
    for (int d = 0; d < 8; d++) snap_large_count(&sl);

    // Long quiet gap (60-frame pause menu / ability wheel / loading screen with 0 large draws) MUST NOT flip to copies.
    assert(snap_large_may_copy_ex(&sl, 166, true, 30) == false && sl.busy && sl.calm == 0);
    for (int d = 0; d < 8; d++) snap_large_count(&sl);

    // Entering a shrine (30 consecutive active frames with 2 large draws/frame) cleanly returns to copies on frame 30.
    for (uint64_t f = 167; f < 167 + 30; f++) {
        assert(snap_large_may_copy_ex(&sl, f, true, 30) == false && sl.busy);
        snap_large_count(&sl);
        snap_large_count(&sl);
    }
    assert(snap_large_may_copy_ex(&sl, 167 + 30, true, 30) == true && !sl.busy && sl.calm == 0);

    // Explicit "In-place reads: On" (settings or LARECOMP_FEEDBACK_INPLACE=1) MUST NEVER flip to "copies again"
    // after 30+ narrow-FOV Scope frames with 1..7 draws (prevents post-Scope 171-fbcopy / 122 ms stall).
    assert(snap_large_forced_inplace(1, NULL, NULL, NULL) == true);
    assert(snap_large_forced_inplace(-1, "1", NULL, NULL) == true);
    assert(snap_large_forced_inplace(-1, NULL, NULL, NULL) == false);
    assert(snap_large_forced_inplace(0, NULL, NULL, NULL) == false);
    assert(snap_large_forced_inplace(1, "1", "1", NULL) == false);   // LARECOMP_FEEDBACK_COPY wins
    assert(snap_large_forced_inplace(1, NULL, NULL, "1") == false);  // explicit LARECOMP_FEEDBACK_SNAP_LARGE=1 wins
    {
        SnapLarge forced_sl = {0};
        for (uint64_t f = 200; f < 260; f++) {
            assert(snap_large_may_copy_forced(&forced_sl, f, true, 30, true) == false);
            assert(forced_sl.busy && forced_sl.calm == 0);
            snap_large_count(&forced_sl);
            snap_large_count(&forced_sl);
            snap_large_count(&forced_sl);
        }
        // Exiting Scope on frame 260 stays strictly in-place (zero fbcopy burst).
        assert(snap_large_may_copy_forced(&forced_sl, 260, true, 30, true) == false && forced_sl.busy);
    }

    // --- 6. Placed-heap zero-copy UBO & cbwin policy (LARECOMP_HEAP_DIRECT_UBO) ---
    assert(heap_direct_ubo_env_on(NULL) == true);
    assert(heap_direct_ubo_env_on("") == true);
    assert(heap_direct_ubo_env_on("1") == true);
    assert(heap_direct_ubo_env_on("0") == false);
    {
        const uint64_t HEAP_LO = 0x340000000ull, GMEM_SZ = 2144ull * MB;
        const uint64_t ALIGN = 64, MAX_UBO = 65536;
        // Immutable shader compiler constant bank (cb1): safe zero-copy direct even while sync_lag is active!
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 0x100000, 1024, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, true, false, false, false, false) == true);
        // Mutable game UBO (cb3+): blocked from live gmem_buf while sync_lag is active (prevents CPU-ahead races),
        // allowed directly when sync_lag is off OR LARECOMP_UBO_DIRECT=1 forces direct binding.
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 0x200000, 4096, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        false, true, false, false, false, false) == false);
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 0x200000, 4096, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        false, false, false, false, false, false) == true);
        assert(heap_ubo_direct_eligible(false, true, HEAP_LO + 0x200000, 4096, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        false, true, true, false, false, false) == true);
        // Alignment, max range, inline UpdateUniformBuffer marks, pending GPU bufcopy, CPU patch, and bounds checks:
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 32, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // unaligned (32 % 64 != 0)
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 64, MAX_UBO + 16, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // > maxUniformBufferRange
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 64, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, true, false, false) == false);   // inline_marked
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 64, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, true, false) == false);   // bcopy_pend
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + 64, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, true) == false);   // needs_cpu_patch
        assert(heap_ubo_direct_eligible(true, false, HEAP_LO + 64, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // not placed
        assert(heap_ubo_direct_eligible(false, true, HEAP_LO + 64, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // direct_ubo disabled
        assert(heap_ubo_direct_eligible(true, true, 0x200100000ull, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // ALIAS_BASE (< HEAP_LO)
        assert(heap_ubo_direct_eligible(true, true, HEAP_LO + GMEM_SZ - 128, 256, HEAP_LO, GMEM_SZ, ALIGN, MAX_UBO,
                                        true, false, false, false, false, false) == false);  // past end of placed heap
    }
    // cbwin enablement: stays OFF by default on placed-heap even with LARECOMP_HEAP_DIRECT_UBO=1 (preserves 100%
    // .smeta shader cache compatibility on Turnip); automatic only on Mali copy-mode unless LARECOMP_CB_WINDOW opts in.
    assert(heap_cbwin_placed_should_enable(-1, true, true, false, false) == false);  // S22 placed-heap + direct_ubo -> .smeta safe!
    assert(heap_cbwin_placed_should_enable(-1, false, true, false, false) == false); // LARECOMP_HEAP_DIRECT_UBO=0
    assert(heap_cbwin_placed_should_enable(-1, true, false, true, true) == true);    // Mali copy-mode
    assert(heap_cbwin_placed_should_enable(-1, true, false, true, false) == false);  // non-Mali copy-mode
    assert(heap_cbwin_placed_should_enable(0, true, true, false, false) == false);   // explicit LARECOMP_CB_WINDOW=0
    assert(heap_cbwin_placed_should_enable(1, false, true, false, false) == true);   // explicit LARECOMP_CB_WINDOW=1
    assert(heap_cbwin_placed_should_enable(1, true, false, false, false) == false);  // neither placed nor copy-mode

    // --- 7. Prompt pipeline LRU burst pruning (<10 GB placed-heap Adreno cap = 2000 in p16, +128 burst slack, adaptive slice) ---
    assert(heap_pipe_keep_limit(false, true, false, true, 7400, NULL) == 1800);      // p19 S22 <=8 GB unified Adreno (GPU-Mem On & Off)
    assert(heap_pipe_keep_limit(false, true, true, true, 7220, NULL) == 1800);       // p19 S22 7220 MB + RAM saving on -> 1800 (stops 1500 thrash!)
    assert(heap_pipe_keep_limit(false, true, false, false, 11500, NULL) == 0);       // 12 GB+ Adreno unlimited
    assert(heap_pipe_keep_limit(true, false, false, false, 7400, NULL) == 3800);     // 8 GB Mali
    assert(heap_pipe_keep_limit(false, true, true, false, 3600, NULL) == 1500);      // <= 4 GB legacy low-RAM Adreno
    assert(heap_pipe_keep_limit(false, true, true, true, 3600, NULL) == 1500);       // <= 4 GB tight low-RAM Adreno stays 1500
    assert(heap_pipe_keep_limit(false, true, false, true, 7400, "2400") == 2400);    // env override
    assert(heap_pipe_keep_limit(false, true, false, true, 7400, "0") == 0);          // env disable
    {
        bool burst = false, cont = false;
        assert(heap_pipe_should_evict(2000, 2000, false, 20, 10, &burst) == false && !burst);
        assert(heap_pipe_should_evict(2128, 2000, false, 5, 10, &burst) == false && !burst);  // <= keep+128 waits for 10 s
        assert(heap_pipe_should_evict(2128, 2000, false, 10, 10, &burst) == true && !burst);  // periodic 10 s prune
        assert(heap_pipe_should_evict(2129, 2000, false, 2, 10, &burst) == true && burst);    // > keep+128 prunes immediately!
        assert(heap_pipe_should_evict(400, 0, true, 2, 10, &burst) == true && !burst);        // OOM always prunes

        // Time-sliced pipe_evict(): 32 unused pipelines per frame across consecutive frames, uncapped (0) on OOM.
        assert(heap_pipe_evict_slice_cap(false) == 32);
        assert(heap_pipe_evict_slice_cap(true) == 0);
        // Periodic start at live = 1805 -> drains toward 1440 (keep * 4/5) at most 1 slice per frame (~12 subs/frame).
        assert(heap_pipe_should_evict_slice(1805, 1800, false, 10, 10, 500, 0, false, 0, &burst, &cont) == true && !burst && !cont);
        // Same frame (sub 2..12 on frame 500) skipped while draining!
        assert(heap_pipe_should_evict_slice(1773, 1800, false, 10, 20, 500, 500, true, 1440, &burst, &cont) == false);
        // Next frame (frame 501) continues draining even though live (1773) is already <= keep (1800) while > target (1440).
        assert(heap_pipe_should_evict_slice(1773, 1800, false, 10, 20, 501, 500, true, 1440, &burst, &cont) == true && cont);
        // Stops draining once live <= drain_target (1440).
        assert(heap_pipe_should_evict_slice(1440, 1800, false, 10, 20, 512, 511, true, 1440, &burst, &cont) == false && !cont);
        // Burst (> keep + 128 = 1928) triggers immediately even before next_s, while OOM always runs immediately uncapped.
        assert(heap_pipe_should_evict_slice(1929, 1800, false, 2, 10, 600, 0, false, 0, &burst, &cont) == true && burst && !cont);
        assert(heap_pipe_should_evict_slice(500, 0, true, 2, 10, 600, 600, false, 0, &burst, &cont) == true && !burst && !cont);
    }

    // --- 8. Smart thermal-aware 75% DRS policy (LARECOMP_THERMAL_DRS: default 0 opt-in, symmetric 300-frame hold) ---
    assert(eco_cpu_thermal_drs_env_on(NULL, true) == false);
    assert(eco_cpu_thermal_drs_env_on("", true) == false);
    assert(eco_cpu_thermal_drs_env_on(NULL, false) == false);
    assert(eco_cpu_thermal_drs_env_on("1", false) == true);
    assert(eco_cpu_thermal_drs_env_on("1", true) == true);
    assert(eco_cpu_thermal_drs_env_on("0", true) == false);
    {
        bool warm = false;
        // Cool (< 38.5 C and thermal <= 2): holds full 1.00x of 75% resolution (960x538).
        assert(eco_cpu_thermal_drs_step(true, 38400, 2, &warm) == false && !warm);
        assert(near_f(eco_cpu_thermal_drs_min_scale(warm), 1.0f));
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.80f, false, warm), 1.0f));

        // Battery hits 38.5 C -> unlocks TotK's native 0.90x / 0.80x DRS tiers (clamped >= 0.80x, never blurry 50%).
        assert(eco_cpu_thermal_drs_step(true, 38500, 2, &warm) == true && warm);
        assert(near_f(eco_cpu_thermal_drs_min_scale(warm), 0.80f));
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(1.00f, false, warm), 1.00f));
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.90f, false, warm), 0.90f));
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.80f, false, warm), 0.80f));
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.50f, false, warm), 0.80f));

        // 1 C hysteresis holds warm DRS mode at 38.0 C and 37.6 C, restoring 1.00x lock at <= 37.5 C & thermal <= 2.
        assert(eco_cpu_thermal_drs_step(true, 37600, 2, &warm) == true && warm);
        assert(eco_cpu_thermal_drs_step(true, 37500, 2, &warm) == false && !warm);
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.80f, false, warm), 1.0f));

        // PowerManager SEVERE (>= 3) unlocks 0.90x / 0.80x DRS even if battery sensor lags below 38.5 C.
        assert(eco_cpu_thermal_drs_step(true, 36500, 3, &warm) == true && warm);
        assert(eco_cpu_thermal_drs_step(true, 36500, 3, &warm) == true && warm);
        assert(eco_cpu_thermal_drs_step(true, 36500, 2, &warm) == false && !warm);

        // LARECOMP_DYNRES=1 (full_dynres) passes raw game scale through untouched.
        assert(near_f(eco_cpu_thermal_drs_clamp_scale(0.50f, true, false), 0.50f));

        // Tier step controller: suppresses equal-scale -1 <-> 0 churn and enforces a SYMMETRIC 300-frame minimum hold
        // on BOTH downward and upward tier changes!
        uint64_t last_step = 0;
        assert(eco_cpu_thermal_drs_allow_tier(1.0f, 1.0f, false, true, 100, &last_step) == false);    // equal-scale churn
        assert(eco_cpu_thermal_drs_allow_tier(1.0f, 0.90f, false, false, 100, &last_step) == false);  // cool blocks drop
        assert(eco_cpu_thermal_drs_allow_tier(1.0f, 0.90f, false, true, 100, &last_step) == true && last_step == 100);
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 0.80f, false, true, 399, &last_step) == false);  // downward < 300 frames
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 1.00f, false, true, 399, &last_step) == false);  // upward < 300 frames
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 1.00f, false, false, 399, &last_step) == false); // cool upward < 300 frames
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 0.80f, false, true, 400, &last_step) == true && last_step == 400);
        assert(eco_cpu_thermal_drs_allow_tier(0.80f, 0.70f, false, true, 900, &last_step) == false);  // below 0.80x floor
        assert(eco_cpu_thermal_drs_allow_tier(0.80f, 0.90f, false, true, 699, &last_step) == false);  // upward < 300 frames
        assert(eco_cpu_thermal_drs_allow_tier(0.80f, 0.90f, false, true, 700, &last_step) == true && last_step == 700);
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 1.00f, false, false, 999, &last_step) == false); // cool recovery < 300 frames
        assert(eco_cpu_thermal_drs_allow_tier(0.90f, 1.00f, false, false, 1000, &last_step) == true && last_step == 1000);

        // p11 Stepped Thermal DRS Ceiling + Anti-Ping-Pong Latch (1.00x <39.0C -> 0.90x >=39.0C -> 0.80x >=41.5C/thermal>=3,
        // 1.2 C cool-down hysteresis, >= 180 frames AND >= 4.0 s wall-clock minimum hold on EVERY switch):
        EcoDrsLatch latch;
        eco_cpu_thermal_drs_latch_reset(&latch);
        assert(latch.thermal_tier == 0 && near_f(latch.latched_scale, 1.0f));
        assert(eco_cpu_thermal_drs_tier_step(true, 38900, 2, &latch.thermal_tier) == 0);
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.80f, false, 100, 3000000000ull), 1.00f));
        // Hit 39.0 C -> steps cleanly to 0.90x (tier 1):
        assert(eco_cpu_thermal_drs_tier_step(true, 39000, 2, &latch.thermal_tier) == 1);
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.80f, false, 101, 3033000000ull), 0.90f));
        // Game oscillating 1.00 <-> 0.80 every single frame NEVER ping-pongs latched output:
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 102, 3066000000ull), 0.90f));
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.80f, false, 103, 3100000000ull), 0.90f));
        // 1.2 C hysteresis holds tier 1 at 37.9 C; drops to tier 0 at 37.8 C, but frame+time hold blocks early switch:
        assert(eco_cpu_thermal_drs_tier_step(true, 37900, 2, &latch.thermal_tier) == 1);
        assert(eco_cpu_thermal_drs_tier_step(true, 37800, 2, &latch.thermal_tier) == 0);
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 200, 6000000000ull), 0.90f)); // <180f & <4s
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 300, 6500000000ull), 0.90f)); // >=180f but <4s
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 280, 7500000000ull), 0.90f)); // >=4s but <180f (280-101=179)
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 281, 7500000000ull), 1.00f)); // BOTH >=180f & >=4s!
        // Hit >= 41.5 C (or thermal >= 3) -> tier 2 (0.80x), gated by >=180f & >=4s:
        assert(eco_cpu_thermal_drs_tier_step(true, 41500, 2, &latch.thermal_tier) == 2);
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.80f, false, 400, 10000000000ull), 1.00f)); // still held
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.80f, false, 461, 11500000000ull), 0.80f)); // switches cleanly!
        // Cool to 40.4 C stays tier 2; <= 40.3 C & thermal < 3 steps 2 -> 1 (0.90x), not straight to 0:
        assert(eco_cpu_thermal_drs_tier_step(true, 40400, 2, &latch.thermal_tier) == 2);
        assert(eco_cpu_thermal_drs_tier_step(true, 40300, 2, &latch.thermal_tier) == 1);
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 1.00f, false, 641, 15500000000ull), 0.90f));
        // thermal >= 3 triggers tier 2 even at 38.0 C:
        assert(eco_cpu_thermal_drs_tier_step(true, 38000, 3, &latch.thermal_tier) == 2);
        // LARECOMP_DYNRES=1 (full_dynres) passes raw scale untouched:
        assert(near_f(eco_cpu_thermal_drs_resolve_scale(&latch, 0.50f, true, 642, 15533000000ull), 0.50f));
    }

    // --- 9. Visual/stutter bug fixes: broadened glyph-atlas matcher, block-linear dirty-band mapping, & narrowed RS_OUT RT trim ---
    assert(heap_font_atlas_hash_env_on(NULL) == true);
    assert(heap_font_atlas_hash_env_on("") == true);
    assert(heap_font_atlas_hash_env_on("1") == true);
    assert(heap_font_atlas_hash_env_on("0") == false);
    // Broadened glyph-atlas matcher: non-RT single-mip 2D R8/RG8 >= 512x512 AND pitch-linear (flags & 0x10) >= 256x256.
    assert(heap_tex_is_font_atlas(0x1, 1, false, 2048, 4096) == true);                       // primary 2048x4096 R8 atlas
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, false, false, 0, 512, 512) == true);  // 512x512 R8 single-mip
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, false, false, 0, 1024, 1024) == true);// 1024x1024 R8 single-mip
    assert(heap_tex_is_font_atlas_ex(0xD, 1, 0x0, 1, 1, false, false, 0, 1024, 2048) == true);// 1024x2048 RG8 single-mip
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, false, false, 0, 256, 512) == false); // non-linear R8 < 512x512 excluded
    assert(heap_tex_is_font_atlas_ex(0x25, 1, 0x10, 1, 1, false, false, 0, 256, 256) == true);// pitch-linear 256x256 RGBA8 matched
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x14, 1, 1, false, false, 0, 512, 256) == true); // pitch-linear 512x256 R8 matched
    assert(heap_tex_is_font_atlas_ex(0x25, 1, 0x10, 1, 1, false, false, 0, 128, 256) == false);// pitch-linear < 256 excluded
    assert(heap_tex_is_font_atlas_ex(0x25, 1, 0x0, 1, 1, false, false, 0, 2048, 4096) == false);// non-linear RGBA8 excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 4, 1, false, false, 0, 2048, 4096) == false);// mipmapped (>1 level) excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 2, false, false, 0, 2048, 4096) == false);// multi-layer excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 3, 0x0, 1, 1, false, false, 0, 2048, 4096) == false);// 2D array target excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, true, false, 0, 2048, 4096) == false); // GPU-owned RT excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, false, true, 0, 2048, 4096) == false); // depth target excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x0, 1, 1, false, false, 1, 2048, 4096) == false);// RS_SCENE RT excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x40, 1, 1, false, false, 0, 512, 512) == false); // LINEAR_RT excluded
    assert(heap_tex_is_font_atlas_ex(0x1, 1, 0x01, 1, 1, false, false, 0, 512, 512) == false); // DISPLAY RT excluded

    // Block-linear dirty-slice -> block-row-aligned Y-band mapping (never splits mid-GOB-block):
    {
        uint32_t y0[HEAP_FONT_ATLAS_SLICES], rh[HEAP_FONT_ATLAS_SLICES];
        // 1024x1024 R8 block-linear: width_gobs = 16, bh_log2 = 4 (gob_rows = 128, block_row_bytes = 128 KB, total = 1 MB).
        // Slice 0 (0..64 KB) and slice 1 (64..128 KB) both live inside block-row 0 -> full [0, 128) band!
        assert(heap_font_atlas_dirty_rows_bl(1u << 1, 1024ull * 1024ull, 16, 4, 1024, y0, rh) == 1);
        assert(y0[0] == 0 && rh[0] == 128);
        // Non-adjacent slices #0 (block-row 0: 0..128) and #15 (block-row 7: 896..1024) yield 2 clean GOB-aligned bands.
        assert(heap_font_atlas_dirty_rows_bl((1u << 0) | (1u << 15), 1024ull * 1024ull, 16, 4, 1024, y0, rh) == 2);
        assert(y0[0] == 0 && rh[0] == 128 && y0[1] == 896 && rh[1] == 128);
        // 2048x4096 R8 block-linear (width_gobs = 32, bh_log2 = 4, total = 8 MB): slice #3 -> rows [768, 1024).
        assert(heap_font_atlas_dirty_rows_bl(1u << 3, 2048ull * 4096ull, 32, 4, 4096, y0, rh) == 1);
        assert(y0[0] == 768 && rh[0] == 256);
    }
    // Verify incremental 1/16th slice decomposition covers 100% of 8 MB atlas with zero gaps or overlaps (512 KB/slice).
    {
        const uint64_t ATLAS_BYTES = 2048ull * 4096ull;
        uint64_t expected_off = 0, sum_len = 0;
        for (uint8_t s = 0; s < HEAP_FONT_ATLAS_SLICES; s++) {
            uint64_t off = 0, len = 0;
            heap_font_atlas_slice_range(ATLAS_BYTES, s, &off, &len);
            assert(off == expected_off && len == 512ull * 1024ull);
            expected_off += len;
            sum_len += len;
        }
        assert(sum_len == ATLAS_BYTES && expected_off == ATLAS_BYTES);
        // Non-divisible size puts remainder into final slice cleanly.
        uint64_t o_last = 0, l_last = 0;
        heap_font_atlas_slice_range(1000, 15, &o_last, &l_last);
        assert(o_last + l_last == 1000 && l_last > 0);
    }
    {
        HeapTexEvictInfo font_atlas = {
            .alloc_bytes = 8 * MB, .last_seq = 10, .last_frame = 10,
            .width = 2048, .height = 4096, .levels = 1, .layers = 1, .target = 1, .rs_group = 0,
            .has_image = true, .gpu_owned = false, .uploaded = true, .discarded = false,
            .has_guest_addr = true, .is_depth = false, .presented = false, .pinned = false,
            .has_pending_cpu = false, .is_font_atlas = true, .in_world = true,
        };
        assert(heap_tex_evict_eligible(&font_atlas, 100, 10000, 12) == false);
        assert(heap_stale_rt_evict_eligible(&font_atlas, 100, 10000, 12) == false);

        // Narrowed RS_OUT (rs_group == 2) protection:
        //   - Protected while !in_world (loading/title screen flicker guard).
        //   - Protected when pinned (keep_screen_rt) or recently presented (<= 120 frames).
        //   - Idle (> 60 frames) Scope/Map/menu RS_OUT RTs trim cleanly once back in_world!
        HeapTexEvictInfo out_rt = {
            .alloc_bytes = 8 * MB, .last_seq = 10, .last_frame = 100, .presented_frame = 0,
            .width = 1920, .height = 1080, .levels = 1, .layers = 1, .target = 1, .rs_group = 2,
            .has_image = true, .gpu_owned = true, .uploaded = false, .discarded = false,
            .has_guest_addr = true, .is_depth = false, .presented = false, .pinned = false,
            .has_pending_cpu = false, .is_font_atlas = false, .in_world = false,
        };
        // !in_world (loading screen): RS_OUT strictly protected!
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 500, 60) == false);
        assert(heap_tex_evict_eligible(&out_rt, 100, 500, 150) == false);
        // Back in_world after closing Scope/Map: idle >= 60 frames -> TRIMMED!
        out_rt.in_world = true;
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 159, 60) == false);  // idle 59 < 60
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 160, 60) == true);   // idle 60 -> trims Scope/Map RS_OUT RT!
        assert(heap_tex_evict_eligible(&out_rt, 100, 250, 150) == true);
        // keep_screen_rt (pinned == true) stays protected even in_world!
        out_rt.pinned = true;
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 500, 60) == false);
        out_rt.pinned = false;
        // Recently presented swapchain target (<= 120 frames) stays protected; > 120 frames expires!
        out_rt.presented = true;
        out_rt.presented_frame = 400;
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 520, 60) == false);  // 520 - 400 = 120 <= 120 -> protected
        assert(heap_stale_rt_evict_eligible(&out_rt, 100, 521, 60) == true);   // 521 - 400 = 121 > 120 -> eligible
    }
    // Guarded async_skip_nodepth_allow_ex: ONLY skips blended no-depth-test VFX on in-world RS_SCENE passes with depth bound;
    // never skips !has_depth_rt 2D UI/loading passes, RS_OUT composition passes, or !in_world save-load transitions.
    assert(async_skip_nodepth_allow_ex(1, false, true, 1, true, true, true) == true);
    assert(async_skip_nodepth_allow_ex(2, false, false, 1, true, true, true) == false); // no depth target bound (2D UI/loading)
    assert(async_skip_nodepth_allow_ex(2, false, true, 2, true, true, true) == false);  // RS_OUT final/UI target
    assert(async_skip_nodepth_allow_ex(2, false, true, 0, true, true, true) == false);  // RS_NONE offscreen target
    assert(async_skip_nodepth_allow_ex(2, false, true, 1, false, true, true) == false); // !in_world (save-load / title screen)

    // --- 10. Anti-microdip, quick-switch synclag hold, time-sliced texture eviction, UBO frame dedup, & eco guest workers ---
    // 10a. LARECOMP_SYNCLAG_MENU_HOLD (default 1): holds synclag steady across brief (<180 frames / ~6 s) quick-switch
    // strips and brief menu pauses while turning off immediately on title screens, save reloads, or >= 180f loads.
    assert(heap_synclag_menu_hold_env_on(NULL) == true);
    assert(heap_synclag_menu_hold_env_on("") == true);
    assert(heap_synclag_menu_hold_env_on("1") == true);
    assert(heap_synclag_menu_hold_env_on("0") == false);
    // Settled in-world (world_since=158, lag_settle=30): brief quick-switch (scene 5310, now 5353 -> 43f < 180f) holds ON!
    assert(heap_synclag_hold_allow(true, false, 158, 5353, 5310, 30, false) == true);
    assert(heap_synclag_hold_allow(true, false, 158, 5489, 5310, 30, false) == true);   // 179 frames away -> still held
    assert(heap_synclag_hold_allow(true, false, 158, 5490, 5310, 30, false) == false);  // 180 frames away (full load) -> OFF!
    assert(heap_synclag_hold_allow(true, true, 158, 5353, 5310, 30, false) == false);   // title screen -> immediate OFF!
    assert(heap_synclag_hold_allow(true, false, 0, 5353, 5310, 30, false) == false);    // save reload (world_since cleared) -> OFF!
    assert(heap_synclag_hold_allow(true, false, 158, 187, 187, 30, true) == false);     // initial settle (< 30 frames) -> OFF
    assert(heap_synclag_hold_allow(true, false, 158, 188, 188, 30, true) == true);      // settled in world -> ON
    assert(heap_synclag_hold_allow(false, false, 158, 5353, 5310, 30, false) == false); // LARECOMP_SYNCLAG_MENU_HOLD=0 -> legacy OFF
    assert(heap_synclag_hold_allow(true, false, 158, 5350, 5351, 30, false) == true);   // 1-frame async skew safe
    assert(heap_synclag_hold_allow(true, false, 158, 10, 5350, 30, false) == false);    // reboot wrap -> OFF

    // 10b. 45-frame post-menu settle window & time-sliced normal texture eviction (<= 48 textures or <= 16 MB/frame):
    assert(heap_tex_in_post_menu_settle(1000, 0) == false);
    assert(heap_tex_in_post_menu_settle(1000, 1000) == true);
    assert(heap_tex_in_post_menu_settle(1044, 1000) == true);   // 44 < 45 -> deferred
    assert(heap_tex_in_post_menu_settle(1045, 1000) == false);  // 45 >= 45 -> settle finished
    {
        int max_cnt = 0;
        uint64_t max_bytes = 0;
        heap_tex_evict_slice_limits(false, &max_cnt, &max_bytes);
        assert(max_cnt == 48 && max_bytes == 16 * MB);
        heap_tex_evict_slice_limits(true, &max_cnt, &max_bytes);
        assert(max_cnt == 512 && max_bytes == UINT64_MAX);
        assert(heap_tex_evict_slice_should_stop(false, 47, 15 * MB) == false);
        assert(heap_tex_evict_slice_should_stop(false, 48, 4 * MB) == true);       // hits 48-texture cap
        assert(heap_tex_evict_slice_should_stop(false, 5, 16 * MB) == true);       // hits 16-MB cap
        assert(heap_tex_evict_slice_should_stop(true, 100, 64 * MB) == false);     // emergency uncapped bytes
        assert(heap_tex_evict_slice_should_stop(true, 512, 64 * MB) == true);

        const uint64_t BUD = 360 * MB, TGT = heap_tex_evict_low_water_bytes(BUD);
        bool emerg = false, cont = false;
        // Normal over-budget (365 MB) deferred during 45-frame post-menu settle window (menu exited at 1000, now 1020).
        assert(heap_tex_budget_should_evict_slice(365 * MB, BUD, TGT, 1020, 500, 0, 1000, false, false, &emerg, &cont) == false);
        // Emergency (> 376 MB) STILL ALLOWED during post-menu settle window!
        assert(heap_tex_budget_should_evict_slice(377 * MB, BUD, TGT, 1020, 500, 0, 1000, false, false, &emerg, &cont) == true && emerg && !cont);
        // Once settle expires (frame 1045), normal cooldown eviction begins slice 1.
        assert(heap_tex_budget_should_evict_slice(365 * MB, BUD, TGT, 1045, 500, 0, 1000, false, false, &emerg, &cont) == true && !emerg && !cont);
        // Subsequent submissions on the SAME frame (1045) skip while draining!
        assert(heap_tex_budget_should_evict_slice(350 * MB, BUD, TGT, 1045, 500, 1045, 1000, false, true, &emerg, &cont) == false);
        // Next frame (1046) continues draining even though live (350 MB) is <= budget (360 MB) while > target (~295 MB).
        assert(heap_tex_budget_should_evict_slice(350 * MB, BUD, TGT, 1046, 500, 1045, 1000, false, true, &emerg, &cont) == true && !emerg && cont);
        // Re-entering post-menu settle mid-drain pauses normal slices until settle expires again.
        assert(heap_tex_budget_should_evict_slice(340 * MB, BUD, TGT, 1060, 500, 1046, 1050, false, true, &emerg, &cont) == false);
        // Once live reaches target (<= 295 MB), draining finishes.
        assert(heap_tex_budget_should_evict_slice(TGT, BUD, TGT, 1100, 500, 1046, 1050, false, true, &emerg, &cont) == false);
    }

    // 10c. LARECOMP_UBO_FRAME_DEDUP (zero-hash same-frame cross-submission UBO dedup, range invalidation, & frame reset):
    assert(heap_ubo_frame_dedup_env_on(NULL, true) == true);    // default 1 on placed-heap
    assert(heap_ubo_frame_dedup_env_on("", true) == true);
    assert(heap_ubo_frame_dedup_env_on(NULL, false) == false);  // default 0 on copy-mode
    assert(heap_ubo_frame_dedup_env_on("0", true) == false);    // explicit disable
    assert(heap_ubo_frame_dedup_env_on("1", false) == true);    // explicit opt-in

    // Half-open overlap checks [addr, addr + size) vs [lo, hi):
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x1000, 0x1010) == true);   // exact start overlap
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x10F0, 0x1200) == true);   // tail overlap
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x0F00, 0x1001) == true);   // head overlap
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x1100, 0x1200) == false);  // adjacent after (no overlap)
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x0F00, 0x1000) == false);  // adjacent before (no overlap)
    assert(heap_ubo_range_overlaps(0x1000, 0, 0x1000, 0x1100) == false);      // empty entry
    assert(heap_ubo_range_overlaps(0x1000, 0x100, 0x1050, 0x1050) == false);  // empty range
    assert(heap_ubo_range_overlaps(UINT64_MAX - 16, 64, UINT64_MAX - 8, UINT64_MAX) == true); // overflow-safe

    // Frame-scoped keys, entry validation (UBO cross-sub vs VTX submission-scoped), range invalidation, & chunk pinning:
    {
        uint64_t k_f10_s1 = heap_ubo_dedup_key(true, 10, 100, 1);
        uint64_t k_f10_s2 = heap_ubo_dedup_key(true, 10, 101, 1);
        uint64_t k_f11_s3 = heap_ubo_dedup_key(true, 11, 102, 1);
        uint64_t k_f10_g2 = heap_ubo_dedup_key(true, 10, 101, 2);
        assert(k_f10_s1 == k_f10_s2);  // same frame across submissions -> SAME key!
        assert(k_f10_s1 != k_f11_s3);  // frame boundary -> resets cleanly!
        assert(k_f10_s1 != k_f10_g2);  // guest_copy_flush gen bump -> resets cleanly!
        // When frame_dedup == false, every submission gets a distinct key (legacy behavior).
        assert(heap_ubo_dedup_key(false, 10, 100, 1) != heap_ubo_dedup_key(false, 10, 101, 1));

        // UBO copied in sub 100 of frame 10 hits in sub 101 of frame 10, misses in frame 11; VTX stays sub-scoped!
        assert(heap_ubo_dedup_entry_valid(true, false, k_f10_s1, k_f10_s2, 100, 101, 0x350000000ull, 1024, 0x350000000ull, 1024, true) == true);
        assert(heap_ubo_dedup_entry_valid(true, false, k_f10_s1, k_f10_s2, 100, 101, 0x350000000ull, 1024, 0x350000000ull, 512, true) == true);
        assert(heap_ubo_dedup_entry_valid(true, false, k_f10_s1, k_f11_s3, 100, 102, 0x350000000ull, 1024, 0x350000000ull, 1024, true) == false);
        assert(heap_ubo_dedup_entry_valid(true, true,  k_f10_s1, k_f10_s2, 100, 101, 0x350000000ull, 1024, 0x350000000ull, 1024, true) == false); // VTX sub-scoped
        assert(heap_ubo_dedup_entry_valid(true, true,  k_f10_s1, k_f10_s1, 100, 100, 0x350000000ull, 1024, 0x350000000ull, 1024, true) == true);  // VTX same sub ok

        // Transient ring chunk pinning across submissions until frame end:
        assert(heap_ring_chunk_pinned_for_frame(0, 10) == false);
        assert(heap_ring_chunk_pinned_for_frame(10, 10) == true);   // pinned during frame 10
        assert(heap_ring_chunk_pinned_for_frame(10, 11) == false);  // unpinned at frame 11 boundary
    }

    // 10d. LARECOMP_ECO_GUEST_WORKERS (priority gating & <10 GB Prime-cluster check):
    assert(eco_cpu_guest_workers_env_on(NULL) == true);
    assert(eco_cpu_guest_workers_env_on("") == true);
    assert(eco_cpu_guest_workers_env_on("1") == true);
    assert(eco_cpu_guest_workers_env_on("0") == false);
    {
        const uint64_t RAM_8GB = 7220ull << 20;
        const uint64_t RAM_12GB = 11500ull << 20;
        // High-priority main/game/audio/Havok threads (prio < 48) MUST stay unrestricted!
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 28) == false);
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 44) == false);  // TotK main thread
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 47) == false);  // boundary prio 47
        // Low-priority background guest workers (prio >= 48) pinned to non-Prime 0x7F on <10 GB S22!
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 48) == true);   // boundary prio 48
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 52) == true);
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0x7Full, 58) == true);
        // Gated off on >= 10 GB phones, 2-cluster SoCs (mask 0), LARECOMP_ECO_GUEST_WORKERS=0, or LARECOMP_ECO_CPU=0.
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_12GB, 0x7Full, 52) == false);
        assert(eco_cpu_guest_worker_should_pin(true, true, RAM_8GB, 0, 52) == false);
        assert(eco_cpu_guest_worker_should_pin(false, true, RAM_8GB, 0x7Full, 52) == false);
        assert(eco_cpu_guest_worker_should_pin(true, false, RAM_8GB, 0x7Full, 52) == false);
        assert(eco_cpu_guest_worker_should_pin(true, true, 0, 0x7Full, 52) == false);
    }

    // --- 11. Cohesive S22 Fix Pass (Pillars A, B, C) ---
    // 11a. Same-frame 16-slice font atlas folding, dirty-mask, & coalesced dirty-row band upload:
    {
        const uint64_t ATLAS_BYTES = 2048ull * 4096ull;
        uint64_t base_s[HEAP_FONT_ATLAS_SLICES], cur_s[HEAP_FONT_ATLAS_SLICES];
        for (uint8_t i = 0; i < HEAP_FONT_ATLAS_SLICES; i++) base_s[i] = cur_s[i] = 0x1000ull + i * 17ull;
        uint64_t h0 = heap_font_atlas_fold_slices(ATLAS_BYTES, base_s);
        assert(h0 == heap_font_atlas_fold_slices(ATLAS_BYTES, cur_s));
        assert(heap_font_atlas_dirty_mask(base_s, cur_s) == 0u);
        assert(heap_font_atlas_dirty_mask(NULL, cur_s) == 0xFFFFu);

        // Single changed slice (#3 -> rows [768, 1024)):
        cur_s[3] ^= 0xCAFEBABEull;
        uint16_t m1 = heap_font_atlas_dirty_mask(base_s, cur_s);
        assert(m1 == (1u << 3));
        assert(heap_font_atlas_fold_slices(ATLAS_BYTES, cur_s) != h0);
        uint32_t y0[HEAP_FONT_ATLAS_SLICES], rh[HEAP_FONT_ATLAS_SLICES];
        assert(heap_font_atlas_dirty_rows(m1, ATLAS_BYTES, 2048, 4096, y0, rh) == 1);
        assert(y0[0] == 768 && rh[0] == 256);

        // Adjacent slices (#3, #4) coalesce into a single 512-row band, while non-adjacent (#15) stays separate:
        cur_s[4] ^= 0x1234ull;
        cur_s[15] ^= 0x5678ull;
        uint16_t m3 = heap_font_atlas_dirty_mask(base_s, cur_s);
        assert(m3 == ((1u << 3) | (1u << 4) | (1u << 15)));
        assert(heap_font_atlas_dirty_rows(m3, ATLAS_BYTES, 2048, 4096, y0, rh) == 2);
        assert(y0[0] == 768 && rh[0] == 512);
        assert(y0[1] == 3840 && rh[1] == 256);

        // All-dirty coalesces to one full [0, 4096) span; zero mask / zero stride returns 0.
        assert(heap_font_atlas_dirty_rows(0xFFFFu, ATLAS_BYTES, 2048, 4096, y0, rh) == 1);
        assert(y0[0] == 0 && rh[0] == 4096);
        assert(heap_font_atlas_dirty_rows(0, ATLAS_BYTES, 2048, 4096, y0, rh) == 0);
        assert(heap_font_atlas_dirty_rows(m1, ATLAS_BYTES, 0, 4096, y0, rh) == 0);
    }

    // 11b. CPU malloc & Turnip driver pool slimming:
    {
        HeapDescPoolCaps tight = heap_desc_pool_caps(false, true);
        HeapDescPoolCaps low = heap_desc_pool_caps(true, false);
        HeapDescPoolCaps norm = heap_desc_pool_caps(false, false);
        assert(tight.max_sets == 1024 && tight.ubo == 4096 && tight.sbuf == 1024 && tight.cis == 4096);
        assert(tight.sampled == 256 && tight.sampler == 256 && tight.ubo_dyn == 4096 && tight.input_att == 256 && tight.storage_img == 64);
        assert(low.max_sets == 1024 && low.ubo == 4096);
        assert(norm.max_sets == 8192 && norm.ubo == 32768 && norm.sbuf == 4096 && norm.cis == 32768);
        assert(norm.sampled == 1024 && norm.sampler == 1024 && norm.ubo_dyn == 32768 && norm.input_att == 1024 && norm.storage_img == 256);

        // Time-sliced pipe_evict cap: strictly 32/frame for all non-OOM pruning, 0 on OOM; 92% gentle target.
        assert(heap_pipe_evict_slice_cap_ex(false, 1600, 1500) == 32);
        assert(heap_pipe_evict_slice_cap_ex(false, 1756, 1500) == 32);
        assert(heap_pipe_evict_slice_cap_ex(false, 1757, 1500) == 32);
        assert(heap_pipe_evict_slice_cap_ex(false, 2012, 1500) == 32);
        assert(heap_pipe_evict_slice_cap_ex(false, 2013, 1500) == 32);
        assert(heap_pipe_evict_slice_cap_ex(false, 2500, 2400) == 32);
        assert(heap_pipe_evict_slice_cap_ex(true, 1600, 1500) == 0);
        assert(heap_pipe_evict_target_count(2400, false) == 2208);
        assert(heap_pipe_evict_target_count(2400, true) == 2208);

        // async.c snap_pool max retained buffer & pipeline cache big-save threshold:
        assert(heap_snap_keep_max_bytes(false, true) == (2ull << 20));
        assert(heap_snap_keep_max_bytes(true, false) == (2ull << 20));
        assert(heap_snap_keep_max_bytes(false, false) == (8ull << 20));
        assert(heap_pcache_big_mb(false, true, NULL) == 12u);
        assert(heap_pcache_big_mb(true, false, "") == 12u);
        assert(heap_pcache_big_mb(false, false, NULL) == 32u);
        assert(heap_pcache_big_mb(false, true, "24") == 24u);
    }

    // 11c. 3-tier write-back slot selection & dense-scene async chunk/split cadence:
    {
        assert(heap_wb_select_tier(256, 4096, 65536) == HEAP_WB_TIER_SMALL);
        assert(heap_wb_select_tier(4096, 4096, 65536) == HEAP_WB_TIER_SMALL);
        assert(heap_wb_select_tier(4097, 4096, 65536) == HEAP_WB_TIER_MED);
        assert(heap_wb_select_tier(65536, 4096, 65536) == HEAP_WB_TIER_MED);
        assert(heap_wb_select_tier(65537, 4096, 65536) == HEAP_WB_TIER_BIG);
        // When med_max == 0 (or <= small_max), > small_max falls straight through to BIG:
        assert(heap_wb_select_tier(8192, 4096, 0) == HEAP_WB_TIER_BIG);
        assert(heap_wb_select_tier(8192, 65536, 65536) == HEAP_WB_TIER_SMALL);

        // Async submission chunk/split cadence: 4500/7500 us on tight Turnip, 0 on Qualcomm, 2000/3000 default, env wins:
        assert(heap_vk_chunk_us(false, false, true, NULL) == 4500L);
        assert(heap_vk_chunk_us(false, true, false, "") == 4500L);
        assert(heap_vk_chunk_us(false, false, false, NULL) == 2000L);
        assert(heap_vk_chunk_us(true, true, true, NULL) == 0L);
        assert(heap_vk_chunk_us(false, true, true, "3000") == 3000L);
        assert(heap_vk_split_us(false, false, true, NULL) == 7500L);
        assert(heap_vk_split_us(false, true, false, "") == 7500L);
        assert(heap_vk_split_us(false, false, false, NULL) == 3000L);
        assert(heap_vk_split_us(true, true, true, NULL) == 0L);
        assert(heap_vk_split_us(false, true, true, "0") == 0L);
    }

    // --- 12. S22 GameHub-safe defaults, draw-rebound settle, LARECOMP_FAR_PLANE_M, & SGSR 1 HDR tonemap helpers ---
    // 12a. Sharp post-quick-switch draw rebound (> 2x after < 180-frame dip) triggers vk_note_menu_exit:
    {
        HeapDrawReboundTracker tr = {0};
        for (int i = 0; i < 10; i++) assert(heap_draw_rebound_frame_end(&tr, 2000) == false);
        assert(!tr.in_dip && tr.baseline == 2000);
        // Quick-switch opens: draws drop to 400 (< 2000/2) for 25 frames.
        for (int i = 0; i < 25; i++) assert(heap_draw_rebound_frame_end(&tr, 400) == false);
        assert(tr.in_dip && tr.dip_frames == 25);
        // Quick-switch closes: mid-frame draws exceed 2 * 400 = 800 -> triggers IMMEDIATELY mid-frame!
        assert(heap_draw_rebound_midframe(&tr, 800) == false);
        assert(heap_draw_rebound_midframe(&tr, 801) == true);
        assert(heap_draw_rebound_midframe(&tr, 1500) == false);  // already triggered this frame
        assert(heap_draw_rebound_frame_end(&tr, 1800) == false); // exits dip cleanly without double trigger
        assert(!tr.in_dip);
        // Without midframe call, frame_end triggers on > 2x rebound:
        for (int i = 0; i < 10; i++) assert(heap_draw_rebound_frame_end(&tr, 350) == false);
        assert(heap_draw_rebound_frame_end(&tr, 1200) == true);
        assert(!tr.in_dip);
        // Long load (>= 180 frames at low draws) does NOT trigger quick-switch rebound:
        for (int i = 0; i < 10; i++) assert(heap_draw_rebound_frame_end(&tr, 2000) == false);
        for (int i = 0; i < 180; i++) assert(heap_draw_rebound_frame_end(&tr, 100) == false);
        assert(!tr.in_dip);
        assert(heap_draw_rebound_frame_end(&tr, 2000) == false);
    }

    // 12b. Optional LARECOMP_FAR_PLANE_M override (clamped 1000..25000; 0/unset preserves Video setting):
    assert(heap_far_plane_override_m(NULL) == 0);
    assert(heap_far_plane_override_m("") == 0);
    assert(heap_far_plane_override_m("0") == 0);
    assert(heap_far_plane_override_m("-1500") == 0);
    assert(heap_far_plane_override_m("abc") == 0);
    assert(heap_far_plane_override_m("500") == 1000);
    assert(heap_far_plane_override_m("1000") == 1000);
    assert(heap_far_plane_override_m("3000") == 3000);
    assert(heap_far_plane_override_m("4500") == 4500);
    assert(heap_far_plane_override_m("25000") == 25000);
    assert(heap_far_plane_override_m("99999") == 25000);

    // 12c. SGSR 1 HDR float format detector & LARECOMP_SGSR1_HDR_TM gate (default 1):
    assert(heap_sgsr1_hdr_tm_env_on(NULL) == true);
    assert(heap_sgsr1_hdr_tm_env_on("") == true);
    assert(heap_sgsr1_hdr_tm_env_on("1") == true);
    assert(heap_sgsr1_hdr_tm_env_on("0") == false);
    assert(heap_vk_format_is_hdr_float(122) == true);  // VK_FORMAT_B10G11R11_UFLOAT_PACK32
    assert(heap_vk_format_is_hdr_float(97) == true);   // VK_FORMAT_R16G16B16A16_SFLOAT
    assert(heap_vk_format_is_hdr_float(109) == true);  // VK_FORMAT_R32G32B32A32_SFLOAT
    assert(heap_vk_format_is_hdr_float(37) == false);  // VK_FORMAT_R8G8B8A8_UNORM (SDR)
    assert(heap_vk_format_is_hdr_float(64) == false);  // VK_FORMAT_A2B10G10R10_UNORM_PACK32 (SDR)
    assert(heap_sgsr1_hdr_tm_active(122, NULL) == true);
    assert(heap_sgsr1_hdr_tm_active(97, "1") == true);
    assert(heap_sgsr1_hdr_tm_active(109, "") == true);
    assert(heap_sgsr1_hdr_tm_active(122, "0") == false);
    assert(heap_sgsr1_hdr_tm_active(37, "1") == false);
    assert(heap_sgsr1_hdr_tm_active(64, NULL) == false);

    // --- 13. S22 visual-quality, shadow-map, SGSR 1 shoulder-knee, S2NFG 30fps cap, & huge band helpers ---
    // 13a. LARECOMP_HALF_TEX_MIN_DIM threshold (default 256), normal/terrain protection (<= 512), & sampler anisotropy:
    {
        assert(heap_half_tex_min_dim(NULL) == 256u);
        assert(heap_half_tex_min_dim("") == 256u);
        assert(heap_half_tex_min_dim("abc") == 256u);
        assert(heap_half_tex_min_dim("0") == 0u);
        assert(heap_half_tex_min_dim("-512") == 0u);
        assert(heap_half_tex_min_dim("64") == 128u);
        assert(heap_half_tex_min_dim("256") == 256u);
        assert(heap_half_tex_min_dim("512") == 512u);
        assert(heap_half_tex_min_dim("1024") == 1024u);
        assert(heap_half_tex_min_dim("2048") == 2048u);
        assert(heap_half_tex_min_dim("99999") == 16384u);

        // Normal/terrain format detector:
        assert(heap_tex_is_normal_or_terrain_fmt(0x4Cu) == true);  // BC5_SNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x4Bu) == true);  // BC5_UNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x49u) == true);  // BC4_UNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x4Au) == true);  // BC4_SNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x0Du) == true);  // RG8_UNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x0Eu) == true);  // RG8_SNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x02u) == true);  // R8_SNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x26u) == true);  // RGBA8_SNORM
        assert(heap_tex_is_normal_or_terrain_fmt(0x41u) == false); // BC1 color
        assert(heap_tex_is_normal_or_terrain_fmt(0x44u) == false); // BC3 color
        assert(heap_tex_is_normal_or_terrain_fmt(0x4Eu) == false); // BC7 sRGB color
        assert(heap_tex_is_normal_or_terrain_fmt(0x79u) == false); // ASTC 4x4 color

        // At default 256 threshold: 128 color stays full, 256+ color halves cleanly:
        assert(heap_tex_should_half_skip(true, 256u, 0x41u, true, false, 0, 0, true, 1, 6, 6, 128, 128) == false);
        assert(heap_tex_should_half_skip(true, 256u, 0x41u, true, false, 0, 0, true, 1, 7, 7, 256, 256) == true);
        assert(heap_tex_should_half_skip(true, 256u, 0x4Eu, true, false, 0, 0, true, 1, 8, 8, 512, 512) == true);
        assert(heap_tex_should_half_skip(true, 256u, 0x4Eu, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == true);
        // Explicit override 1024 still works as before:
        assert(heap_tex_should_half_skip(true, 1024u, 0x4Eu, true, false, 0, 0, true, 1, 8, 8, 512, 512) == false);
        assert(heap_tex_should_half_skip(true, 1024u, 0x44u, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == true);
        // Normal maps (BC5) & terrain height/splat (BC4) stay full mip 0 up to 512 px; 1024+ halve cleanly for 1X VRAM:
        assert(heap_tex_should_half_skip(true, 256u, 0x4Cu, true, false, 0, 0, true, 1, 9, 9, 512, 512) == false);
        assert(heap_tex_should_half_skip(true, 256u, 0x4Bu, true, false, 0, 0, true, 1, 8, 8, 256, 512) == false);
        assert(heap_tex_should_half_skip(true, 256u, 0x49u, true, false, 0, 0, true, 1, 9, 9, 512, 512) == false);
        assert(heap_tex_should_half_skip(true, 256u, 0x4Cu, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == true);
        assert(heap_tex_should_half_skip(true, 256u, 0x4Bu, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == true);
        assert(heap_tex_should_half_skip(true, 256u, 0x49u, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == true);
        assert(heap_tex_should_half_skip(true, 1024u, 0x4Cu, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == true);
        // min_dim == 0 disables mip-1 halving completely for A/B testing:
        assert(heap_tex_should_half_skip(true, 0u, 0x4Eu, true, false, 0, 0, true, 1, 12, 12, 4096, 4096) == false);
        // Sampler maxAnisotropy preserved (never degraded by low RAM):
        assert(near_f(heap_sampler_max_anisotropy(1.0f, 16.0f), 1.0f));
        assert(near_f(heap_sampler_max_anisotropy(4.0f, 16.0f), 4.0f));
        assert(near_f(heap_sampler_max_anisotropy(8.0f, 16.0f), 8.0f));
        assert(near_f(heap_sampler_max_anisotropy(16.0f, 16.0f), 16.0f));
        assert(near_f(heap_sampler_max_anisotropy(16.0f, 8.0f), 8.0f));
    }

    // 13b. Optional LARECOMP_SHADOW_MAP_SIZE override (clamped 256..1024; 0/unset leaves Video setting intact):
    assert(heap_shadow_map_size_override(NULL) == 0);
    assert(heap_shadow_map_size_override("") == 0);
    assert(heap_shadow_map_size_override("0") == 0);
    assert(heap_shadow_map_size_override("-512") == 0);
    assert(heap_shadow_map_size_override("abc") == 0);
    assert(heap_shadow_map_size_override("128") == 256);
    assert(heap_shadow_map_size_override("256") == 256);
    assert(heap_shadow_map_size_override("512") == 512);
    assert(heap_shadow_map_size_override("768") == 768);
    assert(heap_shadow_map_size_override("1024") == 1024);
    assert(heap_shadow_map_size_override("2048") == 1024);

    // 13c. SGSR 1 shoulder-only smooth invertible HDR knee (0..0.85 exact identity, >0.85 monotonic & invertible):
    {
        const float midtones[] = {0.0f, 0.05f, 0.25f, 0.5f, 0.75f, 0.8499f, 0.85f};
        for (size_t i = 0; i < sizeof(midtones) / sizeof(midtones[0]); i++) {
            float v = midtones[i];
            assert(heap_sgsr1_knee_tm(v) == v);
            assert(heap_sgsr1_knee_inv(v) == v);
        }
        const float hdr_vals[] = {0.86f, 0.90f, 1.0f, 1.5f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        float prev_tm = 0.85f;
        for (size_t i = 0; i < sizeof(hdr_vals) / sizeof(hdr_vals[0]); i++) {
            float v = hdr_vals[i];
            float tm = heap_sgsr1_knee_tm(v);
            assert(tm > prev_tm && tm < 1.0f);
            prev_tm = tm;
            float rec = heap_sgsr1_knee_inv(tm);
            float rel_err = (rec - v) / v;
            assert(rel_err > -1e-4f && rel_err < 1e-4f);
        }
        // RGB vector round-trip preserves chromaticity on both midtones (exact) and bright HDR highlights:
        float rgb_mid[3] = {0.20f, 0.65f, 0.80f}, tm_mid[3], inv_mid[3];
        heap_sgsr1_knee_tm_rgb(rgb_mid, tm_mid);
        assert(tm_mid[0] == rgb_mid[0] && tm_mid[1] == rgb_mid[1] && tm_mid[2] == rgb_mid[2]);
        heap_sgsr1_knee_inv_rgb(tm_mid, inv_mid);
        assert(inv_mid[0] == rgb_mid[0] && inv_mid[1] == rgb_mid[1] && inv_mid[2] == rgb_mid[2]);

        float rgb_hdr[3] = {4.5f, 2.25f, 0.9f}, tm_hdr[3], inv_hdr[3];
        heap_sgsr1_knee_tm_rgb(rgb_hdr, tm_hdr);
        assert(tm_hdr[0] > 0.85f && tm_hdr[0] < 1.0f);
        assert(near_f(tm_hdr[1] / tm_hdr[0], 0.5f));
        assert(near_f(tm_hdr[2] / tm_hdr[0], 0.2f));
        heap_sgsr1_knee_inv_rgb(tm_hdr, inv_hdr);
        assert(near_f(inv_hdr[0], rgb_hdr[0]) && near_f(inv_hdr[1], rgb_hdr[1]) && near_f(inv_hdr[2], rgb_hdr[2]));

        // Perceptual gamma (sqrt on 0..0.85 + shoulder > 0.85) round-trip & contrast boost vs linear:
        const float p_vals[] = {0.0f, 0.02f, 0.04f, 0.16f, 0.25f, 0.50f, 0.85f, 1.0f, 2.0f, 8.0f, 16.0f};
        for (size_t i = 0; i < sizeof(p_vals) / sizeof(p_vals[0]); i++) {
            float v = p_vals[i];
            float p = heap_sgsr1_perceptual_tm(v);
            assert(p >= 0.0f && p < 1.0f);
            float r = heap_sgsr1_perceptual_inv(p);
            float err = fabsf(r - v);
            assert(err <= (v > 1.0f ? v * 2e-4f : 1e-4f));
        }
        // Dark linear terrain delta (0.04 -> 0.08 = 0.04 linear) expands >2x in perceptual space (0.20 -> 0.283):
        assert((heap_sgsr1_perceptual_tm(0.08f) - heap_sgsr1_perceptual_tm(0.04f)) > 0.08f);
        float prgb_in[3] = {0.04f, 0.16f, 4.0f}, prgb_tm[3], prgb_inv[3];
        heap_sgsr1_perceptual_tm_rgb(prgb_in, prgb_tm);
        heap_sgsr1_perceptual_inv_rgb(prgb_tm, prgb_inv);
        assert(fabsf(prgb_inv[0] - prgb_in[0]) < 1e-3f);
        assert(fabsf(prgb_inv[1] - prgb_in[1]) < 1e-3f);
        assert(fabsf(prgb_inv[2] - prgb_in[2]) < 2e-3f);
        // Near-1:1 bypass detector: 1280x717 -> 1280x720 bypasses directional blur, 960x538 -> 1280x720 upscales:
        assert(heap_sgsr1_is_near_native(1280.0f, 717.0f, 1280.0f, 720.0f) == true);
        assert(heap_sgsr1_is_near_native(1280.0f, 720.0f, 1280.0f, 720.0f) == true);
        assert(heap_sgsr1_is_near_native(960.0f, 538.0f, 1280.0f, 720.0f) == false);
        assert(heap_sgsr1_is_near_native(1152.0f, 648.0f, 1280.0f, 720.0f) == false);

        // Adaptive 2x2 clamp relaxation: 0.15 on midtones (<=0.85), smoothly tightens to 0.0 on bright HDR (>=1.0):
        assert(near_f(heap_sgsr1_hdr_clamp_relax(0.50f), 0.15f));
        assert(near_f(heap_sgsr1_hdr_clamp_relax(0.85f), 0.15f));
        assert(near_f(heap_sgsr1_hdr_clamp_relax(0.925f), 0.075f));
        assert(near_f(heap_sgsr1_hdr_clamp_relax(1.00f), 0.0f));
        assert(near_f(heap_sgsr1_hdr_clamp_relax(8.00f), 0.0f));
    }

    // 13d. LARECOMP_S2NFG_TARGET_FPS=30 true output-rate cadence gate, display refresh request, & alpha <= 0.50:
    {
        assert(heap_s2nfg_target_fps(NULL) == 0);
        assert(heap_s2nfg_target_fps("") == 0);
        assert(heap_s2nfg_target_fps("0") == 0);
        assert(heap_s2nfg_target_fps("-30") == 0);
        assert(heap_s2nfg_target_fps("abc") == 0);
        assert(heap_s2nfg_target_fps("10") == 20);
        assert(heap_s2nfg_target_fps("20") == 20);
        assert(heap_s2nfg_target_fps("30") == 30);
        assert(heap_s2nfg_target_fps("60") == 60);
        assert(heap_s2nfg_target_fps("240") == 120);

        double iv30 = heap_s2nfg_target_interval_ns(30);
        assert(iv30 > 33333000.0 && iv30 < 33334000.0);
        assert(near_f(heap_s2nfg_window_want_fps(30, 60), 0.0f));   // don't force 60 fps content
        assert(near_f(heap_s2nfg_window_want_fps(0, 60), 60.0f));   // existing behavior preserved
        assert(near_f(heap_s2nfg_window_want_fps(45, 60), 45.0f));

        const uint64_t vsync60 = 16666667ull;
        double alpha = 0.0;
        uint64_t hold = 0;
        bool no_room = false;
        // At target_fps=30, skip completely whenever real frame interval < 38.0 ms (> 26.3 FPS -> ZERO gen frames):
        assert(heap_s2nfg_should_generate(33333333.0, vsync60, 30, true, &alpha, &hold, &no_room) == false);
        assert(no_room == true);
        assert(heap_s2nfg_should_generate(36400000.0, vsync60, 30, true, &alpha, &hold, &no_room) == false);
        assert(no_room == true);
        assert(heap_s2nfg_should_generate(37900000.0, vsync60, 30, true, &alpha, &hold, &no_room) == false);
        assert(no_room == true);
        // During dips (>= 38.0 ms, <= ~26.3 FPS), emit at most 1 fill frame with clamped extrapolation alpha <= 0.50:
        assert(heap_s2nfg_should_generate(38000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha <= 0.500001 && alpha >= 0.499999 && hold == (uint64_t)(38000000.0 * alpha));
        assert(heap_s2nfg_should_generate(40000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha <= 0.500001 && alpha >= 0.499999 && hold == (uint64_t)(40000000.0 * alpha));
        assert(heap_s2nfg_should_generate(42000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha <= 0.500001 && alpha >= 0.499999 && hold == (uint64_t)(42000000.0 * alpha));
        assert(heap_s2nfg_should_generate(50000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha <= 0.500001 && alpha >= 0.499999);
        assert(heap_s2nfg_should_generate(66666667.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha > 0.499 && alpha <= 0.500001);
        assert(heap_s2nfg_should_generate(100000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha > 0.333 && alpha < 0.334);
        assert(heap_s2nfg_should_generate(200000000.0, vsync60, 30, true, &alpha, &hold, &no_room) == true);
        assert(alpha >= 0.249999 && alpha <= 0.250001);
        // Uncapped (target_fps=0) preserves existing 30 -> 60 FPS behavior:
        assert(heap_s2nfg_should_generate(33333333.0, vsync60, 0, true, &alpha, &hold, &no_room) == true);
        assert(alpha == 0.5);
        assert(heap_s2nfg_should_generate(22000000.0, vsync60, 0, true, &alpha, &hold, &no_room) == false);
        assert(no_room == true);

        // Simulate 10 seconds of steady gameplay at various real FPS under target_fps=30:
        //   - 27, 27.5, 30 FPS (< 38.0 ms): ZERO generated frames!
        //   - 15, 16, 18, 20, 22, 24, 25, 26 FPS (>= 38.0 ms): fill frames inserted, total presents/sec ALWAYS <= 30.5 FPS!
        const double test_fps[] = {15.0, 16.0, 18.0, 20.0, 22.0, 24.0, 25.0, 26.0, 27.0, 27.5, 30.0};
        for (size_t i = 0; i < sizeof(test_fps) / sizeof(test_fps[0]); i++) {
            double rfps = test_fps[i];
            uint64_t dt_u = (uint64_t)(1e9 / rfps);
            HeapS2nfgCadence cad = {0};
            uint64_t t = 1000000000ull;  // start at 1 s
            uint64_t end_t = t + 10000000000ull; // 10 s window
            int real_n = 0, gen_n = 0;
            while (t < end_t) {
                double a = 0.0;
                uint64_t h = 0;
                bool nr = false;
                bool gen = heap_s2nfg_should_generate_paced((double)dt_u, vsync60, 30, true, t, &cad, &a, &h, &nr);
                // Real game frame presents at t:
                heap_s2nfg_cadence_note_present(&cad, t, 30);
                real_n++;
                if (gen) {
                    assert(a <= 0.500001);
                    assert(h < dt_u);
                    // Extrapolated frame presents at t + h:
                    heap_s2nfg_cadence_note_present(&cad, t + h, 30);
                    gen_n++;
                }
                t += dt_u;
            }
            double total_fps = (double)(real_n + gen_n) / 10.0;
            if ((double)dt_u < HEAP_S2NFG_FILL30_SKIP_DT_NS) {
                assert(gen_n == 0);
            } else {
                assert(gen_n > 0);
                assert(total_fps <= 30.5);
                assert(total_fps > rfps);
            }
        }
    }

    // 13f. Guarded glyph atlas full-upload gate (<= 8 MB) & Launcher Display-scaling override:
    {
        // 2048x4096 R8 flags=0x14 (LINEAR | IMAGE) = 8 MB -> guarded & routed through verified full-texture upload:
        assert(heap_tex_is_font_atlas_ex(0x01u, 1u, 0x14u, 1u, 1u, false, false, 0u, 2048u, 4096u) == true);
        assert(heap_font_atlas_use_full_upload(2048ull * 4096ull) == true);
        assert(heap_font_atlas_use_full_upload(1024ull * 1024ull) == true);
        assert(heap_font_atlas_use_full_upload((8ull << 20) + 1ull) == false);
        assert(heap_font_atlas_use_full_upload(0ull) == false);

        // Launcher Display-scaling override (S22 2340x1080 panel with 1560x720 Display-scaled swapchain):
        float dw = 0, dh = 0, fsx = 0, fsy = 0, psx = 0, psy = 0;
        assert(heap_launcher_swapchain_override(2340, 1080, 2340, 1080, 1560, 720, &dw, &dh, &fsx, &fsy, &psx, &psy) == true);
        assert(near_f(dw, 1560.0f) && near_f(dh, 720.0f));
        assert(near_f(fsx, 1.0f) && near_f(fsy, 1.0f));
        assert(near_f(1170.0f * psx, 780.0f) && near_f(540.0f * psy, 360.0f)); // center tap maps to center!
        // HiDPI window (win != pix) + Display-scaled swapchain:
        assert(heap_launcher_swapchain_override(1170, 540, 2340, 1080, 1560, 720, &dw, &dh, &fsx, &fsy, &psx, &psy) == true);
        assert(near_f(dw, 1560.0f) && near_f(dh, 720.0f) && near_f(585.0f * psx, 780.0f) && near_f(270.0f * psy, 360.0f));
        // GPU scaling (swapchain == physical pixels): no override!
        assert(heap_launcher_swapchain_override(2340, 1080, 2340, 1080, 2340, 1080, &dw, &dh, &fsx, &fsy, &psx, &psy) == false);
        assert(near_f(dw, 2340.0f) && near_f(dh, 1080.0f) && near_f(psx, 1.0f) && near_f(psy, 1.0f));
        // Desktop HiDPI without Display scaling: preserves FramebufferScale=2.0, ptr_scale=1.0:
        assert(heap_launcher_swapchain_override(1280, 720, 2560, 1440, 2560, 1440, &dw, &dh, &fsx, &fsy, &psx, &psy) == false);
        assert(near_f(dw, 1280.0f) && near_f(dh, 720.0f) && near_f(fsx, 2.0f) && near_f(fsy, 2.0f) && near_f(psx, 1.0f));
    }

    // 13e. Huge >= 8 MB texture GOB-aligned band partitioning & coalescing (e.g. 5120x5120 fmt 0x49):
    {
        assert(heap_huge_band_count(10u) == 10u);
        assert(heap_huge_band_count(64u) == (uint32_t)HEAP_HUGE_BANDS_MAX);
        uint32_t y0[HEAP_HUGE_BANDS_MAX], rh[HEAP_HUGE_BANDS_MAX];
        // Single dirty band (band 3 of 10, gob_rows=128, hb=1280): uploads 128 block rows (1280 KB vs 17386 KB):
        int n = heap_huge_bands_coalesce_dirty(1u << 3, 10u, 10u, 128u, 1280u, y0, rh);
        assert(n == 1 && y0[0] == 384u && rh[0] == 128u);
        // Adjacent bands 2+3 coalesce, band 8 separate:
        n = heap_huge_bands_coalesce_dirty((1u << 2) | (1u << 3) | (1u << 8), 10u, 10u, 128u, 1280u, y0, rh);
        assert(n == 2 && y0[0] == 256u && rh[0] == 256u && y0[1] == 1024u && rh[1] == 128u);
    }

    // --- 14. S22 4-part upgrade: S2NFG 640px 16-px work grid, cmdbuf state filter, & low-FPS input latching ---
    // 14a. LARECOMP_S2NFG_MAX_WORK_W (default 640 on placed-8GB / low-RAM, 0 = uncapped upstream) & 16-px alignment:
    {
        assert(heap_s2nfg_max_work_w(true, false, NULL) == 640u);
        assert(heap_s2nfg_max_work_w(true, false, "") == 640u);
        assert(heap_s2nfg_max_work_w(false, true, NULL) == 640u);
        assert(heap_s2nfg_max_work_w(false, false, NULL) == 0u);     // 12 GB+ uncapped by default
        assert(heap_s2nfg_max_work_w(true, false, "0") == 0u);       // explicit 0 = uncapped upstream
        assert(heap_s2nfg_max_work_w(true, false, "-640") == 0u);
        assert(heap_s2nfg_max_work_w(true, false, "abc") == 640u);   // invalid falls back to default
        assert(heap_s2nfg_max_work_w(false, false, "640") == 640u);
        assert(heap_s2nfg_max_work_w(true, false, "645") == 640u);   // aligned down to 16 px
        assert(heap_s2nfg_max_work_w(true, false, "64") == 128u);    // clamped >= 128
        assert(heap_s2nfg_max_work_w(true, false, "4096") == 1280u); // clamped <= 1280

        uint32_t ww = 0, wh = 0;
        // Capped <= 640 at 1X (1280x717): 640x352 (both 16-px aligned, ~2.36x less compute than 976x544):
        heap_s2nfg_work_grid(1280u, 717u, 640u, &ww, &wh);
        assert(ww == 640u && wh == 352u && (ww % 16u) == 0u && (wh % 16u) == 0u);
        // 1280x720 & 1920x1080 -> 640x368 (16-px aligned, <= 640):
        heap_s2nfg_work_grid(1280u, 720u, 640u, &ww, &wh);
        assert(ww == 640u && wh == 368u && (ww % 16u) == 0u && (wh % 16u) == 0u);
        heap_s2nfg_work_grid(1920u, 1080u, 640u, &ww, &wh);
        assert(ww == 640u && wh == 368u && (ww % 16u) == 0u && (wh % 16u) == 0u);
        // Smaller than cap (512x288): does not upscale above depth size, stays 16-px aligned:
        heap_s2nfg_work_grid(512u, 288u, 640u, &ww, &wh);
        assert(ww == 512u && wh == 288u && (ww % 16u) == 0u && (wh % 16u) == 0u);
        // Uncapped (max_work_w == 0) preserves exact upstream 1280x717 -> 976x544:
        heap_s2nfg_work_grid(1280u, 717u, 0u, &ww, &wh);
        assert(ww == 976u && wh == 544u);
    }

    // 14b. Per-command-buffer redundant state/binding filter (HeapCmdStateFilter):
    {
        HeapCmdStateFilter sf = {0};
        heap_cmd_state_reset(&sf);

        // Graphics & compute pipeline deduplication:
        assert(heap_cmd_state_bind_gpipe(&sf, true, 0x1001ull) == true);
        assert(heap_cmd_state_bind_gpipe(&sf, true, 0x1001ull) == false);  // duplicate skipped
        assert(heap_cmd_state_bind_gpipe(&sf, true, 0x1002ull) == true);   // changed -> binds
        assert(heap_cmd_state_bind_gpipe(&sf, false, 0x1002ull) == true);  // disabled filter -> always binds
        assert(heap_cmd_state_bind_cpipe(&sf, true, 0x2001ull) == true);
        assert(heap_cmd_state_bind_cpipe(&sf, true, 0x2001ull) == false);
        assert(heap_cmd_state_bind_cpipe(&sf, true, 0x2002ull) == true);

        // Index buffer (buf + offset + type):
        assert(heap_cmd_state_bind_ib(&sf, true, 0xA000ull, 64ull, 1u) == true);
        assert(heap_cmd_state_bind_ib(&sf, true, 0xA000ull, 64ull, 1u) == false);
        assert(heap_cmd_state_bind_ib(&sf, true, 0xA000ull, 128ull, 1u) == true);  // offset changed
        assert(heap_cmd_state_bind_ib(&sf, true, 0xA000ull, 128ull, 2u) == true);  // type changed

        // Vertex buffer (slot + buf + offset + stride):
        assert(heap_cmd_state_bind_vb(&sf, true, 0u, 0xB000ull, 0ull, 32u) == true);
        assert(heap_cmd_state_bind_vb(&sf, true, 0u, 0xB000ull, 0ull, 32u) == false);
        assert(heap_cmd_state_bind_vb(&sf, true, 0u, 0xB000ull, 0ull, 48u) == true);  // stride changed
        assert(heap_cmd_state_bind_vb(&sf, true, 1u, 0xB000ull, 0ull, 48u) == true);  // different slot
        assert(heap_cmd_state_bind_vb(&sf, true, 0u, 0xB000ull, 0ull, 48u) == false); // slot 0 still warm

        // Graphics descriptor sets (per-slot dedup + dynamic offset tracking + layout invalidation):
        uint32_t d0[2] = {256u, 512u}, d1[1] = {768u}, d1_chg[1] = {1024u};
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3001ull, 0xD0ull, 2u, d0, 0xD1ull, 1u, d1) == 3u);
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3001ull, 0xD0ull, 2u, d0, 0xD1ull, 1u, d1) == 0u);        // both skipped
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3001ull, 0xD0ull, 2u, d0, 0xD1ull, 1u, d1_chg) == 2u);    // only set 1 dirty (dyn offset)
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3001ull, 0xD2ull, 2u, d0, 0xD1ull, 1u, d1_chg) == 1u);    // only set 0 dirty
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3002ull, 0xD2ull, 2u, d0, 0xD1ull, 1u, d1_chg) == 3u);    // layout changed -> both dirty
        assert(heap_cmd_state_bind_cset(&sf, true, 0x4001ull, 0xE0ull) == true);
        assert(heap_cmd_state_bind_cset(&sf, true, 0x4001ull, 0xE0ull) == false);
        assert(heap_cmd_state_bind_cset(&sf, true, 0x4002ull, 0xE0ull) == true);

        // Viewport, scissor, u32 dynamic state, partial invalidation, and full vkBeginCommandBuffer reset:
        assert(heap_cmd_state_set_vp(&sf, true, 0.0f, 720.0f, 1280.0f, -720.0f, 0.0f, 1.0f) == true);
        assert(heap_cmd_state_set_vp(&sf, true, 0.0f, 720.0f, 1280.0f, -720.0f, 0.0f, 1.0f) == false);
        assert(heap_cmd_state_set_sc(&sf, true, 0, 0, 1280u, 720u) == true);
        assert(heap_cmd_state_set_sc(&sf, true, 0, 0, 1280u, 720u) == false);
        assert(heap_cmd_state_need_u32(&sf, true, HEAP_CS_DT, &sf.dt, 1u) == true);
        assert(heap_cmd_state_need_u32(&sf, true, HEAP_CS_DT, &sf.dt, 1u) == false);
        heap_cmd_state_invalidate_bits(&sf, HEAP_CS_DT);
        assert(heap_cmd_state_need_u32(&sf, true, HEAP_CS_DT, &sf.dt, 1u) == true);

        // Reset (vkBeginCommandBuffer / pass boundary) strictly invalidates ALL tracked state:
        heap_cmd_state_reset(&sf);
        assert(heap_cmd_state_bind_gpipe(&sf, true, 0x1002ull) == true);
        assert(heap_cmd_state_bind_cpipe(&sf, true, 0x2002ull) == true);
        assert(heap_cmd_state_bind_ib(&sf, true, 0xA000ull, 128ull, 2u) == true);
        assert(heap_cmd_state_bind_vb(&sf, true, 0u, 0xB000ull, 0ull, 48u) == true);
        assert(heap_cmd_state_bind_gsets(&sf, true, 0x3002ull, 0xD2ull, 2u, d0, 0xD1ull, 1u, d1_chg) == 3u);
        assert(heap_cmd_state_bind_cset(&sf, true, 0x4002ull, 0xE0ull) == true);
        assert(heap_cmd_state_set_vp(&sf, true, 0.0f, 720.0f, 1280.0f, -720.0f, 0.0f, 1.0f) == true);
        assert(heap_cmd_state_set_sc(&sf, true, 0, 0, 1280u, 720u) == true);
    }

    // 14c. Low-FPS quick-press input latching (LARECOMP_INPUT_LATCH=1 default, rising-edge latch, 500 ms expiry):
    {
        assert(heap_input_latch_env_on(NULL) == true);
        assert(heap_input_latch_env_on("") == true);
        assert(heap_input_latch_env_on("1") == true);
        assert(heap_input_latch_env_on("0") == false);

        HeapInputLatch il = {0};
        const uint64_t BTN_A_BIT = 1ull << 0;
        const uint64_t BTN_B_BIT = 1ull << 1;
        const uint64_t BTN_X_BIT = 1ull << 2;
        const uint64_t MS_NS = 1000000ull;

        // Quick tap (pressed at t=100 ms, released at t=120 ms) before guest poll at t=150 ms (50 ms 20-FPS frame):
        heap_input_latch_update(&il, BTN_X_BIT, 100ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 120ull * MS_NS);
        // Guest poll at t=150 ms STILL observes X, then next poll at t=200 ms observes released:
        assert(heap_input_latch_consume(&il, 0ull, 150ull * MS_NS) == BTN_X_BIT);
        assert(heap_input_latch_consume(&il, 0ull, 200ull * MS_NS) == 0ull);

        // Simultaneous quick tap (A) + held button (B):
        heap_input_latch_update(&il, BTN_A_BIT | BTN_B_BIT, 300ull * MS_NS);
        heap_input_latch_update(&il, BTN_B_BIT, 315ull * MS_NS);  // A released, B still held
        assert(heap_input_latch_consume(&il, BTN_B_BIT, 350ull * MS_NS) == (BTN_A_BIT | BTN_B_BIT));
        assert(heap_input_latch_consume(&il, BTN_B_BIT, 400ull * MS_NS) == BTN_B_BIT); // B stays held, A cleared
        heap_input_latch_update(&il, 0ull, 420ull * MS_NS);
        assert(heap_input_latch_consume(&il, 0ull, 450ull * MS_NS) == 0ull);

        // Exact 500 ms expiry boundary: dt == 500 ms observed, dt == 500 ms + 1 ns expired (never replays stale taps after freezes):
        heap_input_latch_update(&il, BTN_A_BIT, 1000ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 1015ull * MS_NS);
        assert(heap_input_latch_consume(&il, 0ull, 1500ull * MS_NS) == BTN_A_BIT);  // exactly 500 ms -> observed

        heap_input_latch_update(&il, BTN_A_BIT, 2000ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 2015ull * MS_NS);
        assert(heap_input_latch_consume(&il, 0ull, 2500ull * MS_NS + 1ull) == 0ull); // > 500 ms -> expired!

        // Re-pressing refreshes timestamp so a fresh tap isn't poisoned by an old press:
        heap_input_latch_update(&il, BTN_B_BIT, 3000ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 3010ull * MS_NS);
        heap_input_latch_update(&il, BTN_B_BIT, 3400ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 3410ull * MS_NS);
        assert(heap_input_latch_consume(&il, 0ull, 3700ull * MS_NS) == BTN_B_BIT);

        // Reset clears pending latches cleanly (e.g. overlay menu open / reboot):
        heap_input_latch_update(&il, BTN_X_BIT, 4000ull * MS_NS);
        heap_input_latch_update(&il, 0ull, 4010ull * MS_NS);
        heap_input_latch_reset(&il, 0ull);
        assert(heap_input_latch_consume(&il, 0ull, 4050ull * MS_NS) == 0ull);
    }

    // 15. Render-thread CPU throughput helpers (O(1) gcopy block index, per-slot L0 UBO cache, RT bloom, pass keep-state, desc template):
    {
        static HeapGcopyBlockIndex idx;
        MockGcopyTable tbl = {0};
        heap_gcopy_idx_reset(&idx);

        // Slot 1: single 64 KB block [0x340010000, +0x400)
        tbl.addr[1] = 0x340010000ull; tbl.size[1] = 0x400ull; tbl.live[1] = true;
        heap_gcopy_idx_insert(&idx, 1u, tbl.addr[1], tbl.size[1]);
        // Slot 2: crosses 64 KB boundary [0x34002FF00, +0x400) -> blocks 0x34002 and 0x34003
        tbl.addr[2] = 0x34002FF00ull; tbl.size[2] = 0x400ull; tbl.live[2] = true;
        heap_gcopy_idx_insert(&idx, 2u, tbl.addr[2], tbl.size[2]);
        // Slot 3: unrelated block [0x340500000, +0x1000)
        tbl.addr[3] = 0x340500000ull; tbl.size[3] = 0x1000ull; tbl.live[3] = true;
        heap_gcopy_idx_insert(&idx, 3u, tbl.addr[3], tbl.size[3]);
        // Slot 4: huge > 2-block range [0x341000000, +0x40000) (256 KB)
        tbl.addr[4] = 0x341000000ull; tbl.size[4] = 0x40000ull; tbl.live[4] = true;
        heap_gcopy_idx_insert(&idx, 4u, tbl.addr[4], tbl.size[4]);

        // Invalidate inside slot 1's block: only visits slot 1 + huge slot 4 (never touches slot 2 or slot 3!)
        tbl.visits = 0;
        assert(heap_gcopy_idx_invalidate(&idx, 0x340010100ull, 0x340010140ull, mock_gcopy_drop, &tbl) == true);
        assert(tbl.live[1] == false && tbl.live[2] == true && tbl.live[3] == true && tbl.live[4] == true);
        assert(tbl.visits == 2);  // slot 1 + huge slot 4 only!

        // Repeat invalidation in slot 1's block: slot 1 was unlinked, so visits drops to 1 (huge slot 4 only)!
        tbl.visits = 0;
        assert(heap_gcopy_idx_invalidate(&idx, 0x340010100ull, 0x340010140ull, mock_gcopy_drop, &tbl) == true);
        assert(tbl.visits == 1);

        // Invalidate second half of cross-boundary slot 2 (in block 0x34003): invalidates slot 2 cleanly!
        assert(heap_gcopy_idx_invalidate(&idx, 0x340030000ull, 0x340030080ull, mock_gcopy_drop, &tbl) == true);
        assert(tbl.live[2] == false && tbl.live[3] == true && tbl.live[4] == true);

        // Invalidate inside huge slot 4: invalidates & removes it from huge[]!
        assert(heap_gcopy_idx_invalidate(&idx, 0x341020000ull, 0x341020100ull, mock_gcopy_drop, &tbl) == true);
        assert(tbl.live[4] == false && tbl.live[3] == true);
        assert(idx.nhuge == 0u);

        // Wide invalidation (> 4 aligned 64 KB blocks) returns false so caller safely runs linear fallback:
        assert(heap_gcopy_idx_invalidate(&idx, 0x340500000ull, 0x340560000ull, mock_gcopy_drop, &tbl) == false);
        assert(tbl.live[3] == true);

        // Overflowed index returns false so caller safely runs linear fallback:
        idx.overflow = true;
        assert(heap_gcopy_idx_invalidate(&idx, 0x340500000ull, 0x340500100ull, mock_gcopy_drop, &tbl) == false);
        heap_gcopy_idx_reset(&idx);
        assert(idx.overflow == false && idx.nnodes == 0u && idx.nhuge == 0u);

        // Per-(stage, slot) L0 UBO cache: multiple slots stay hot simultaneously, targeted range invalidation only evicts overlapping slot!
        HeapUboL0Cache l0 = {0};
        heap_ubo_l0_reset(&l0);
        uint64_t b = 0, o = 0, r = 0;
        const uint64_t AKEY = 0xAA0001ull, PSEQ = 42ull;
        heap_ubo_l0_store(&l0, 0, 0, AKEY, PSEQ, 0x340100000ull, 0x200ull, 0xB1ull, 0x100ull, 0x200ull); // VS cb3
        heap_ubo_l0_store(&l0, 0, 1, AKEY, PSEQ, 0x340200000ull, 0x400ull, 0xB1ull, 0x400ull, 0x400ull); // VS cb4
        heap_ubo_l0_store(&l0, 1, 0, AKEY, PSEQ, 0x340300000ull, 0x100ull, 0xB2ull, 0x800ull, 0x100ull); // FS cb3
        assert(heap_ubo_l0_lookup(&l0, 0, 0, AKEY, PSEQ, 0x340100000ull, 0x200ull, &b, &o, &r) && b == 0xB1ull && o == 0x100ull && r == 0x200ull);
        assert(heap_ubo_l0_lookup(&l0, 0, 1, AKEY, PSEQ, 0x340200000ull, 0x400ull, &b, &o, &r) && b == 0xB1ull && o == 0x400ull && r == 0x400ull);
        assert(heap_ubo_l0_lookup(&l0, 1, 0, AKEY, PSEQ, 0x340300000ull, 0x100ull, &b, &o, &r) && b == 0xB2ull && o == 0x800ull && r == 0x100ull);
        // UpdateUniformBuffer on VS cb3 invalidates ONLY VS cb3; VS cb4 & FS cb3 remain hot!
        heap_ubo_l0_invalidate_range(&l0, 0x340100080ull, 0x3401000C0ull);
        assert(!heap_ubo_l0_lookup(&l0, 0, 0, AKEY, PSEQ, 0x340100000ull, 0x200ull, &b, &o, &r));
        assert(heap_ubo_l0_lookup(&l0, 0, 1, AKEY, PSEQ, 0x340200000ull, 0x400ull, &b, &o, &r));
        assert(heap_ubo_l0_lookup(&l0, 1, 0, AKEY, PSEQ, 0x340300000ull, 0x100ull, &b, &o, &r));
        // Wrong pending_seq or active_key misses cleanly:
        assert(!heap_ubo_l0_lookup(&l0, 0, 1, AKEY, PSEQ + 1ull, 0x340200000ull, 0x400ull, &b, &o, &r));
        assert(!heap_ubo_l0_lookup(&l0, 0, 1, AKEY + 1ull, PSEQ, 0x340200000ull, 0x400ull, &b, &o, &r));

        // RT pointer bloom filter: zero false negatives!
        uint64_t rt0 = 0x7a12340000ull, rt1 = 0x7a12340280ull, depth = 0x7a12340500ull;
        uint64_t bloom = heap_rt_bloom_bit(rt0) | heap_rt_bloom_bit(rt1) | heap_rt_bloom_bit(depth);
        assert((bloom & heap_rt_bloom_bit(rt0)) != 0ull);
        assert((bloom & heap_rt_bloom_bit(rt1)) != 0ull);
        assert((bloom & heap_rt_bloom_bit(depth)) != 0ull);

        // Dynamic-rendering pass-boundary state preservation policy:
        assert(heap_pass_keep_state_should_enable(true, false, NULL) == true);   // Turnip dyn_render: on
        assert(heap_pass_keep_state_should_enable(true, true, NULL) == false);   // Mali: off by default
        assert(heap_pass_keep_state_should_enable(false, false, NULL) == false); // classic render pass: off
        assert(heap_pass_keep_state_should_enable(false, false, "1") == false);  // classic render pass: never forced on
        assert(heap_pass_keep_state_should_enable(true, false, "0") == false);   // explicit opt-out
        assert(heap_pass_keep_state_should_enable(true, true, "1") == true);     // explicit opt-in on Mali dyn_render

        // Vulkan 1.1 descriptor update template env toggle:
        assert(heap_desc_template_env_on(NULL) == true);
        assert(heap_desc_template_env_on("") == true);
        assert(heap_desc_template_env_on("1") == true);
        assert(heap_desc_template_env_on("0") == false);
    }

    // 16. Fast 8 MB font-atlas stride-sample + 30f safety, cross-submit ds_set_cache, per-stage dirty mask,
    //     coalesced submit chunk/split windows, and HeapPipeMru cache:
    {
        // 16a. 8 MB (2048x4096 R8 linear) font-atlas fast-check:
        const uint64_t ATLAS_SZ = 8ull << 20;
        uint8_t *atlas = (uint8_t *)calloc(1, (size_t)ATLAS_SZ);
        assert(atlas != NULL);
        for (uint64_t i = 0; i < ATLAS_SZ; i += 257) atlas[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);
        uint64_t h0 = heap_font_atlas_stride_sample(atlas, ATLAS_SZ);
        assert(h0 == heap_font_atlas_stride_sample(atlas, ATLAS_SZ));

        // Unchanged frames skip full 8 MB hash for 29 frames, then trigger safety full check on frame +30:
        for (uint64_t dt = 0; dt < HEAP_FONT_ATLAS_SAFETY_FRAMES; dt++)
            assert(heap_font_atlas_need_full_check(false, false, false, 100ull + dt, 100ull) == false);
        assert(heap_font_atlas_need_full_check(false, false, false, 100ull + HEAP_FONT_ATLAS_SAFETY_FRAMES, 100ull) == true);
        // WriteTexels, page-write tracker, or sample change triggers immediate same-frame full check:
        assert(heap_font_atlas_need_full_check(true, false, false, 101ull, 100ull) == true);
        assert(heap_font_atlas_need_full_check(false, true, false, 101ull, 100ull) == true);
        assert(heap_font_atlas_need_full_check(false, false, true, 101ull, 100ull) == true);

        // Staggered 64B/4KB column sampling catches single-byte edits across EVERY horizontal 64-byte band
        // (all 32 columns x 64 px = full 2048 px row width) on the exact same frame:
        const uint64_t test_pages[] = {0, 1, 7, 15, 31, 32, 513, 1024, 1535, 2047};
        for (size_t pi = 0; pi < sizeof test_pages / sizeof test_pages[0]; pi++) {
            uint64_t p = test_pages[pi];
            uint64_t col = (p * 64ull) & 4095ull;
            uint64_t off_first = p * 4096ull + col;
            uint64_t off_last = p * 4096ull + col + 63ull;
            atlas[off_first] ^= 0x01u;
            uint64_t hf = heap_font_atlas_stride_sample(atlas, ATLAS_SZ);
            assert(hf != h0);
            assert(heap_font_atlas_need_full_check(false, false, hf != h0, 101ull, 100ull) == true);
            atlas[off_first] ^= 0x01u;
            assert(heap_font_atlas_stride_sample(atlas, ATLAS_SZ) == h0);

            atlas[off_last] ^= 0x80u;
            uint64_t hl = heap_font_atlas_stride_sample(atlas, ATLAS_SZ);
            assert(hl != h0);
            atlas[off_last] ^= 0x80u;
            assert(heap_font_atlas_stride_sample(atlas, ATLAS_SZ) == h0);
        }

        // Single-byte edit at a NON-sampled byte inside an 8 MB atlas (guaranteed outside page 1234's 64B window):
        // even if WriteTexels & page-tracker didn't fire, the 30-frame exhaustive full-check STILL catches it!
        uint64_t p_ns = 1234ull;
        uint64_t col_ns = ((p_ns * 64ull) + 512ull) & 4095ull;  // outside [col, col+63]
        uint64_t off_ns = p_ns * 4096ull + col_ns;
        uint64_t sl_off = 0, sl_len = 0;
        uint32_t sl_idx = (uint32_t)(off_ns * HEAP_FONT_ATLAS_SLICES / ATLAS_SZ);
        heap_font_atlas_slice_range(ATLAS_SZ, sl_idx, &sl_off, &sl_len);
        uint64_t full_before = 1469598103934665603ull;
        for (uint64_t i = 0; i < sl_len; i++) full_before = (full_before ^ atlas[sl_off + i]) * 1099511628211ull;
        atlas[off_ns] ^= 0x5Au;
        uint64_t full_after = 1469598103934665603ull;
        for (uint64_t i = 0; i < sl_len; i++) full_after = (full_after ^ atlas[sl_off + i]) * 1099511628211ull;
        assert(full_after != full_before);
        bool caught_by_30f = false;
        for (uint64_t f = 101ull; f <= 100ull + HEAP_FONT_ATLAS_SAFETY_FRAMES; f++) {
            bool sc = heap_font_atlas_stride_sample(atlas, ATLAS_SZ) != h0;
            if (heap_font_atlas_need_full_check(false, false, sc, f, 100ull)) {
                uint64_t fh = 1469598103934665603ull;
                for (uint64_t i = 0; i < sl_len; i++) fh = (fh ^ atlas[sl_off + i]) * 1099511628211ull;
                if (fh != full_before) {
                    caught_by_30f = true;
                    break;
                }
            }
        }
        assert(caught_by_30f == true);
        // Tiny / edge buffer sizes:
        uint8_t tiny[37] = {1, 2, 3, 4, 5};
        uint64_t th0 = heap_font_atlas_stride_sample(tiny, sizeof tiny);
        tiny[36] ^= 1u;
        assert(heap_font_atlas_stride_sample(tiny, sizeof tiny) != th0);
        assert(heap_font_atlas_stride_sample(NULL, 0) == 0ull);
        free(atlas);

        // 16b. Cross-submit same-frame ds_set_cache validation:
        assert(heap_ds_cache_entry_valid(50ull, 50ull, 3ull, 3ull, 9u, 9u) == true);   // cross-submit same-frame hit!
        assert(heap_ds_cache_entry_valid(50ull, 51ull, 3ull, 3ull, 9u, 9u) == false);  // frame changed
        assert(heap_ds_cache_entry_valid(50ull, 50ull, 3ull, 4ull, 9u, 9u) == false);  // descriptor pool reset
        assert(heap_ds_cache_entry_valid(50ull, 50ull, 3ull, 3ull, 9u, 10u) == false); // view/image/ring invalidated
        assert(heap_ds_cache_entry_valid(0ull, 0ull, 3ull, 3ull, 9u, 9u) == false);    // uninitialized frame_id
        assert(heap_ds_cache_entry_valid(50ull, 50ull, 0ull, 0ull, 9u, 9u) == false);  // uninitialized pool_gen

        // 16c. Per-stage dirty-binding mask + bindless cbuf propagation:
        HeapStageDirty sd = {0};
        heap_stage_dirty_mark_all(&sd);
        assert(sd.all_dirty[0] && sd.all_dirty[1]);
        heap_stage_dirty_clear(&sd, 0);
        heap_stage_dirty_clear(&sd, 1);
        assert(!sd.all_dirty[0] && sd.ubo_mask[0] == 0u && !sd.tex_dirty[0]);
        // Binding only VS UBO slot 2 (e.g. object transform) leaves FS completely clean and VS textures clean:
        heap_stage_dirty_bind_ubos(&sd, 0, 2u, 1u);
        assert(sd.ubo_mask[0] == (1u << 2) && !sd.tex_dirty[0] && !(sd.ubo_mask[0] & HEAP_STAGE_DIRTY_CB0_BIT));
        assert(sd.ubo_mask[1] == 0u && !sd.tex_dirty[1]);
        // If shader reads bindless textures from slot 5 (not slot 2), tex_dirty stays false!
        heap_stage_dirty_apply_bindless(&sd, 0, 1u << 5);
        assert(!sd.tex_dirty[0]);
        // If shader reads bindless textures from slot 2, tex_dirty flips to true!
        heap_stage_dirty_apply_bindless(&sd, 0, 1u << 2);
        assert(sd.tex_dirty[0]);
        heap_stage_dirty_clear(&sd, 0);
        // CMD_UPDATE_UNIFORM_BUFFER targeted range invalidation:
        uint64_t uaddr[18] = {0}, usize[18] = {0};
        uaddr[0] = 0x340100000ull; usize[0] = 0x400ull;
        uaddr[4] = 0x340200000ull; usize[4] = 0x800ull;
        heap_stage_dirty_update_ubo_range(&sd, 1, uaddr, usize, 18, 0x340200100ull, 0x340200140ull);
        assert(sd.ubo_mask[1] == (1u << 4));  // only slot 4 dirty; slot 0 stays clean!
        heap_stage_dirty_bind_sbufs(&sd, 1);
        assert((sd.ubo_mask[1] & HEAP_STAGE_DIRTY_CB0_BIT) != 0u && sd.all_dirty[1]);
        heap_stage_dirty_bind_tex(&sd, 0);
        assert(sd.tex_dirty[0]);
        // Out-of-range stage index is safely ignored:
        heap_stage_dirty_bind_ubos(&sd, 5, 0u, 4u);
        heap_stage_dirty_clear(&sd, 5);

        // 16d. Coalesced submit chunk/split windows (Turnip = is_qualcomm=false, S22 tight RAM; p17 16/22 ms for 30 fps):
        assert(heap_vk_coalesce_chunk_us(false, false, true, true, NULL) == 16000L);   // p17 S22 tight RAM + coalesce -> 16 ms
        assert(heap_vk_coalesce_split_us(false, false, true, true, NULL) == 22000L);   // p17 S22 tight RAM + coalesce -> 22 ms
        assert(heap_vk_coalesce_chunk_us(false, false, true, false, NULL) == 4500L);   // coalesce=0 -> legacy 4.5 ms
        assert(heap_vk_coalesce_split_us(false, false, true, false, NULL) == 7500L);   // coalesce=0 -> legacy 7.5 ms
        assert(heap_vk_coalesce_chunk_us(true, false, true, true, NULL) == 0L);        // Qualcomm proprietary -> 0
        assert(heap_vk_coalesce_split_us(true, false, true, true, NULL) == 0L);
        assert(heap_vk_coalesce_chunk_us(false, false, true, true, "9000") == 9000L);  // explicit env override wins
        assert(heap_vk_coalesce_split_us(false, false, true, true, "11000") == 11000L);

        // 16e. Pipeline MRU cache hit/miss/invalidation rules:
        HeapPipeMru mru = {0};
        int dummy_pipe_a = 1, dummy_pipe_b = 2;
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 0u, false) == NULL);
        heap_pipe_mru_store(&mru, &dummy_pipe_a, 7ull, 2u, 0u);
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 0u, false) == &dummy_pipe_a);
        assert(heap_pipe_mru_hit(&mru, false, 7ull, 2u, 0u, false) == NULL);           // disabled -> miss
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 0u, true) == NULL);             // evicted -> miss
        assert(heap_pipe_mru_hit(&mru, true, 8ull, 2u, 0u, false) == NULL);            // state_gen changed -> miss
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 1u, 0u, false) == NULL);            // topo_class changed -> miss
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 1u, false) == NULL);            // pre_key changed -> miss
        // Evicting unrelated pipe B does NOT invalidate pipe A:
        heap_pipe_mru_invalidate(&mru, &dummy_pipe_b);
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 0u, false) == &dummy_pipe_a);
        // Evicting pipe A invalidates it:
        heap_pipe_mru_invalidate(&mru, &dummy_pipe_a);
        assert(heap_pipe_mru_hit(&mru, true, 7ull, 2u, 0u, false) == NULL);
        // NULL clears unconditionally:
        heap_pipe_mru_store(&mru, &dummy_pipe_b, 9ull, 0u, 0u);
        heap_pipe_mru_invalidate(&mru, NULL);
        assert(heap_pipe_mru_hit(&mru, true, 9ull, 0u, 0u, false) == NULL);
    }

    // 17. NEON 64-band 2-row-stride glyph atlas hashing, dirty-band partial upload spans, odd-row 60f check,
    //     and UBO fast hash / streaming detector / L1 recent ring / block-index chain guard / gcopy_big bloom:
    {
        // 17a. NEON vs scalar bit-exactness across aligned and unaligned row widths + parities:
        const uint32_t widths[] = {64u, 72u, 77u, 256u, 2048u};
        uint8_t *buf = (uint8_t *)calloc(1, 2048u * 128u);
        assert(buf != NULL);
        for (size_t i = 0; i < 2048u * 128u; i++) buf[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        for (size_t wi = 0; wi < sizeof widths / sizeof widths[0]; wi++) {
            uint32_t w = widths[wi];
            uint64_t stride = (uint64_t)w + 16ull;
            for (uint32_t parity = 0; parity <= 1u; parity++) {
                uint64_t h_neon = heap_font_atlas_hash_band_2row(buf, w, stride, 0u, 64u, parity, 7u);
                uint64_t h_scal = heap_font_atlas_hash_band_2row_scalar(buf, w, stride, 0u, 64u, parity, 7u);
                assert(h_neon == h_scal);
            }
        }
        free(buf);

        // 17b. Full 2048x4096 R8 linear glyph atlas (8 MB, 64 bands x 64 rows):
        const uint32_t FA_W = 2048u, FA_H = 4096u;
        uint8_t *fa = (uint8_t *)calloc(1, (size_t)FA_W * FA_H);
        assert(fa != NULL);
        for (uint32_t y = 0; y < FA_H; y += 5) fa[(size_t)y * FA_W + (y * 17u) % FA_W] = (uint8_t)(y & 0xFFu);
        uint64_t base_even[HEAP_FONT_ATLAS_BANDS], cur_even[HEAP_FONT_ATLAS_BANDS];
        uint64_t base_odd[HEAP_FONT_ATLAS_BANDS], cur_odd[HEAP_FONT_ATLAS_BANDS];
        assert(heap_font_atlas_hash_bands_2row(fa, FA_W, FA_W, FA_H, 0u, base_even) == 64u);
        assert(heap_font_atlas_hash_bands_2row(fa, FA_W, FA_W, FA_H, 1u, base_odd) == 64u);

        // Any 2x2 glyph at ANY horizontal column (including col 0, 63, 64, 511, 1023, 2046) in ANY band is caught
        // on the EXACT same frame (even-row pass alone)!
        const uint32_t cols[] = {0u, 1u, 63u, 64u, 255u, 513u, 1023u, 1500u, 2046u};
        const uint32_t bands[] = {0u, 1u, 15u, 31u, 48u, 63u};
        for (size_t bi = 0; bi < sizeof bands / sizeof bands[0]; bi++) {
            uint32_t b = bands[bi];
            uint32_t y0 = b * 64u + 11u;  // starts on odd row -> 2px tall touches row y0+1 (even)!
            for (size_t ci = 0; ci < sizeof cols / sizeof cols[0]; ci++) {
                uint32_t x = cols[ci];
                fa[(size_t)y0 * FA_W + x] ^= 0xFFu;
                fa[(size_t)(y0 + 1u) * FA_W + x] ^= 0xFFu;
                heap_font_atlas_hash_bands_2row(fa, FA_W, FA_W, FA_H, 0u, cur_even);
                uint64_t dm = heap_font_atlas_band_dirty_mask(base_even, cur_even, 64u);
                assert(dm == (1ull << b));
                assert(heap_font_atlas_band_use_partial(dm) == true);
                uint32_t sy[HEAP_FONT_ATLAS_BANDS], sh[HEAP_FONT_ATLAS_BANDS];
                assert(heap_font_atlas_band_dirty_spans(dm, 64u, FA_H, sy, sh) == 1);
                assert(sy[0] == b * 64u && sh[0] == 64u);
                fa[(size_t)y0 * FA_W + x] ^= 0xFFu;
                fa[(size_t)(y0 + 1u) * FA_W + x] ^= 0xFFu;
            }
        }

        // Zero-XOR collision resistance: swapping two 64B blocks or swapping two rows inside a band changes hash!
        for (uint32_t i = 0; i < 64u; i++) {
            fa[(size_t)128u * FA_W + i] = (uint8_t)(i + 1u);
            fa[(size_t)128u * FA_W + 64u + i] = (uint8_t)(200u - i);
        }
        uint64_t h_before_swap = heap_font_atlas_hash_band_2row(fa, FA_W, FA_W, 128u, 192u, 0u, 2u);
        for (uint32_t i = 0; i < 64u; i++) {
            uint8_t tmp = fa[(size_t)128u * FA_W + i];
            fa[(size_t)128u * FA_W + i] = fa[(size_t)128u * FA_W + 64u + i];
            fa[(size_t)128u * FA_W + 64u + i] = tmp;
        }
        uint64_t h_after_blk_swap = heap_font_atlas_hash_band_2row(fa, FA_W, FA_W, 128u, 192u, 0u, 2u);
        assert(h_after_blk_swap != h_before_swap);
        // Row swap within the same band (row 128 <-> row 130):
        for (uint32_t i = 0; i < 128u; i++) {
            uint8_t tmp = fa[(size_t)128u * FA_W + i];
            fa[(size_t)128u * FA_W + i] = fa[(size_t)130u * FA_W + i];
            fa[(size_t)130u * FA_W + i] = tmp;
        }
        uint64_t h_after_row_swap = heap_font_atlas_hash_band_2row(fa, FA_W, FA_W, 128u, 192u, 0u, 2u);
        assert(h_after_row_swap != h_after_blk_swap);

        // MSB (0x80) flip on EVERY byte of the final 64 B of the last even row of band 2 (zero bit-63 cancellation):
        uint64_t h_msb_base = heap_font_atlas_hash_band_2row(fa, FA_W, FA_W, 128u, 192u, 0u, 2u);
        for (uint32_t x = FA_W - 64u; x < FA_W; x++) {
            fa[(size_t)190u * FA_W + x] ^= 0x80u;
            assert(heap_font_atlas_hash_band_2row(fa, FA_W, FA_W, 128u, 192u, 0u, 2u) != h_msb_base);
            fa[(size_t)190u * FA_W + x] ^= 0x80u;
        }
        // 1-px-tall horizontal line strictly on an odd row (y = 321, band 5) is caught by the 60-frame odd-row parity check:
        heap_font_atlas_hash_bands_2row(fa, FA_W, FA_W, FA_H, 1u, base_odd);
        fa[(size_t)321u * FA_W + 1777u] ^= 0xA5u;
        heap_font_atlas_hash_bands_2row(fa, FA_W, FA_W, FA_H, 1u, cur_odd);
        assert(heap_font_atlas_band_dirty_mask(base_odd, cur_odd, 64u) == (1ull << 5));
        assert(heap_font_atlas_need_odd_check(false, false, 159ull, 100ull) == false);
        assert(heap_font_atlas_need_odd_check(false, false, 160ull, 100ull) == true);
        assert(heap_font_atlas_need_odd_check(true, false, 101ull, 100ull) == true);

        // Dirty-band coalescing and > 16 band full-upload fallback:
        uint32_t sy[HEAP_FONT_ATLAS_BANDS], sh[HEAP_FONT_ATLAS_BANDS];
        uint64_t m_adj = (1ull << 4) | (1ull << 5) | (1ull << 10);
        assert(heap_font_atlas_band_use_partial(m_adj) == true);
        assert(heap_font_atlas_band_dirty_spans(m_adj, 64u, FA_H, sy, sh) == 2);
        assert(sy[0] == 256u && sh[0] == 128u && sy[1] == 640u && sh[1] == 64u);
        assert(heap_font_atlas_band_use_partial((1ull << 16) - 1ull) == true);   // 16 bands -> partial
        assert(heap_font_atlas_band_use_partial((1ull << 17) - 1ull) == false);  // 17 bands -> full upload fallback
        free(fa);

        // 17c. UBO fast NEON/64-bit hash, streaming detector, L1 recent ring, g_gcopy_idx depth guard, gcopy_big bloom:
        uint8_t ubuf[2048];
        for (size_t i = 0; i < sizeof ubuf; i++) ubuf[i] = (uint8_t)((i * 29u + 3u) & 0xFFu);
        uint64_t uh0 = heap_ubo_fast_hash(ubuf, sizeof ubuf);
        ubuf[0] ^= 1u;
        assert(heap_ubo_fast_hash(ubuf, sizeof ubuf) != uh0);
        ubuf[0] ^= 1u;
        ubuf[2047] ^= 0x80u;
        assert(heap_ubo_fast_hash(ubuf, sizeof ubuf) != uh0);
        ubuf[2047] ^= 0x80u;
        assert(heap_ubo_fast_hash(ubuf, sizeof ubuf) == uh0);
        // Small non-64B size:
        uint64_t uh32 = heap_ubo_fast_hash(ubuf, 32u);
        ubuf[31] ^= 1u;
        assert(heap_ubo_fast_hash(ubuf, 32u) != uh32);

        // Streaming small-UBO detector:
        HeapUboStreamTracker st_trk = {0};
        assert(heap_ubo_stream_observe(&st_trk, 0, 0, 0x340100000ull, 256u) == false);  // first obs
        assert(heap_ubo_stream_observe(&st_trk, 0, 0, 0x340100100ull, 256u) == false);  // streak 1
        assert(heap_ubo_stream_observe(&st_trk, 0, 0, 0x340100200ull, 256u) == true);   // streak 2 -> streaming!
        assert(heap_ubo_stream_observe(&st_trk, 0, 0, 0x340100300ull, 256u) == true);   // streak 3 -> streaming!
        assert(heap_ubo_stream_observe(&st_trk, 0, 0, 0x340100300ull, 256u) == false);  // repeated addr -> resets streak!
        assert(heap_ubo_stream_observe(&st_trk, 0, 1, 0x340100000ull, 1024u) == false); // > 512 B never treated as small streaming

        // 8-entry L1 recent ring + range invalidation:
        HeapUboRecentRing rr = {0};
        uint64_t rb = 0; uint32_t ro = 0;
        heap_ubo_recent_store(&rr, 77ull, 5u, 0x340100200ull, 256u, 0xABCDull, 512u);
        assert(heap_ubo_recent_lookup(&rr, 77ull, 5u, 0x340100200ull, 256u, true, &rb, &ro) == true);
        assert(rb == 0xABCDull && ro == 512u);
        assert(heap_ubo_recent_lookup(&rr, 77ull, 5u, 0x340100200ull, 128u, true, &rb, &ro) == true);  // allow_larger
        assert(heap_ubo_recent_lookup(&rr, 77ull, 6u, 0x340100200ull, 256u, true, &rb, &ro) == false); // wrong sub_seq
        heap_ubo_recent_invalidate_range(&rr, 0x340100280ull, 0x3401002C0ull);
        assert(heap_ubo_recent_lookup(&rr, 77ull, 5u, 0x340100200ull, 256u, true, &rb, &ro) == false); // invalidated!

        // HeapGcopyBlockIndex small-insert chain depth guard & same-block check:
        static HeapGcopyBlockIndex gidx;
        heap_gcopy_idx_reset(&gidx);
        assert(heap_gcopy_idx_same_blocks(0x340100100ull, 256u, 0x340100500ull, 512u) == true);
        assert(heap_gcopy_idx_same_blocks(0x340100100ull, 256u, 0x340110100ull, 256u) == false);
        for (uint16_t s = 0; s < (uint16_t)HEAP_GCOPY_IDX_SMALL_MAX_CHAIN; s++) {
            assert(heap_gcopy_idx_allow_small_insert(&gidx, 0x340200000ull + s * 256ull, 256u) == true);
            heap_gcopy_idx_insert(&gidx, s, 0x340200000ull + s * 256ull, 256u);
        }
        // Once bucket reaches HEAP_GCOPY_IDX_SMALL_MAX_CHAIN, small UBOs stop chaining into that bucket:
        assert(heap_gcopy_idx_allow_small_insert(&gidx, 0x340204000ull, 256u) == false);
        // Unrelated 64 KB block still allows small inserts:
        assert(heap_gcopy_idx_allow_small_insert(&gidx, 0x340300000ull, 256u) == true);

        // gcopy_big 64 KB block bloom filter:
        uint64_t bmask = heap_gcopy_big_bloom_mask(0x340500000ull, 0x10000ull);
        assert((bmask & heap_gcopy_big_blk_bit(0x340500000ull >> 16)) != 0ull);
        assert((bmask & heap_gcopy_big_blk_bit(0x34050F000ull >> 16)) != 0ull);
    }

    // 18. S22 p7 4-part pass tests:
    //     (1) 8-row rotating NEON glyph atlas hash + scratch all-phase bit-identity + FlushMappedRange row mapping
    //     (2) UBO L0 cross-submit/prefix hits, RecentRing cross-submit, 2 KB streaming detector, pow2 alignment
    //     (3) Progressive low-yield eviction backoff (90/180/300f), prealloc_v2, orphaned mipmapped RS_SCENE RT trim
    //     (4) gpufloor headroom==1.00 non-blocking when batt < 42.5 C && thermal <= 3 (Stage 2 minute-6 fix)
    {
        // 18a. Part 1: 8-row rotating NEON hash vs scalar + scratch all-phase bit-identity + FlushMappedRange mapping:
        const uint32_t W = 2048u, H = 4096u;
        uint8_t *fa = (uint8_t *)calloc(1, (size_t)W * H);
        assert(fa != NULL);
        for (uint32_t y = 0; y < H; y += 3) fa[(size_t)y * W + ((y * 37u) % W)] = (uint8_t)((y * 13u + 7u) & 0xFFu);

        // Bit-identical scalar vs NEON across all 8 phases and non-64B-aligned widths:
        for (uint32_t ph = 0u; ph < 8u; ph++) {
            uint64_t h_s = heap_font_atlas_hash_band_strided_scalar(fa, W, W, 192u, 256u, ph, 8u, 3u);
            uint64_t h_n = heap_font_atlas_hash_band_strided(fa, W, W, 192u, 256u, ph, 8u, 3u);
            assert(h_s == h_n);
            uint64_t h_s2 = heap_font_atlas_hash_band_strided_scalar(fa, 77u, 128u, 0u, 64u, ph, 8u, 0u);
            uint64_t h_n2 = heap_font_atlas_hash_band_strided(fa, 77u, 128u, 0u, 64u, ph, 8u, 0u);
            assert(h_s2 == h_n2);
        }

        // Seed all 8 phases for all 64 bands, then verify ANY 8x8 glyph at ANY column/band is caught on phase 0 immediately:
        uint64_t ph_base[8][HEAP_FONT_ATLAS_BANDS], ph_cur[HEAP_FONT_ATLAS_BANDS];
        for (uint32_t ph = 0u; ph < 8u; ph++)
            assert(heap_font_atlas_hash_bands_8row(fa, W, W, H, ph, ph_base[ph]) == 64u);

        const uint32_t test_cols[] = {0u, 63u, 64u, 513u, 1024u, 2040u};
        for (size_t ci = 0; ci < sizeof test_cols / sizeof test_cols[0]; ci++) {
            uint32_t x = test_cols[ci];
            uint32_t band = 17u;
            uint32_t y0 = band * 64u + 13u;  // 8px glyph spans rows [y0..y0+7] -> intersects EVERY phase 0..7!
            for (uint32_t dy = 0u; dy < 8u; dy++) fa[(size_t)(y0 + dy) * W + x] ^= 0x5Au;
            for (uint32_t ph = 0u; ph < 8u; ph++) {
                heap_font_atlas_hash_bands_8row(fa, W, W, H, ph, ph_cur);
                assert(heap_font_atlas_band_dirty_mask(ph_base[ph], ph_cur, 64u) == (1ull << band));
            }
            // Verify scratch-buffer all-phase rehash (buf_y0 = band*64 > 0) is BIT-IDENTICAL to full-atlas hashes:
            uint64_t scratch_h[8];
            const uint8_t *band_ptr = fa + (size_t)(band * 64u) * W;
            heap_font_atlas_hash_band_all_phases(band_ptr, band * 64u, W, W, band * 64u, (band + 1u) * 64u, band, scratch_h);
            for (uint32_t ph = 0u; ph < 8u; ph++) {
                heap_font_atlas_hash_bands_8row(fa, W, W, H, ph, ph_cur);
                assert(scratch_h[ph] == ph_cur[band]);
            }
            for (uint32_t dy = 0u; dy < 8u; dy++) fa[(size_t)(y0 + dy) * W + x] ^= 0x5Au;
        }
        // Single 1-px change on row y = 1024 + 5 (band 16, phase 5) caught by phase 5:
        fa[(size_t)1029u * W + 1999u] ^= 0x80u;
        heap_font_atlas_hash_bands_8row(fa, W, W, H, 5u, ph_cur);
        assert(heap_font_atlas_band_dirty_mask(ph_base[5], ph_cur, 64u) == (1ull << 16));
        free(fa);

        // FlushMappedRange -> linear atlas row-span intersection:
        uint32_t fy0 = 0, fh = 0;
        uint64_t fa_addr = 0x350000000ull;
        assert(heap_font_atlas_flush_row_span(fa_addr, 0ull, 2048ull, 4096u, fa_addr - 4096ull, 4096ull, &fy0, &fh) == false);
        assert(heap_font_atlas_flush_row_span(fa_addr, 0ull, 2048ull, 4096u, fa_addr + 8388608ull, 4096ull, &fy0, &fh) == false);
        assert(heap_font_atlas_flush_row_span(fa_addr, 0ull, 2048ull, 4096u, fa_addr + 2048ull * 100u + 512u, 4096ull, &fy0, &fh) == true);
        assert(fy0 == 100u && fh == 3u);  // [100*2048+512, 102*2048+512) spans rows 100, 101, 102
        assert(heap_font_atlas_flush_row_span(fa_addr, 0ull, 2048ull, 4096u, fa_addr - 1024ull, 5120ull, &fy0, &fh) == true);
        assert(fy0 == 0u && fh == 2u);    // clamped to [0, 4096) -> rows 0..1

        // 18b. Part 2: UBO L0 cross-submit + prefix hits, RecentRing cross-submit, 2 KB streaming detector:
        HeapUboL0Cache l0 = {0};
        uint64_t ob = 0, oo = 0, orng = 0;
        heap_ubo_l0_store(&l0, 0, 1, 999ull, 10ull, 0x340800000ull, 1024ull, 0xBEEFull, 4096ull, 1024ull);
        // Same submission, smaller declared cbuf_size (prefix hit returns requested size 512):
        assert(heap_ubo_l0_lookup_ex(&l0, 0, 1, true, 999ull, 10ull, 0x340800000ull, 512ull, &ob, &oo, &orng) == true);
        assert(ob == 0xBEEFull && oo == 4096ull && orng == 512ull);
        // Cross-submission hit when fdedup==true (pending_seq 11 != 10):
        assert(heap_ubo_l0_lookup_ex(&l0, 0, 1, true, 999ull, 11ull, 0x340800000ull, 1024ull, &ob, &oo, &orng) == true);
        assert(ob == 0xBEEFull && oo == 4096ull && orng == 1024ull);
        // Cross-submission rejected when fdedup==false:
        assert(heap_ubo_l0_lookup_ex(&l0, 0, 1, false, 999ull, 11ull, 0x340800000ull, 1024ull, &ob, &oo, &orng) == false);
        // Larger size request misses cleanly:
        assert(heap_ubo_l0_lookup_ex(&l0, 0, 1, true, 999ull, 10ull, 0x340800000ull, 2048ull, &ob, &oo, &orng) == false);

        HeapUboRecentRing rr2 = {0};
        uint64_t rb2 = 0; uint32_t ro2 = 0;
        heap_ubo_recent_store(&rr2, 88ull, 5u, 0x340900000ull, 1024u, 0xCAFEull, 64u);
        assert(heap_ubo_recent_lookup_ex(&rr2, true, 88ull, 9u, 0x340900000ull, 1024u, true, &rb2, &ro2) == true);
        assert(rb2 == 0xCAFEull && ro2 == 64u);
        assert(heap_ubo_recent_lookup_ex(&rr2, false, 88ull, 9u, 0x340900000ull, 1024u, true, &rb2, &ro2) == false);

        HeapUboStreamTracker st2 = {0};
        assert(heap_ubo_stream_observe_ex(&st2, 1, 2, 0x340A00000ull, 1536u, HEAP_UBO_EPHEMERAL_MAX_BYTES, HEAP_UBO_EPHEMERAL_MAX_STEP) == false);
        assert(heap_ubo_stream_observe_ex(&st2, 1, 2, 0x340A00800ull, 1536u, HEAP_UBO_EPHEMERAL_MAX_BYTES, HEAP_UBO_EPHEMERAL_MAX_STEP) == false);
        assert(heap_ubo_stream_observe_ex(&st2, 1, 2, 0x340A01000ull, 1536u, HEAP_UBO_EPHEMERAL_MAX_BYTES, HEAP_UBO_EPHEMERAL_MAX_STEP) == true);
        // 64B pow2 direct alignment:
        assert(heap_ubo_direct_eligible(true, true, 0x340000040ull, 256ull, 0x340000000ull, 0x80000000ull, 64ull, 65536ull, false, false, false, false, false, false) == true);
        assert(heap_ubo_direct_eligible(true, true, 0x340000020ull, 256ull, 0x340000000ull, 0x80000000ull, 64ull, 65536ull, false, false, false, false, false, false) == false);

        // 18c. Part 3: Progressive low-yield backoff, prealloc_v2, orphaned mipmapped RS_SCENE RT trim:
        assert(heap_tex_low_yield_backoff_frames(0u) == 0ull);
        assert(heap_tex_low_yield_backoff_frames(1u) == 90ull);
        assert(heap_tex_low_yield_backoff_frames(2u) == 180ull);
        assert(heap_tex_low_yield_backoff_frames(3u) == 300ull);
        assert(heap_tex_evict_cooldown_frames_ex(false, 2u) == 180ull);
        assert(heap_tex_evict_cooldown_frames_ex(false, 3u) == 300ull);
        assert(heap_tex_evict_cooldown_frames_ex(true, 3u) == 90ull);  // emergency caps backoff at 90f

        const uint64_t bud330 = 330ull << 20;
        // faux123 working set at 325/330 MB + 6 MB alloc (projected 331 MB <= 346 MB emergency ceiling): NO churn!
        assert(heap_tex_prealloc_should_evict_v2(325ull << 20, bud330, 6ull << 20, 500ull, 0ull, 0u) == false);
        // Projected > 346 MB emergency ceiling -> triggers immediately!
        assert(heap_tex_prealloc_should_evict_v2(325ull << 20, bud330, 22ull << 20, 500ull, 0ull, 0u) == true);
        // Already over budget (332 MB) + 6 MB alloc -> triggers after cooldown:
        assert(heap_tex_prealloc_should_evict_v2(332ull << 20, bud330, 6ull << 20, 500ull, 100ull, 1u) == true);
        assert(heap_tex_prealloc_should_evict_v2(332ull << 20, bud330, 6ull << 20, 500ull, 450ull, 1u) == false);

        // Orphaned dynamic-resolution mipmapped RS_SCENE RT (levels=6, layers=1, target=1, rs_group=1):
        HeapTexEvictInfo mip_rt = {
            .alloc_bytes = 12ull << 20, .last_seq = 10, .last_frame = 100, .width = 1600, .height = 900,
            .levels = 6, .layers = 1, .target = 1, .rs_group = 1, .has_image = true, .gpu_owned = true, .in_world = true,
        };
        assert(heap_stale_rt_evict_eligible(&mip_rt, 20, 240, 60) == false);  // idle 140 < 150 -> protected
        assert(heap_stale_rt_evict_eligible(&mip_rt, 20, 250, 60) == true);   // idle 150 >= 150 -> evicted!
        mip_rt.rs_group = 0;  // RS_NONE mipmapped RT (persistent terrain/shadow) stays strictly protected!
        assert(heap_stale_rt_evict_eligible(&mip_rt, 20, 1000, 60) == false);
        mip_rt.rs_group = 2;  // RS_OUT mipmapped RT stays protected!
        assert(heap_stale_rt_evict_eligible(&mip_rt, 20, 1000, 60) == false);

        // 18d. Part 4: gpufloor headroom==1.00 must NOT block batt < 42.5 C && thermal <= 3:
        GpuFloorSmart gfs = {0};
        gpufloor_smart_update(&gfs, 1000000000ull, 0ull, 39600, 3, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        gpufloor_smart_update(&gfs, 1500000000ull, 95000000ull, 39600, 3, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);  // 19% gpuwait
        assert(gfs.gpu_bound == true);
        assert(gfs.temp_hot == false);
        assert(gpufloor_smart_allow_auto(&gfs) == true);

        // Even after latching temp_hot (e.g. startup batt=-1 + headroom=1000 or brief 42.5 C excursion),
        // headroom==1.00 must NOT keep temp_hot latched once thermal <= 2 (at 41.0 C) or batt <= 40.5 C at thermal 3:
        GpuFloorSmart gfs2 = {0};
        gpufloor_smart_update(&gfs2, 1000000000ull, 0ull, -1, 3, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        assert(gfs2.temp_hot == true);  // batt unavailable -> headroom/thermal fallback latches
        // Real batt arrives at 41.0 C with thermal=2 and S22 headroom still 1.00 -> MUST clear!
        gpufloor_smart_update(&gfs2, 1500000000ull, 95000000ull, 41000, 2, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        assert(gfs2.temp_hot == false);
        assert(gpufloor_smart_allow_auto(&gfs2) == true);

        // Latch at batt=42.5 C + thermal=3, then cool to 39.6 C + thermal=3 with headroom=1.00 -> MUST clear!
        gpufloor_smart_update(&gfs2, 2000000000ull, 190000000ull, 42500, 3, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        assert(gfs2.temp_hot == true);
        gpufloor_smart_update(&gfs2, 2500000000ull, 285000000ull, 39600, 3, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        assert(gfs2.temp_hot == false);
        assert(gpufloor_smart_allow_auto(&gfs2) == true);

        // Thermal 4 (CRITICAL) and batt >= 43.0 C STILL hard-disable:
        gpufloor_smart_update(&gfs2, 3000000000ull, 380000000ull, 39600, 4, 1000, GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        assert(gfs2.temp_hot == true);
        assert(gpufloor_smart_allow_auto(&gfs2) == false);
    }

    // 19. p8 deep root-cause glyph atlas fix: 100%-all-row NEON 64-band hashing (bit-exact NEON vs scalar,
    //     zero row-phase or band-boundary blind spots, packed packet-buffer rehash exactness, post-copy diff).
    {
        const uint32_t W = 2048u, H = 4096u;
        uint8_t *fa = calloc((size_t)W * H, 1);
        assert(fa != NULL);
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < 64u; x++) fa[(size_t)y * W + x * 32u] = (uint8_t)((y * 37u + x * 13u) & 0xFFu);
        }
        uint64_t base_h[HEAP_FONT_ATLAS_BANDS] = {0}, cur_h[HEAP_FONT_ATLAS_BANDS] = {0};
        assert(heap_font_atlas_hash_bands_all_rows(fa, W, W, H, base_h) == 64u);
        // Bit-identical NEON vs scalar on all 64 bands (both buf_y0==0 and buf_y0>0):
        for (uint32_t b = 0u; b < 64u; b++) {
            uint32_t y0 = 0u, y1 = 0u;
            heap_font_atlas_band_rows(b, 64u, H, &y0, &y1);
            uint64_t hs = heap_font_atlas_hash_band_all_rows_scalar_ex(fa, 0u, W, W, y0, y1, b);
            uint64_t hn = heap_font_atlas_hash_band_all_rows_ex(fa, 0u, W, W, y0, y1, b);
            uint64_t hrel_n = heap_font_atlas_hash_band_all_rows_ex(fa + (size_t)y0 * W, y0, W, W, y0, y1, b);
            uint64_t hrel_s = heap_font_atlas_hash_band_all_rows_scalar_ex(fa + (size_t)y0 * W, y0, W, W, y0, y1, b);
            assert(hs == base_h[b] && hn == base_h[b] && hrel_n == base_h[b] && hrel_s == base_h[b]);
        }
        // Non-multiple-of-64 width & padded stride NEON vs scalar parity:
        {
            uint8_t odd_buf[16 * 100];
            for (size_t i = 0; i < sizeof odd_buf; i++) odd_buf[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
            uint64_t os = heap_font_atlas_hash_band_all_rows_scalar_ex(odd_buf, 128u, 75u, 100ull, 128u, 144u, 2u);
            uint64_t on = heap_font_atlas_hash_band_all_rows_ex(odd_buf, 128u, 75u, 100ull, 128u, 144u, 2u);
            assert(os == on && os != 0ull);
        }
        // Single 1-pixel change on EVERY row across the band 0/1 boundary (rows 60..67) is caught IMMEDIATELY:
        for (uint32_t row = 60u; row < 68u; row++) {
            uint32_t expected_band = row / 64u;
            uint32_t col = (row * 251u) % W;
            fa[(size_t)row * W + col] ^= 0x01u;
            assert(heap_font_atlas_hash_bands_all_rows(fa, W, W, H, cur_h) == 64u);
            uint64_t dm = heap_font_atlas_band_dirty_mask(base_h, cur_h, 64u);
            assert(dm == (1ull << expected_band));
            fa[(size_t)row * W + col] ^= 0x01u;
        }
        // Multi-band straddling glyph (bands 2 & 3) -> coalesced packet snapshot rehash + post-copy concurrent write:
        fa[(size_t)191u * W + 17u] ^= 0xFFu;  // last row of band 2
        fa[(size_t)192u * W + 17u] ^= 0xFFu;  // first row of band 3
        assert(heap_font_atlas_hash_bands_all_rows(fa, W, W, H, cur_h) == 64u);
        uint64_t dm = heap_font_atlas_band_dirty_mask(base_h, cur_h, 64u);
        assert(dm == ((1ull << 2) | (1ull << 3)));
        uint32_t sy0[HEAP_FONT_ATLAS_BANDS], sh[HEAP_FONT_ATLAS_BANDS];
        assert(heap_font_atlas_band_dirty_spans(dm, 64u, H, sy0, sh) == 1);
        assert(sy0[0] == 128u && sh[0] == 128u);
        uint8_t *pkt = malloc((size_t)W * sh[0]);
        assert(pkt != NULL);
        memcpy(pkt, fa + (size_t)sy0[0] * W, (size_t)W * sh[0]);
        // Rehash bands 2 & 3 from pkt (buf_y0 = 128) -> must match live cur_h bit-for-bit:
        for (uint32_t bi = 2u; bi <= 3u; bi++) {
            uint32_t by0 = 0u, by1 = 0u;
            heap_font_atlas_band_rows(bi, 64u, H, &by0, &by1);
            base_h[bi] = heap_font_atlas_hash_band_all_rows_ex(pkt, sy0[0], W, W, by0, by1, bi);
            assert(base_h[bi] == cur_h[bi]);
        }
        // Simulate concurrent worker writing another glyph into band 3 right AFTER pkt memcpy -> next submit catches it!
        fa[(size_t)215u * W + 900u] ^= 0x42u;
        assert(heap_font_atlas_hash_bands_all_rows(fa, W, W, H, cur_h) == 64u);
        assert(heap_font_atlas_band_dirty_mask(base_h, cur_h, 64u) == (1ull << 3));
        free(pkt);
        free(fa);

        // Sync-lag HEAP_BASE dynamic UI/2D VB/IB ring protection (3D stays 100% direct!):
        const uint64_t hb = 0x340000000ull, hsz = 0x80000000ull;
        // sync_lag OFF -> always allow direct binding:
        assert(heap_vb_direct_allow_synclag(false, true, hb + 0x1000ull, hb, hsz, 4096ull, 1024ull) == true);
        // ALIAS_BASE (outside HEAP_BASE) -> stays on alias vcache:
        assert(heap_vb_direct_allow_synclag(true, true, 0x200010000ull, hb, hsz, 4096ull, 1024ull) == true);
        // sync_lag ON + UI/2D Tier 2 (RS_OUT / offscreen single-mip RS_NONE) copies up to 4 MB reach (even inside huge pool):
        assert(heap_vb_direct_allow_synclag(true, true, hb + 0x1000ull, hb, hsz, 16ull << 20, 4096ull) == false);
        assert(heap_vb_direct_allow_synclag(true, true, hb + 0x1000ull, hb, hsz, 16ull << 20, 256ull << 10) == false);
        assert(heap_vb_direct_allow_synclag(true, true, hb + 0x1000ull, hb, hsz, 16ull << 20, 512ull << 10) == false);
        assert(heap_vb_direct_allow_synclag(true, true, hb + 0x1000ull, hb, hsz, 16ull << 20, 4ull << 20) == false);
        // UI/2D reach > 4 MB -> stays direct (bounded ring traffic):
        assert(heap_vb_direct_allow_synclag(true, true, hb + 0x1000ull, hb, hsz, 16ull << 20, 8ull << 20) == true);
        // Tier 1 (depthless RS_SCENE 2D/UI capture) copies up to 512 KB, stays direct > 512 KB:
        assert(heap_vb_direct_allow_synclag_ex(true, HEAP_SYNCLAG_UI_DEPTHLESS_SCENE, hb + 0x1000ull, hb, hsz, 16ull << 20, 512ull << 10) == false);
        assert(heap_vb_direct_allow_synclag_ex(true, HEAP_SYNCLAG_UI_DEPTHLESS_SCENE, hb + 0x1000ull, hb, hsz, 16ull << 20, 1ull << 20) == true);
        // sync_lag ON + 3D world/foliage/shadow VBs/IBs (including <= 64 KB) -> stay 100% direct!
        assert(heap_vb_direct_allow_synclag(true, false, hb + 0x2000ull, hb, hsz, 65536ull, 65536ull) == true);
        assert(heap_vb_direct_allow_synclag(true, false, hb + 0x2000ull, hb, hsz, 4096ull, 4096ull) == true);
        assert(heap_vb_direct_allow_synclag(true, false, hb + 0x2000ull, hb, hsz, 4ull << 20, 4096ull) == true);
        // Synclag UI/2D target tier classification (covers depth-tested UI, half-res RS_OUT, 0x3F, offscreen RS_NONE, depthless 16:9 RS_SCENE):
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 0u, 1u, 1u, 1u, 1u, 2u, false, true, true) == HEAP_SYNCLAG_UI_FULL);   // RS_OUT + depth test
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, false, true, true) == HEAP_SYNCLAG_UI_FULL);   // DISPLAY flag + depth test
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 1u, 1u, 0u, false, true, true) == HEAP_SYNCLAG_UI_FULL);   // RS_NONE single-mip + depth test
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 4u, 1u, 0u, false, false, false) == HEAP_SYNCLAG_UI_NONE); // mipmapped RS_NONE probe
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 1u, 1u, 1u, false, false, false) == HEAP_SYNCLAG_UI_DEPTHLESS_SCENE); // depthless RS_SCENE
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 1u, 1u, 1u, false, true, false) == HEAP_SYNCLAG_UI_DEPTHLESS_SCENE);  // RS_SCENE depth test OFF
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 1u, 1u, 1u, false, true, true) == HEAP_SYNCLAG_UI_NONE);   // 3D RS_SCENE with depth test
        assert(heap_synclag_vb_ui2d_tier(3u, 1u, 8u, 1u, 1u, 1u, 1u, 1u, false, true, true) == HEAP_SYNCLAG_UI_NONE);   // G-buffer
        assert(heap_synclag_vb_ui2d_tier(0u, 1u, 8u, 1u, 1u, 1u, 1u, 0u, false, true, true) == HEAP_SYNCLAG_UI_NONE);   // shadow map
        assert(heap_synclag_vb_ui2d_tier(1u, 2u, 8u, 32u, 1u, 1u, 1u, 0u, false, false, false) == HEAP_SYNCLAG_UI_NONE);// 3D LUT
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 4u, 1u, 1u, 0u, false, false, false) == HEAP_SYNCLAG_UI_NONE); // array
        assert(heap_synclag_vb_ui2d_tier(1u, 1u, 8u, 1u, 1u, 1u, 4u, 2u, false, false, false) == HEAP_SYNCLAG_UI_NONE); // MSAA
        // Tail shadow ring sizing & sbuf eligibility (synclag UI/2D LDG/SSBO protection inside gmem_buf):
        assert(heap_gmem_shadow_size_bytes(0xA0000000ull, 0xD0000000ull, 65536ull, true) == (8ull << 20));
        assert(heap_gmem_shadow_size_bytes(0xCFA00000ull, 0xD0000000ull, 65536ull, true) == (4ull << 20));
        assert(heap_gmem_shadow_size_bytes(0xCFE00000ull, 0xD0000000ull, 65536ull, true) == 0ull);
        assert(heap_gmem_shadow_size_bytes(0xA0000000ull, 0xD0000000ull, 65536ull, false) == 0ull);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_FULL, true, false, 8ull << 20, hb + 0x2000ull, 4096ull, hb, hsz) == true);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_DEPTHLESS_SCENE, true, false, 8ull << 20, hb + 0x2000ull, 4096ull, hb, hsz) == true);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_NONE, true, false, 8ull << 20, hb + 0x2000ull, 4096ull, hb, hsz) == false);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_FULL, true, true, 8ull << 20, hb + 0x2000ull, 4096ull, hb, hsz) == false);
        assert(heap_gmem_shadow_sbuf_eligible(false, HEAP_SYNCLAG_UI_FULL, true, false, 8ull << 20, hb + 0x2000ull, 4096ull, hb, hsz) == false);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_FULL, true, false, 0ull, hb + 0x2000ull, 4096ull, hb, hsz) == false);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_FULL, true, false, 8ull << 20, 0x200010000ull, 4096ull, hb, hsz) == false);
        assert(heap_gmem_shadow_sbuf_eligible(true, HEAP_SYNCLAG_UI_FULL, true, false, 8ull << 20, hb + 0x2000ull, 2ull << 20, hb, hsz) == false);
        // Synclag OFF->ON 1-frame transition guard:
        assert(heap_synclag_wait_should_lag(true, false, false, false) == false); // first transition frame waits for GPU!
        assert(heap_synclag_wait_should_lag(true, true, false, false) == true);   // steady-state synclag=1 active!
        assert(heap_synclag_wait_should_lag(true, true, true, false) == false);   // flush disables lag
        assert(heap_synclag_wait_should_lag(true, true, false, true) == false);   // whole disables lag
        assert(heap_synclag_wait_should_lag(false, true, false, false) == false); // synclag=0 disables lag

        // Present-tail translation sync (default 0 in p11!) & UI font capture gating + synclag override + 16-slot recent UBO ring:
        assert(heap_async_present_sync_env_on(NULL) == false);
        assert(heap_async_present_sync_env_on("") == false);
        assert(heap_async_present_sync_env_on("1") == true);
        assert(heap_async_present_sync_env_on("0") == false);
        assert(heap_font_capture_per_frame_env_on(NULL) == true);
        assert(heap_font_capture_per_frame_env_on("") == true);
        assert(heap_font_capture_per_frame_env_on("1") == true);
        assert(heap_font_capture_per_frame_env_on("0") == false);
        // p11 font capture gating:
        //   - Frame N+1's first 3D list (has_ui_rt=false, draw_before_rt=false) MUST NOT trigger even if prev_rt_ui was true:
        assert(heap_font_capture_should_run(false, true, false, false, true, true, 10ull, 9ull, 0u) == false);
        //   - Continuation UI list that draws before its first RT switch while prev_rt_ui==true DOES trigger:
        assert(heap_font_capture_should_run(false, true, false, true, true, true, 10ull, 9ull, 0u) == true);
        //   - UI-targeted list (offscreen LDR or RS_OUT) triggers up to HEAP_FONT_CAPTURE_MAX_PER_FRAME (4) times/frame:
        assert(heap_font_capture_should_run(false, true, true, false, false, true, 10ull, 9ull, 0u) == true);
        assert(heap_font_capture_should_run(false, true, true, false, false, true, 10ull, 10ull, 1u) == true);
        assert(heap_font_capture_should_run(false, true, true, false, false, true, 10ull, 10ull, 3u) == true);
        assert(heap_font_capture_should_run(false, true, true, false, false, true, 10ull, 10ull, 4u) == false);
        //   - Uncapped mode (cap_per_frame=false) allows any UI list regardless of count:
        assert(heap_font_capture_should_run(false, true, true, false, false, false, 10ull, 10ull, 99u) == true);
        //   - No-draw state-only list never scans when copied:
        assert(heap_font_capture_should_run(false, false, true, false, false, true, 10ull, 9ull, 0u) == false);
        //   - LARECOMP_SYNCLAG diagnostic toggle (precedence over LARECOMP_SYNC_LAG, unset -> -1):
        assert(heap_synclag_env_override(NULL, NULL) == -1);
        assert(heap_synclag_env_override("", "") == -1);
        assert(heap_synclag_env_override("0", NULL) == 0);
        assert(heap_synclag_env_override("0", "1") == 0);
        assert(heap_synclag_env_override("1", "0") == 1);
        assert(heap_synclag_env_override(NULL, "0") == 0);
        assert(heap_synclag_env_override(NULL, "3") == 3);
        //   - 16-slot (8 sets x 2 ways) HeapUboRecentRing holds 16 distinct aligned UBOs simultaneously:
        {
            HeapUboRecentRing r16 = {0};
            for (uint32_t i = 0; i < 16u; i++) {
                uint64_t a = 0x341000000ull + (uint64_t)i * 64ull;
                heap_ubo_recent_store(&r16, 123ull, 7u, a, 256u, 0x1000ull + i, i * 256u);
            }
            for (uint32_t i = 0; i < 16u; i++) {
                uint64_t a = 0x341000000ull + (uint64_t)i * 64ull;
                uint64_t ob16 = 0; uint32_t oo16 = 0;
                assert(heap_ubo_recent_lookup_ex(&r16, true, 123ull, 8u, a, 256u, true, &ob16, &oo16) == true);
                assert(ob16 == 0x1000ull + i && oo16 == i * 256u);
            }
            heap_ubo_recent_invalidate_range(&r16, 0x341000100ull, 0x341000180ull);
            uint64_t ob16 = 0; uint32_t oo16 = 0;
            assert(heap_ubo_recent_lookup_ex(&r16, true, 123ull, 8u, 0x341000100ull, 256u, true, &ob16, &oo16) == false);
            assert(heap_ubo_recent_lookup_ex(&r16, true, 123ull, 8u, 0x341000000ull, 256u, true, &ob16, &oo16) == true);
        }
        assert(heap_tex_periodic_enabled(false, true, NULL) == false);
        assert(heap_tex_periodic_enabled(true, false, NULL) == false);
        assert(heap_tex_periodic_enabled(false, false, NULL) == true);
        assert(heap_tex_periodic_enabled(false, true, "1") == true);
        assert(heap_tex_periodic_enabled(false, false, "0") == false);
        assert(heap_tex_periodic_budget_bytes(true) == (1ull << 20));
        assert(heap_tex_periodic_budget_bytes(false) == (4ull << 20));
        assert(heap_tex_periodic_interval_frames(true) == 300ull);
        assert(heap_tex_periodic_interval_frames(false) == 120ull);
        bool used_huge = false;
        // Tight RAM: not due before 300 frames:
        assert(heap_tex_periodic_due(false, 299ull, 0ull, 256ull << 10, 1ull << 20, 1ull << 20, 0ull, true, &used_huge) == false);
        assert(heap_tex_periodic_due(false, 300ull, 0ull, 256ull << 10, 1ull << 20, 1ull << 20, 0ull, true, &used_huge) == true && !used_huge);
        // Huge > 1 MB texture bypasses budget ONLY at full frame_cap AND >= 8 frames after previous huge check:
        assert(heap_tex_periodic_due(false, 300ull, 0ull, 17ull << 20, 1ull << 20, 1ull << 20, 0ull, true, &used_huge) == true && used_huge);
        assert(heap_tex_periodic_due(false, 304ull, 0ull, 17ull << 20, 1ull << 20, 1ull << 20, 300ull, true, &used_huge) == false);
        assert(heap_tex_periodic_due(false, 308ull, 0ull, 17ull << 20, 1ull << 20, 1ull << 20, 300ull, true, &used_huge) == true && used_huge);
        // Font atlas never uses periodic sweep:
        assert(heap_tex_periodic_due(true, 1000ull, 0ull, 8ull << 20, 1ull << 20, 1ull << 20, 0ull, true, &used_huge) == false);

        // 64-entry L1 k==1 immutable shader constant cache (both HEAP_BASE direct & ALIAS_BASE GC_CONST):
        HeapK1UboCache k1c = {0};
        uint64_t kb = 0, ko = 0, kr = 0, kcg = 0;
        bool kdir = false, kpin = false;
        // Direct placed-heap entry:
        heap_k1_cache_store(&k1c, hb + 0x4000ull, 512ull, true, 0xAAAAull, 0ull, 0ull, 0ull, 0xAAAAull, 0x4000ull, 512ull);
        assert(heap_k1_cache_lookup(&k1c, hb + 0x4000ull, 512ull, 0xAAAAull, true, 10ull, 100ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        assert(kdir && !kpin && kb == 0xAAAAull && ko == 0x4000ull && kr == 512ull);
        // Invalidates when gmem handle changes:
        assert(!heap_k1_cache_lookup(&k1c, hb + 0x4000ull, 512ull, 0xBBBBull, true, 10ull, 100ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        // Copied ALIAS_BASE GC_CONST entry: same-submission O(1) hit, cross-submission fdedup pin hit, key-change miss:
        uint64_t aaddr = 0x200080000ull;
        heap_k1_cache_store(&k1c, aaddr, 256ull, false, 0ull, 42ull, 100ull, 7ull, 0xCCCCull, 0x100ull, 256ull);
        assert(heap_k1_cache_lookup(&k1c, aaddr, 256ull, 0xAAAAull, true, 42ull, 100ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        assert(!kdir && !kpin && kb == 0xCCCCull && ko == 0x100ull && kr == 256ull);
        // Next submission in same frame (fdedup=true) requests chunk pin & updates sub_seq:
        assert(heap_k1_cache_lookup(&k1c, aaddr, 256ull, 0xAAAAull, true, 42ull, 101ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        assert(!kdir && kpin && kcg == 7ull);
        heap_k1_cache_mark_pinned(&k1c, aaddr, 256ull, 101ull);
        assert(heap_k1_cache_lookup(&k1c, aaddr, 256ull, 0xAAAAull, true, 42ull, 101ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        assert(!kdir && !kpin);
        // Without fdedup, cross-submission misses cleanly:
        assert(!heap_k1_cache_lookup(&k1c, aaddr, 256ull, 0xAAAAull, false, 42ull, 102ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        // Frame/gen key change invalidates copied entry immediately:
        assert(!heap_k1_cache_lookup(&k1c, aaddr, 256ull, 0xAAAAull, true, 43ull, 101ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));
        heap_k1_cache_reset(&k1c);
        assert(!heap_k1_cache_lookup(&k1c, hb + 0x4000ull, 512ull, 0xAAAAull, true, 10ull, 100ull, &kb, &ko, &kr, &kdir, &kpin, &kcg));

        // Strict LDR UI/2D target & draw classification (fixes p9 background flickering & 3D/post-process corruption):
        assert(heap_tex_is_ldr_ui_format(0x25u) == true);   // RGBA8_UNORM
        assert(heap_tex_is_ldr_ui_format(0x38u) == true);   // RGBA8_SRGB
        assert(heap_tex_is_ldr_ui_format(0x3Fu) == false);  // B10G11R11_UFLOAT HDR composition -> MUST be excluded!
        assert(heap_tex_is_ldr_ui_format(0x29u) == false);  // RGBA16F HDR -> excluded!
        assert(heap_tex_is_ldr_ui_format(0x36u) == false);  // D32S8 depth -> excluded!
        // Full-res LDR RS_OUT / DISPLAY -> HEAP_UI_RT_OUT:
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 1u, 1920u, 1080u, 1u, 1u, 1u, 1u, 2u, true) == HEAP_UI_RT_OUT);
        assert(heap_async_ui_rt_kind(1u, 1u, 0x38u, 0u, 1920u, 1080u, 1u, 1u, 1u, 1u, 2u, false) == HEAP_UI_RT_OUT);
        // TOTK 1.4.3 1920x1080 0x3F HDR 3D composition (RS_OUT) -> MUST be HEAP_UI_RT_NONE!
        assert(heap_async_ui_rt_kind(1u, 1u, 0x3Fu, 0u, 1920u, 1080u, 1u, 1u, 1u, 1u, 2u, false) == HEAP_UI_RT_NONE);
        // Half-res 960x540 RS_OUT blur/post-process -> HEAP_UI_RT_NONE:
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 8u, 960u, 540u, 1u, 1u, 1u, 1u, 2u, false) == HEAP_UI_RT_NONE);
        // 3D RS_SCENE targets (1600x900 / 1280x720) -> HEAP_UI_RT_NONE:
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 8u, 1600u, 900u, 1u, 1u, 1u, 1u, 1u, false) == HEAP_UI_RT_NONE);
        // Multi-RT G-buffer, 3D, array, MSAA -> HEAP_UI_RT_NONE:
        assert(heap_async_ui_rt_kind(3u, 1u, 0x25u, 8u, 1920u, 1080u, 1u, 1u, 1u, 1u, 2u, false) == HEAP_UI_RT_NONE);
        assert(heap_async_ui_rt_kind(1u, 2u, 0x25u, 8u, 256u, 256u, 32u, 1u, 1u, 1u, 0u, false) == HEAP_UI_RT_NONE);
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 8u, 512u, 512u, 1u, 4u, 1u, 1u, 0u, false) == HEAP_UI_RT_NONE);
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 8u, 1920u, 1080u, 1u, 1u, 1u, 4u, 2u, false) == HEAP_UI_RT_NONE);
        // Offscreen single-mip single-layer LDR RS_NONE layout target -> HEAP_UI_RT_OFFSCREEN_LDR:
        assert(heap_async_ui_rt_kind(1u, 1u, 0x25u, 8u, 512u, 128u, 1u, 1u, 1u, 1u, 0u, false) == HEAP_UI_RT_OFFSCREEN_LDR);

        // Pipeline eviction active-floor & mid-session evicted-rebuild sync policy (no Link disappearing):
        assert(heap_pipe_evict_pass_count(false) == 4);
        assert(heap_pipe_evict_pass_count(true) == 5);
        assert(heap_pipe_evict_pass_age_s(0) == 180u);
        assert(heap_pipe_evict_pass_age_s(1) == 60u);
        assert(heap_pipe_evict_pass_age_s(2) == 30u);
        assert(heap_pipe_evict_pass_age_s(3) == 15u);
        assert(heap_pipe_evict_pass_age_s(4) == 0u);  // OOM only!
        assert(heap_pipe_should_rebuild_sync(true, false) == true);
        assert(heap_pipe_should_rebuild_sync(true, true) == false);   // stuck shader never blocks
        assert(heap_pipe_should_rebuild_sync(false, false) == false); // cold new pipeline stays async

        // Progressive dynamic-texture calm backoff & budget gating (eliminates 1 GB/2s wasted hash storm):
        //   - < 256 KB stays un-calmed (uses 16-slot <=256 KB exact snapshot cache):
        assert(heap_tex_dyn_calm_stride(128ull << 10, 100u, 4u, false, false, false, true) == 1ull);
        //   - 256 KB..7.9 MB: first 4 frames full-checked every frame, then progressive 4 -> 16 -> 45 -> 120:
        assert(heap_tex_dyn_calm_stride(1ull << 20, 3u, 4u, false, false, false, true) == 1ull);
        assert(heap_tex_dyn_calm_stride(1ull << 20, 4u, 4u, false, false, false, true) == 4ull);
        assert(heap_tex_dyn_calm_stride(1ull << 20, 8u, 4u, false, false, false, true) == 16ull);
        assert(heap_tex_dyn_calm_stride(1ull << 20, 16u, 4u, false, false, false, true) == 45ull);
        assert(heap_tex_dyn_calm_stride(1ull << 20, 32u, 4u, false, false, false, true) == 120ull);
        //   - Huge >= 8 MB (e.g. 17.4 MB 5120x5120 atlas): calms after 2 unchanged runs -> 12 -> 30 -> 90 -> 300:
        assert(heap_tex_dyn_calm_stride(17ull << 20, 1u, 4u, false, false, true, true) == 1ull);
        assert(heap_tex_dyn_calm_stride(17ull << 20, 2u, 4u, false, false, true, true) == 12ull);
        assert(heap_tex_dyn_calm_stride(17ull << 20, 4u, 4u, false, false, true, true) == 30ull);
        assert(heap_tex_dyn_calm_stride(17ull << 20, 8u, 4u, false, false, true, true) == 90ull);
        assert(heap_tex_dyn_calm_stride(17ull << 20, 16u, 4u, false, false, true, true) == 300ull);
        assert(heap_tex_dyn_calm_stride(17ull << 20, 16u, 4u, false, false, true, false) == 180ull);
        //   - Non-font linear >= 256 KB waits 16 unchanged frames before gentle calm (capped at 16):
        assert(heap_tex_dyn_calm_stride(2ull << 20, 15u, 4u, true, false, false, true) == 1ull);
        assert(heap_tex_dyn_calm_stride(2ull << 20, 16u, 4u, true, false, false, true) == 8ull);
        assert(heap_tex_dyn_calm_stride(2ull << 20, 32u, 4u, true, false, false, true) == 16ull);
        //   - Budget gate for settled calm textures (same_run >= 8 for >= 8 MB, >= 16 for < 8 MB):
        bool calm_huge = false;
        assert(heap_tex_calm_budget_allow(7u, 500ull, 17ull << 20, 0ull, 1ull << 20, 499ull, true, &calm_huge) == true);
        assert(heap_tex_calm_budget_allow(8u, 500ull, 17ull << 20, 512ull << 10, 1ull << 20, 0ull, true, &calm_huge) == false);
        assert(heap_tex_calm_budget_allow(8u, 500ull, 17ull << 20, 1ull << 20, 1ull << 20, 496ull, true, &calm_huge) == false);
        assert(heap_tex_calm_budget_allow(8u, 504ull, 17ull << 20, 1ull << 20, 1ull << 20, 496ull, true, &calm_huge) == true && calm_huge);
        assert(heap_tex_calm_budget_allow(15u, 500ull, 1ull << 20, 0ull, 1ull << 20, 499ull, true, &calm_huge) == true);
        assert(heap_tex_calm_budget_allow(16u, 500ull, 1ull << 20, 512ull << 10, 1ull << 20, 0ull, true, &calm_huge) == false);

        // p13: Time-sliced soft-emergency texture eviction (eliminates 91-141 ms single-frame KGSL free hitches):
        {
            const uint64_t MB = 1ull << 20;
            const uint64_t BUD = 330ull * MB;
            const uint64_t TGT = heap_tex_evict_low_water_bytes(BUD);
            int max_cnt = 0;
            uint64_t max_bytes = 0;
            heap_tex_evict_slice_limits_ex(false, false, &max_cnt, &max_bytes);
            assert(max_cnt == HEAP_TEX_EVICT_SLICE_MAX_COUNT && max_bytes == 16ull * MB);
            heap_tex_evict_slice_limits_ex(true, false, &max_cnt, &max_bytes);
            assert(max_cnt == HEAP_TEX_EVICT_EMERG_SLICE_MAX_COUNT && max_bytes == 24ull * MB);
            heap_tex_evict_slice_limits_ex(true, true, &max_cnt, &max_bytes);
            assert(max_cnt == HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT && max_bytes == UINT64_MAX);
            assert(heap_tex_evict_slice_should_stop_ex(true, false, 31, 23ull * MB) == false);
            assert(heap_tex_evict_slice_should_stop_ex(true, false, 32, 4ull * MB) == true);   // soft emergency count cap
            assert(heap_tex_evict_slice_should_stop_ex(true, false, 4, 24ull * MB) == true);   // soft emergency byte cap
            assert(heap_tex_evict_slice_should_stop_ex(true, true, 100, 96ull * MB) == false); // hard OOM uncapped bytes
            assert(heap_tex_evict_slice_should_stop_ex(true, true, 512, 96ull * MB) == true);

            // Age-bucketed sorting: Tier 0 (>=150f stale) always precedes Tier 1 (<150f warm), ~2 s cohorts:
            uint8_t tier0 = 99u, tier1 = 99u, tier_wrap = 99u;
            uint64_t b0 = heap_tex_evict_age_bucket(1000ull, 1200ull, 150ull, &tier0);
            uint64_t b0b = heap_tex_evict_age_bucket(1015ull, 1200ull, 150ull, &tier0);
            uint64_t b1 = heap_tex_evict_age_bucket(1100ull, 1200ull, 150ull, &tier1);
            (void)heap_tex_evict_age_bucket(1300ull, 1200ull, 150ull, &tier_wrap);
            assert(tier0 == 0u && tier1 == 1u && tier_wrap == 0u);
            assert(b0 == b0b);  // frames 1000 & 1015 share the same 60-frame cohort -> larger texture evicts first
            assert(b1 == 1100ull / 16ull);

            // Warm (<150f) eviction stop floor: soft emergency stops touching warm textures once <= budget:
            assert(heap_tex_evict_allow_warm_cand(false, false, 350ull * MB, BUD) == false);
            assert(heap_tex_evict_allow_warm_cand(true, false, 340ull * MB, BUD) == true);
            assert(heap_tex_evict_allow_warm_cand(true, false, 330ull * MB, BUD) == false);
            assert(heap_tex_evict_allow_warm_cand(true, true, 300ull * MB, BUD) == true);

            // v2 slice gate: strict same-frame guard even for emergency, plus consecutive-frame emergency drain:
            bool emerg = false, cont = false;
            assert(heap_tex_budget_should_evict_slice_v2(360ull * MB, BUD, TGT, 1000ull, 500ull, 1000ull, 0ull, 0u, false, &emerg, &cont) == false);
            assert(heap_tex_budget_should_evict_slice_v2(360ull * MB, BUD, TGT, 1000ull, 500ull, 999ull, 990ull, 0u, false, &emerg, &cont) == true && emerg && !cont);
            // Active drain continues on next frame even while still > budget+16 MB and even during cooldown:
            assert(heap_tex_budget_should_evict_slice_v2(350ull * MB, BUD, TGT, 1001ull, 999ull, 1000ull, 0ull, 0u, true, &emerg, &cont) == true && emerg && cont);
            assert(heap_tex_budget_should_evict_slice_v2(350ull * MB, BUD, TGT, 1001ull, 999ull, 1001ull, 0ull, 0u, true, &emerg, &cont) == false);
            // Once live drops below emergency ceiling, continues as normal sliced drain (unless in post-menu settle):
            assert(heap_tex_budget_should_evict_slice_v2(325ull * MB, BUD, TGT, 1002ull, 999ull, 1001ull, 0ull, 0u, true, &emerg, &cont) == true && !emerg && cont);
            assert(heap_tex_budget_should_evict_slice_v2(325ull * MB, BUD, TGT, 1002ull, 999ull, 1001ull, 995ull, 0u, true, &emerg, &cont) == false);

            // v3 prealloc gate: same-frame slice dedup & gentle non-emergency slice when projected <= budget+16 MB:
            bool pre_emerg = true;
            assert(heap_tex_prealloc_should_evict_v3(332ull * MB, BUD, 4ull * MB, 500ull, 100ull, 500ull, 0u, &pre_emerg) == false);
            assert(heap_tex_prealloc_should_evict_v3(332ull * MB, BUD, 4ull * MB, 500ull, 100ull, 499ull, 0u, &pre_emerg) == true && !pre_emerg);
            assert(heap_tex_prealloc_should_evict_v3(345ull * MB, BUD, 4ull * MB, 500ull, 490ull, 499ull, 0u, &pre_emerg) == true && pre_emerg);
            assert(heap_tex_prealloc_should_evict_v3(345ull * MB, BUD, 4ull * MB, 500ull, 490ull, 499ull, 1u, &pre_emerg) == false);

            // p15 proactive soft-watermark trim (> budget - 25 MB = 225 MB -> 210 MB target on 250 MB budget;
            // on 330 MB test budget: 305 MB -> 290 MB target, <= 24 tex / <= 10 MB/frame, strictly non-RT/non-guarded):
            assert(heap_tex_proactive_watermark_bytes(250ull * MB) == 225ull * MB);
            assert(heap_tex_proactive_target_bytes(250ull * MB) == 210ull * MB);
            assert(heap_tex_proactive_watermark_bytes(BUD) == 305ull * MB);
            assert(heap_tex_proactive_target_bytes(BUD) == 290ull * MB);
            assert(heap_tex_proactive_watermark_bytes(0ull) == 0ull);
            assert(heap_tex_proactive_slice_should_stop(23, 9ull * MB) == false);
            assert(heap_tex_proactive_slice_should_stop(24, 2ull * MB) == true);
            assert(heap_tex_proactive_slice_should_stop(3, 10ull * MB) == true);
            bool pcont = false;
            assert(heap_tex_proactive_should_trim(305ull * MB, BUD, 1000ull, 0ull, 0ull, 0ull, 0ull, 0u, false, false, &pcont) == false);
            assert(heap_tex_proactive_should_trim(306ull * MB, BUD, 1000ull, 0ull, 0ull, 0ull, 0ull, 0u, false, false, &pcont) == true && !pcont);
            assert(heap_tex_proactive_should_trim(306ull * MB, BUD, 1000ull, 0ull, 0ull, 1000ull, 0ull, 0u, false, false, &pcont) == false); // same-frame guard
            assert(heap_tex_proactive_should_trim(306ull * MB, BUD, 1000ull, 0ull, 0ull, 0ull, 990ull, 0u, false, false, &pcont) == false);  // post-menu settle
            assert(heap_tex_proactive_should_trim(306ull * MB, BUD, 1000ull, 960ull, 0ull, 0ull, 0ull, 0u, false, false, &pcont) == false); // 60f cooldown
            assert(heap_tex_proactive_should_trim(306ull * MB, BUD, 1020ull, 960ull, 0ull, 0ull, 0ull, 0u, false, false, &pcont) == true);
            assert(heap_tex_proactive_should_trim(331ull * MB, BUD, 1020ull, 0ull, 0ull, 0ull, 0ull, 0u, false, false, &pcont) == false);   // > budget -> Pass 2
            assert(heap_tex_proactive_should_trim(300ull * MB, BUD, 1001ull, 0ull, 0ull, 1000ull, 0ull, 0u, false, true, &pcont) == true && pcont);
            assert(heap_tex_proactive_should_trim(290ull * MB, BUD, 1002ull, 0ull, 0ull, 1001ull, 0ull, 0u, false, true, &pcont) == false); // target met
            HeapTexEvictInfo pro_tex = {
                .alloc_bytes = 2ull * MB, .last_seq = 10ull, .last_frame = 800ull, .width = 1024u, .height = 1024u,
                .levels = 1u, .layers = 1u, .target = 1u, .rs_group = 0u, .has_image = true, .gpu_owned = false,
                .uploaded = true, .discarded = false, .has_guest_addr = true, .is_depth = false, .presented = false,
                .pinned = false, .has_pending_cpu = false, .is_font_atlas = false, .in_world = true,
            };
            assert(heap_tex_proactive_evict_eligible(&pro_tex, 20ull, 1000ull, 150ull) == true);
            pro_tex.is_font_atlas = true;  // 2048x4096 glyph atlas: 100% immune
            assert(heap_tex_proactive_evict_eligible(&pro_tex, 20ull, 1000ull, 150ull) == false);
            pro_tex.is_font_atlas = false;
            pro_tex.gpu_owned = true;      // live/stale RTs: 100% immune from proactive trim
            assert(heap_tex_proactive_evict_eligible(&pro_tex, 20ull, 1000ull, 150ull) == false);

            // p13 accelerated DRS scale-change orphaned RS_SCENE RT cleanup (fence-safe, 6f idle, 90f window):
            assert(heap_drs_rt_trim_window_active(1000ull, 0ull) == false);
            assert(heap_drs_rt_trim_window_active(1089ull, 1000ull) == true);
            assert(heap_drs_rt_trim_window_active(1090ull, 1000ull) == false);
            HeapTexEvictInfo drs_rt = {
                .alloc_bytes = 3ull * MB, .last_seq = 50ull, .last_frame = 1000ull, .width = 1600u, .height = 900u,
                .levels = 6u, .layers = 1u, .target = 1u, .rs_group = 1u, .has_image = true, .gpu_owned = true,
                .uploaded = false, .discarded = false, .has_guest_addr = false, .is_depth = false, .presented = false,
                .pinned = false, .has_pending_cpu = false, .is_font_atlas = false, .in_world = true,
            };
            // Eligible once >= 6f idle & GPU fence retired (even mipmapped & <= 4 MB RS_SCENE RTs!):
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1005ull, 1000ull) == false);  // only 5f idle
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 49ull, 1006ull, 1000ull) == false);  // in-flight on GPU!
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1006ull, 1000ull) == true);   // retired & >= 6f idle
            drs_rt.last_frame = 1003ull;  // async 1-frame-ahead + transition-frame old-scale RT (<= +3f) -> eligible once >= 6f idle
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1008ull, 1000ull) == false);  // only 5f idle
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1009ull, 1000ull) == true);   // >= 6f idle
            drs_rt.last_frame = 1004ull;  // new-resolution RT used after switch (> +3f) -> MUST stay protected!
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1012ull, 1000ull) == false);
            drs_rt.last_frame = 1000ull;
            drs_rt.rs_group = 2u;         // RS_OUT HUD/UI -> protected!
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1006ull, 1000ull) == false);
            drs_rt.rs_group = 1u;
            drs_rt.pinned = true;         // currently bound -> protected!
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1006ull, 1000ull) == false);
            drs_rt.pinned = false;
            drs_rt.is_font_atlas = true;  // glyph atlas -> protected!
            assert(heap_drs_stale_rt_evict_eligible(&drs_rt, 50ull, 1006ull, 1000ull) == false);
        }

        // p13/p17: Active-submission-age & work-floor chunk/split flush gating (p17: 16 ms / 22 ms / 128-op floor):
        {
            const uint64_t MS = 1000000ull;
            // Chunk flush requires main_begun, elapsed > chunk_us (16 ms), and >= 128 ops (or >= 2x chunk_us):
            assert(heap_vk_should_chunk_flush(false, 100ull * MS, 130ull * MS, 16000L, 500u) == false);
            assert(heap_vk_should_chunk_flush(true, 100ull * MS, 116ull * MS, 16000L, 500u) == false);
            assert(heap_vk_should_chunk_flush(true, 100ull * MS, 117ull * MS, 16000L, 64u) == false);   // below 128-op floor
            assert(heap_vk_should_chunk_flush(true, 100ull * MS, 132ull * MS, 16000L, 64u) == true);    // >= 2x chunk_us fallback
            assert(heap_vk_should_chunk_flush(true, 100ull * MS, 117ull * MS, 16000L, 128u) == true);   // real work >= 128 ops

            // Mid-pass split requires in_pass + main_begun + >= 256 draws in THIS pass + sub > split_us (22 ms) + pass >= 12 ms:
            assert(heap_vk_should_split_pass(false, true, 100ull * MS, 100ull * MS, 130ull * MS, 22000L, 500u) == false);
            assert(heap_vk_should_split_pass(true, true, 100ull * MS, 100ull * MS, 130ull * MS, 22000L, 32u) == false);  // < 256 draws
            assert(heap_vk_should_split_pass(true, true, 100ull * MS, 115ull * MS, 125ull * MS, 22000L, 400u) == false); // pass only 10 ms old
            assert(heap_vk_should_split_pass(true, true, 100ull * MS, 105ull * MS, 122ull * MS, 22000L, 400u) == false); // sub only 22 ms (not > 22 ms)
            assert(heap_vk_should_split_pass(true, true, 100ull * MS, 105ull * MS, 123ull * MS, 22000L, 256u) == true);  // sub 23 ms, pass 18 ms, 256 draws
            // Explicit short env override (e.g. 5 ms) clamps min_pass_ns to split_ns:
            assert(heap_vk_should_split_pass(true, true, 100ull * MS, 100ull * MS, 106ull * MS, 5000L, 256u) == true);

            // End-of-list coalescing keeps coalescing when !main_begun or active age < coal_us:
            assert(heap_vk_should_coalesce_list(false, 0ull, 200ull * MS, 16000L, 0u) == true);
            assert(heap_vk_should_coalesce_list(true, 100ull * MS, 112ull * MS, 16000L, 300u) == true);
            assert(heap_vk_should_coalesce_list(true, 100ull * MS, 117ull * MS, 16000L, 64u) == true);   // < 128 ops
            assert(heap_vk_should_coalesce_list(true, 100ull * MS, 117ull * MS, 16000L, 128u) == false); // flush chunk
        }
        // p14 Ultrahand / picking DRS tier-ID synchronization with EcoDrsLatch:
        {
            // TotK 1.4.3 tier table (-1/0 = 1.00x, 1/2 = 0.90x, 3/4 = 0.80x):
            const uint32_t tids[5] = {0u, 1u, 2u, 3u, 4u};
            const float tscales[5] = {1.00f, 0.90f, 0.90f, 0.80f, 0.80f};
            // Latched 1.00x keeps -1 steady even if game asks for tier 4 (0.80) or tier 0 (1.00):
            assert(eco_cpu_thermal_drs_select_tier_id(1.00f, 0xffffffffu, 1.00f, 4u, 0.80f, tids, tscales, 5) == 0xffffffffu);
            assert(eco_cpu_thermal_drs_select_tier_id(1.00f, 0xffffffffu, 1.00f, 0u, 1.00f, tids, tscales, 5) == 0xffffffffu);
            // Latched 0.80x with cur=-1 (1.00x) and want=4 (0.80x) takes tier 4 (fixes Ultrahand picking desync!):
            assert(eco_cpu_thermal_drs_select_tier_id(0.80f, 0xffffffffu, 1.00f, 4u, 0.80f, tids, tscales, 5) == 4u);
            // Latched 0.80x with cur=-1 even when game did NOT step (want=-1) syncs via table scan -> tier 4:
            assert(eco_cpu_thermal_drs_select_tier_id(0.80f, 0xffffffffu, 1.00f, 0xffffffffu, 1.00f, tids, tscales, 5) == 4u);
            // Once synced at tier 4 (0.80x), holds tier 4 steady even if game ping-pongs want=-1 or want=3:
            assert(eco_cpu_thermal_drs_select_tier_id(0.80f, 4u, 0.80f, 0xffffffffu, 1.00f, tids, tscales, 5) == 4u);
            assert(eco_cpu_thermal_drs_select_tier_id(0.80f, 4u, 0.80f, 3u, 0.80f, tids, tscales, 5) == 4u);
            // Latched 0.90x from tier 4 syncs to 0.90x tier (want=2 preferred, or table scan -> 2):
            assert(eco_cpu_thermal_drs_select_tier_id(0.90f, 4u, 0.80f, 1u, 0.90f, tids, tscales, 5) == 1u);
            assert(eco_cpu_thermal_drs_select_tier_id(0.90f, 4u, 0.80f, 4u, 0.80f, tids, tscales, 5) == 2u);
            // Returning to 1.00x from tier 2 restores -1 (0xffffffffu):
            assert(eco_cpu_thermal_drs_select_tier_id(1.00f, 2u, 0.90f, 2u, 0.90f, tids, tscales, 5) == 0xffffffffu);
            // Empty/uninitialized list preserves cur safely:
            assert(eco_cpu_thermal_drs_select_tier_id(0.80f, 0xffffffffu, 1.00f, 0xffffffffu, 1.00f, NULL, NULL, 0) == 0xffffffffu);
        }

        // p14 Pipeline cache limit, low-memory save guard, background dirty check, & Scudo M_PURGE_ALL cadence:
        {
            const uint64_t GB = 1ull << 30;
            const size_t MB = 1u << 20;
            // Cache file limit tiers: <= 6 GB -> 64 MB, 6..8 GB (S22 7220 MB) -> 160 MB, > 8 GB -> 192 MB, env clamps 16..512 MB:
            assert(heap_pcache_max_bytes(0ull, NULL) == 64u * MB);
            assert(heap_pcache_max_bytes(6ull * GB, NULL) == 64u * MB);
            assert(heap_pcache_max_bytes(7220ull << 20, NULL) == 160u * MB);
            assert(heap_pcache_max_bytes(8ull * GB, NULL) == 160u * MB);
            assert(heap_pcache_max_bytes(12ull * GB, NULL) == 192u * MB);
            assert(heap_pcache_max_bytes(7220ull << 20, "128") == 128u * MB);
            assert(heap_pcache_max_bytes(7220ull << 20, "4") == 16u * MB);
            assert(heap_pcache_max_bytes(7220ull << 20, "999") == 512u * MB);

            // Low-memory save guard (< 600 MB MemAvailable defers save; 0 = unreadable -> allow):
            assert(heap_pcache_save_mem_ok(0ull) == true);
            assert(heap_pcache_save_mem_ok(600ull) == true);
            assert(heap_pcache_save_mem_ok(599ull) == false);

            // Background save dirty check (> 64 KB growth):
            assert(heap_pcache_bg_save_dirty(64u * MB, 64u * MB) == false);
            assert(heap_pcache_bg_save_dirty(64u * MB + 65536u, 64u * MB) == false);
            assert(heap_pcache_bg_save_dirty(64u * MB + 65537u, 64u * MB) == true);

            // Scudo purge throttling (force >= 2 s, normal >= 15 s) & periodic cadence (60 s normal, 20 s when MemAvailable < 1100 MB):
            assert(heap_scudo_purge_allowed(5000ull, 0ull, false) == true);
            assert(heap_scudo_purge_allowed(15000ull, 10000ull, false) == false);
            assert(heap_scudo_purge_allowed(25000ull, 10000ull, false) == true);
            assert(heap_scudo_purge_allowed(11999ull, 10000ull, true) == false);
            assert(heap_scudo_purge_allowed(12000ull, 10000ull, true) == true);
            assert(heap_scudo_periodic_purge_due(59999ull, 0ull, 1500ull) == false);
            assert(heap_scudo_periodic_purge_due(60000ull, 0ull, 1500ull) == true);
            assert(heap_scudo_periodic_purge_due(69999ull, 10000ull, 1100ull) == false);
            assert(heap_scudo_periodic_purge_due(70000ull, 10000ull, 1100ull) == true);
            assert(heap_scudo_periodic_purge_due(29999ull, 10000ull, 1099ull) == false);
            assert(heap_scudo_periodic_purge_due(30000ull, 10000ull, 1099ull) == true);
        }

        // p15 Ultrahand-DRS controller enable gate, idle VkShaderModule trimming, isolated RT VMA pool,
        // overflow descriptor pool reclamation, & non-POT R8 screen-space font-atlas false-positive filter:
        {
            // DRS controller [ctl + 0x148] bit 0 gate (TotK 1.4.3 main+0x5843dc -> 0x584c3c):
            assert(eco_cpu_thermal_drs_ctl_enabled(0u) == false);
            assert(eco_cpu_thermal_drs_ctl_enabled(0x1eu) == false);
            assert(eco_cpu_thermal_drs_ctl_enabled(1u) == true);
            assert(eco_cpu_thermal_drs_ctl_enabled(0x41u) == true);

            // Non-POT 16:9 screen-space R8 buffers (1280x720 / 1440x808 flags=0x0) must NOT lock as font_atlas,
            // while real linear (flags=0x14) & POT block-linear R8/RG8 glyph atlases remain 100% protected:
            assert(heap_tex_is_font_atlas_ex(0x1u, 1u, 0x0u, 1u, 1u, false, false, 0u, 1280u, 720u) == false);
            assert(heap_tex_is_font_atlas_ex(0x1u, 1u, 0x0u, 1u, 1u, false, false, 0u, 1440u, 808u) == false);
            assert(heap_tex_is_font_atlas_ex(0x1u, 1u, 0x14u, 1u, 1u, false, false, 0u, 2048u, 4096u) == true);
            assert(heap_tex_is_font_atlas_ex(0x1u, 1u, 0x0u, 1u, 1u, false, false, 0u, 2048u, 4096u) == true);
            assert(heap_tex_is_font_atlas_ex(0x1u, 1u, 0x10u, 1u, 1u, false, false, 0u, 1280u, 720u) == true);

            // p15: Fast chunk #3+ transient ring retirement (60 frames vs 150 frames on tight RAM):
            assert(heap_ring_effective_idle_frames(3, 2, 150ull, true) == 45ull);    // p19: 45f overflow idle past keep=2
            assert(heap_ring_effective_idle_frames(2, 2, 150ull, true) == 150ull);   // oversized chunk within keep uses 150f
            assert(heap_ring_effective_idle_frames(3, 2, 30ull, true) == 30ull);     // env override < 45 preserved
            assert(heap_ring_effective_idle_frames(5, 4, 300ull, false) == 300ull);  // 12 GB+ unchanged

            // p16: Cold-boot-only 1-worker compiler throttle (!first_world_seen -> 1 worker; once first world seen -> 2 workers >=700 MB):
            assert(eco_cpu_gate_mem_slots_ex(2, 1500ull, false, true, 0, false) == 1);  // initial cold boot -> 1 worker
            assert(eco_cpu_gate_mem_slots_ex(2, 950ull, false, true, 0, false) == 1);   // initial cold boot -> 1 worker
            assert(eco_cpu_gate_mem_slots_ex(2, 700ull, false, true, 0, true) == 2);    // after first world seen >= 700 MB -> 2 workers
            assert(eco_cpu_gate_mem_slots_ex(2, 699ull, false, true, 0, true) == 1);    // gameplay < 700 MB -> 1 worker
            assert(eco_cpu_gate_mem_slots_ex(2, 1500ull, true, true, 0, false) == 2);   // Mali untouched
            assert(eco_cpu_gate_mem_slots_ex(2, 1500ull, false, false, 0, false) == 2); // eco-cpu off untouched

            // p16: Thermal DRS dynamic resolution scaling disabled (always returns 1.00x to keep Ultrahand picking pixel-exact):
            assert(fabsf(eco_cpu_thermal_drs_scene_factor_disabled() - 1.0f) < 1e-6f);
            assert(fabs(eco_cpu_thermal_drs_scene_scale(0.80, eco_cpu_thermal_drs_scene_factor_disabled()) - 0.80) < 1e-6);

            // Overflow Sub::pools[1..npools-1] reclamation after 64 consecutive idle reuses on tight RAM:
            assert(heap_sub_overflow_pool_should_trim(false, true, 1, 100u) == false);  // only pools[0]
            assert(heap_sub_overflow_pool_should_trim(false, true, 3, 63u) == false);   // below 64-reuse hold
            assert(heap_sub_overflow_pool_should_trim(false, true, 3, 64u) == true);    // reclaim overflow pools
            assert(heap_sub_overflow_pool_should_trim(true, false, 2, 64u) == true);
            assert(heap_sub_overflow_pool_should_trim(false, false, 3, 200u) == false); // 12 GB+ keeps pools
        }

        // p16: gpufloor sustained-gpuwait trigger, M_PURGE_ALL (-104) API>=34 + fallback, write-back pool bounds &
        // pool-finalize GPU copy wait, and Ultrahand/RS_SCENE depth readback coordinate safety:
        {
            // 1. M_PURGE_ALL (-104) on API >= 34 (Android 14+/16), M_PURGE (-101) on API < 34 or when M_PURGE_ALL fails:
            assert(heap_scudo_should_use_purge_all(33) == false);
            assert(heap_scudo_should_use_purge_all(34) == true);
            assert(heap_scudo_should_use_purge_all(36) == true);
            assert(heap_scudo_purge_select_op(36, true) == -104);
            assert(heap_scudo_purge_select_op(36, false) == -101);
            assert(heap_scudo_purge_select_op(33, true) == -101);

            // 2. gpufloor sustained-gpuwait (p18: >= 15% & batt < 41.2 C & thermal <= 3; hard-blocked >= 41.2 C or thermal >= 4) + >= 3 misses in ~2.5 s (75f):
            GpuFloorSmart gs = {0};
            gs.gpu_bound = true;
            gs.temp_hot = false;
            gs.gpuwait_pct = 18u;
            assert(gpufloor_smart_allow_sustained_gw(&gs, 38500, 2) == true);   // cool + thermal 2 + gpuwait 18% -> allowed
            assert(gpufloor_smart_allow_sustained_gw(&gs, 40800, 3) == true);   // p18: S22 thermal 3 @ 40.8 C -> allowed!
            assert(gpufloor_smart_allow_sustained_gw(&gs, 41199, 3) == true);   // p18: thermal 3 @ 41.199 C -> allowed
            assert(gpufloor_smart_allow_sustained_gw(&gs, 41200, 3) == false);  // p18: >= 41.2 C -> blocked
            assert(gpufloor_smart_allow_sustained_gw(&gs, 38500, 4) == false);  // thermal >= 4 -> blocked
            gs.gpuwait_pct = 14u;
            assert(gpufloor_smart_allow_sustained_gw(&gs, 38500, 3) == false);  // gpuwait < 15% -> blocked
            gs.gpuwait_pct = 20u;
            gs.temp_hot = true;
            assert(gpufloor_smart_allow_sustained_gw(&gs, 38500, 3) == false);  // hard thermal cutoff always wins

            // Verify 1 miss every 20 frames (win_miss never reaches 6/20!) STILL triggers boost on the 3rd miss
            // inside the 75-frame slow window when sust_gw_allow == true, but NOT when sust_gw_allow == false:
            GpuFloorAuto ga_sust = {0}, ga_nosust = {0};
            const uint64_t p30 = 33333333ull;
            bool boosted_sust = false, boosted_nosust = false;
            for (uint64_t f = 1; f <= 60; f++) {
                uint64_t dt = (f == 15 || f == 35 || f == 55) ? 45000000ull : 33000000ull;  // 1 miss per 20f window
                if (gpufloor_auto_step_ex(&ga_sust, f, dt, p30, true, true)) boosted_sust = true;
                if (gpufloor_auto_step_ex(&ga_nosust, f, dt, p30, true, false)) boosted_nosust = true;
            }
            assert(boosted_sust == true);
            assert(boosted_nosust == false);
            assert(ga_sust.misses_total == 3ull);

            // 3. Guest heap range guard, pool-finalize GPU copy wait, & scaled depth readback fallback:
            const uint64_t HBASE = 0x340000000ull, HMAX = 0x00D0000000ull;
            assert(heap_tex_proactive_watermark_bytes(285ull * MB) == 260ull * MB);
            assert(heap_tex_proactive_target_bytes(285ull * MB) == 245ull * MB);
            assert(heap_wb_range_in_guest_heap(HBASE, 4096ull, HBASE, HMAX) == true);
            assert(heap_wb_range_in_guest_heap(HBASE + HMAX - 4096ull, 4096ull, HBASE, HMAX) == true);
            assert(heap_wb_range_in_guest_heap(HBASE + HMAX - 4096ull, 4097ull, HBASE, HMAX) == false);
            assert(heap_wb_range_in_guest_heap(HBASE - 4096ull, 4096ull, HBASE, HMAX) == false);
            assert(heap_wb_range_in_guest_heap(HBASE, 0ull, HBASE, HMAX) == false);
            assert(heap_wb_range_in_guest_heap(UINT64_MAX - 16ull, 32ull, HBASE, HMAX) == false);

            const uint64_t clo[3] = {HBASE + 0x10000ull, HBASE + 0x30000ull, HBASE + 0x50000ull};
            const uint64_t chi[3] = {HBASE + 0x20000ull, HBASE + 0x40000ull, HBASE + 0x60000ull};
            const uint64_t cseq[3] = {100ull, 105ull, 108ull};
            assert(heap_wb_pool_finalize_wait_seq(HBASE + 0x20000ull, HBASE + 0x30000ull, clo, chi, cseq, 3, 99ull) == 0ull);
            assert(heap_wb_pool_finalize_wait_seq(HBASE + 0x18000ull, HBASE + 0x38000ull, clo, chi, cseq, 3, 99ull) == 105ull);
            assert(heap_wb_pool_finalize_wait_seq(HBASE + 0x18000ull, HBASE + 0x38000ull, clo, chi, cseq, 3, 105ull) == 0ull);
            assert(heap_wb_pool_finalize_wait_seq(HBASE, HBASE + 0x80000ull, clo, chi, cseq, 3, 104ull) == 108ull);

            int32_t ox = -1, oy = -1;
            uint32_t ow = 0, oh = 0;
            heap_readback_scaled_coord(800, 16, 1600, 1024, &ox, &ow);
            assert(ox == 512 && ow == 10 && (uint32_t)ox + ow <= 1024u);
            heap_readback_scaled_coord(1599, 16, 1600, 1024, &ox, &ow);
            assert(ox == 1023 && ow == 1 && (uint32_t)ox + ow <= 1024u);
            heap_readback_scaled_coord(0, 1600, 1600, 1152, &ox, &ow);
            assert(ox == 0 && ow == 1152);
            heap_readback_scaled_coord(450, 1, 900, 573, &oy, &oh);
            assert(oy == 286 && oh == 1 && (uint32_t)oy + oh <= 573u);
        }

        // p17: SIGSEGV-elimination (exact Tegra GOB surface bytes + pool guard), 4-tier 28 MB write-back pool,
        // and cross-submit StageSnap reuse:
        {
            // 1. Exact Tegra GOB surface byte footprint (matches tegra.c level_size):
            //    - 1x1 R16F (bpb=2, bh=0): 1 GOB wide x 8 rows = 512 bytes (p16 underestimated as 2 bytes!)
            assert(heap_wb_surface_bytes(1u, 1u, 2u, 0u, 0ull) == 512ull);
            //    - 12x1 R11G11B10F (bpb=4, bh=0): 1 GOB wide x 8 rows = 512 bytes
            assert(heap_wb_surface_bytes(12u, 1u, 4u, 0u, 0ull) == 512ull);
            //    - 260x260 RG8 (bpb=2, bh=4 -> 128 GOB rows/block, 3 blocks tall, 9 GOBs wide): 9 * 8192 * 3 = 221184 bytes
            assert(heap_wb_surface_bytes(260u, 260u, 2u, 4u, 0ull) == 9ull * 8192ull * 3ull);
            //    - 260x260 RGBA8 (bpb=4, bh=4 -> 17 GOBs wide x 3 blocks tall): 17 * 8192 * 3 = 417792 bytes
            assert(heap_wb_surface_bytes(260u, 260u, 4u, 4u, 0ull) == 17ull * 8192ull * 3ull);
            //    - Linear surface (wb=32, hb=16, bpb=4 -> row=128 B, pitch=256): exact last written byte = 15*256 + 128 = 3968 B;
            //      1-row linear (12x1 RGBA8 pitch=64) = 48 B exact; undersized pitch clamps to wb*bpb
            assert(heap_wb_surface_bytes(32u, 16u, 4u, 0u, 256ull) == 15ull * 256ull + 128ull);
            assert(heap_wb_surface_bytes(12u, 1u, 4u, 0u, 64ull) == 48ull);
            assert(heap_wb_surface_bytes(32u, 16u, 4u, 0u, 64ull) == 2048ull);
            assert(heap_wb_surface_bytes(0u, 16u, 4u, 0u, 0ull) == 0ull);

            // 2. Pool-range guard prevents out-of-pool write-back scribbling:
            const uint64_t PBASE = 0x360000000ull, PSIZE = 0x1000000ull;
            assert(heap_wb_range_in_pool(PBASE, 512ull, PBASE, PSIZE) == true);
            assert(heap_wb_range_in_pool(PBASE + PSIZE - 512ull, 512ull, PBASE, PSIZE) == true);
            assert(heap_wb_range_in_pool(PBASE + PSIZE - 512ull, 513ull, PBASE, PSIZE) == false);
            assert(heap_wb_range_in_pool(PBASE - 512ull, 512ull, PBASE, PSIZE) == false);
            assert(heap_wb_range_in_pool(PBASE, 0ull, PBASE, PSIZE) == false);
            assert(heap_wb_range_in_pool(PBASE, 512ull, PBASE, 0ull) == false);

            // 3. p20 4-tier 19.5 MiB tight / 39.0 MiB default write-back pool (256/48/24/8: 2x big slots, -0.75 MiB vs p19):
            uint64_t tight_wb_bytes = (uint64_t)HEAP_WB_SMALL_SLOTS * 4096ull +
                                      (uint64_t)heap_wb_med_slots(true) * (uint64_t)HEAP_WB_MED_SLOT_BYTES +
                                      (uint64_t)heap_wb_large_slots(true) * (uint64_t)HEAP_WB_LARGE_SLOT_BYTES +
                                      (uint64_t)heap_wb_big_slots(true, NULL) * (1024ull * 1024ull);
            uint64_t def_wb_bytes = (uint64_t)HEAP_WB_SMALL_SLOTS * 4096ull +
                                    (uint64_t)heap_wb_med_slots(false) * (uint64_t)HEAP_WB_MED_SLOT_BYTES +
                                    (uint64_t)heap_wb_large_slots(false) * (uint64_t)HEAP_WB_LARGE_SLOT_BYTES +
                                    (uint64_t)heap_wb_big_slots(false, NULL) * (1024ull * 1024ull);
            assert(tight_wb_bytes == (19ull * MB + 512ull * 1024ull));  // exact 19.5 MiB (1 + 3 + 7.5 + 8; 32 terrain tile slots)
            assert(def_wb_bytes == 39ull * MB);
            assert(heap_wb_select_tier4(4096ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_SMALL);
            assert(heap_wb_select_tier4(65536ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_MED);
            assert(heap_wb_select_tier4(260ull * 260ull * 2ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_LARGE); // 132 KB terrain normal
            assert(heap_wb_select_tier4(260ull * 260ull * 4ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_LARGE); // 264 KB terrain height
            assert(heap_wb_select_tier4(327681ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_BIG);
            assert(heap_wb_select_tier4(512ull * 1024ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_BIG);
            assert(heap_wb_select_tier4(1024ull * 1024ull, 4096ull, 65536ull, 327680ull) == HEAP_WB_TIER_BIG);

            // 4. Cross-submit StageSnap reuse within same frame:
            assert(heap_stage_snap_seq_valid(false, false, 10ull, 10ull, 5ull, 5ull, 2ull, 2ull, 7u, 7u) == true);   // same seq always OK
            assert(heap_stage_snap_seq_valid(false, false, 10ull, 11ull, 5ull, 5ull, 2ull, 2ull, 7u, 7u) == false);  // !fdedup -> miss cross-submit
            assert(heap_stage_snap_seq_valid(true, false, 10ull, 11ull, 5ull, 5ull, 2ull, 2ull, 7u, 7u) == true);    // fdedup + same frame/pool -> hit!
            assert(heap_stage_snap_seq_valid(true, true, 10ull, 11ull, 5ull, 5ull, 2ull, 2ull, 7u, 7u) == false);    // ui2d_gmem_snap stays per-seq
            assert(heap_stage_snap_seq_valid(true, false, 10ull, 11ull, 5ull, 5ull, 2ull, 3ull, 7u, 7u) == false);   // pool_gen reset -> miss
            assert(heap_stage_snap_seq_valid(true, false, 10ull, 11ull, 5ull, 6ull, 2ull, 2ull, 7u, 7u) == false);   // new frame -> miss
            assert(heap_stage_snap_seq_valid(true, false, 10ull, 11ull, 5ull, 5ull, 2ull, 2ull, 7u, 8u) == false);   // inval_gen changed -> miss

            // 5. p17 snowy-island chunk flush gate tuning (16 ms chunk, 22 ms split, 128 min ops):
            assert(HEAP_VK_COALESCE_CHUNK_US == 16000L);
            assert(HEAP_VK_COALESCE_SPLIT_US == 22000L);
            assert(HEAP_VK_CHUNK_MIN_OPS == 128u);
        }

        // p18: Hyrule-Field OOM-fix, hard VRAM-cap enforcement, feedback pass-break optimization,
        // and thermal-clamp gpufloor pass:
        {
            const uint64_t MB = 1ull << 20;
            const uint64_t KB = 1ull << 10;
            const uint64_t BUD = 285ull * MB;
            const uint64_t TGT = heap_tex_evict_low_water_bytes(BUD);

            // 1. Hyrule-Field MemAvailable pressure tiers, effective budget tightening, Scudo cadence, & OOM recovery:
            assert(heap_mem_pressure_level(0ull, true, false) == HEAP_MEM_PRESSURE_NONE);
            assert(heap_mem_pressure_level(550ull, true, false) == HEAP_MEM_PRESSURE_NONE);
            assert(heap_mem_pressure_level(549ull, true, false) == HEAP_MEM_PRESSURE_WARN);
            assert(heap_mem_pressure_level(380ull, true, false) == HEAP_MEM_PRESSURE_WARN);
            assert(heap_mem_pressure_level(379ull, true, false) == HEAP_MEM_PRESSURE_CRIT);
            assert(heap_mem_pressure_level(300ull, false, false) == HEAP_MEM_PRESSURE_NONE);  // 12 GB+ unaffected
            assert(heap_mem_pressure_level(300ull, false, true) == HEAP_MEM_PRESSURE_CRIT);    // low-RAM protected

            assert(heap_tex_effective_budget_bytes(0ull, HEAP_MEM_PRESSURE_CRIT) == 0ull);
            assert(heap_tex_effective_budget_bytes(BUD, HEAP_MEM_PRESSURE_NONE) == BUD);
            assert(heap_tex_effective_budget_bytes(BUD, HEAP_MEM_PRESSURE_WARN) == (BUD * 85ull) / 100ull);
            assert(heap_tex_effective_budget_bytes(BUD, HEAP_MEM_PRESSURE_CRIT) == (BUD * 75ull) / 100ull);
            assert(heap_tex_effective_budget_bytes(140ull * MB, HEAP_MEM_PRESSURE_CRIT) == 128ull * MB);

            // Extended Scudo purge cadence: 60 s normal, 30 s < 1100 MB, 8 s < 550 MB, plus >= 48 MB slack & >= 12 cold shaders:
            assert(heap_scudo_periodic_purge_due_ex(17999ull, 10000ull, 500ull) == false);
            assert(heap_scudo_periodic_purge_due_ex(18000ull, 10000ull, 500ull) == true);
            assert(heap_scudo_periodic_purge_due_ex(39999ull, 10000ull, 900ull) == false);
            assert(heap_scudo_periodic_purge_due_ex(40000ull, 10000ull, 900ull) == true);
            assert(heap_scudo_periodic_purge_due_ex(69999ull, 10000ull, 1500ull) == false);
            assert(heap_scudo_periodic_purge_due_ex(70000ull, 10000ull, 1500ull) == true);
            // Malloc mapped slack >= 48 MB triggers after 20 s gap even when MemAvailable is healthy:
            assert(heap_scudo_periodic_or_slack_purge_due(29999ull, 10000ull, 1500ull, 64ull) == false);
            assert(heap_scudo_periodic_or_slack_purge_due(30000ull, 10000ull, 1500ull, 47ull) == false);
            assert(heap_scudo_periodic_or_slack_purge_due(30000ull, 10000ull, 1500ull, 48ull) == true);
            // Cold shader translation burst (>= 12 new cold translates, >= 20 s gap):
            assert(heap_scudo_cold_translate_purge_due(11ull, 0ull, 50000ull, 10000ull) == false);
            assert(heap_scudo_cold_translate_purge_due(12ull, 0ull, 29999ull, 10000ull) == false);
            assert(heap_scudo_cold_translate_purge_due(12ull, 0ull, 30000ull, 10000ull) == true);
            assert(heap_scudo_cold_translate_purge_due(23ull, 12ull, 60000ull, 30000ull) == false);
            assert(heap_scudo_cold_translate_purge_due(24ull, 12ull, 60000ull, 30000ull) == true);

            // Hard-OOM format preservation & aggressive target:
            assert(heap_tex_oom_retry_keep_format(-2) == true);   // VK_ERROR_OUT_OF_DEVICE_MEMORY
            assert(heap_tex_oom_retry_keep_format(-1) == true);   // VK_ERROR_OUT_OF_HOST_MEMORY
            assert(heap_tex_oom_retry_keep_format(-11) == false); // VK_ERROR_FORMAT_NOT_SUPPORTED -> RGBA8 fallback
            assert(heap_tex_oom_target_bytes(240ull * MB, BUD, 8ull * MB, false) == BUD / 2ull);
            assert(heap_tex_oom_target_bytes(240ull * MB, BUD, 8ull * MB, true) == (BUD * 40ull) / 100ull);
            assert(heap_tex_oom_target_bytes(100ull * MB, BUD, 40ull * MB, false) == 20ull * MB);

            // 2. High-pressure VRAM-cap enforcement (live > budget + 48 MB = 333 MB OR gpu_mem > 540 MB):
            assert(heap_tex_hard_ceiling_bytes(BUD) == 333ull * MB);
            assert(heap_tex_hard_ceiling_bytes(0ull) == 0ull);
            assert(heap_tex_high_pressure_active(333ull * MB, BUD, 400ull * MB) == false);
            assert(heap_tex_high_pressure_active(334ull * MB, BUD, 400ull * MB) == true);
            assert(heap_tex_high_pressure_active(290ull * MB, BUD, 540ull * MB) == false);
            assert(heap_tex_high_pressure_active(290ull * MB, BUD, 541ull * MB) == true);
            assert(heap_tex_high_pressure_active(280ull * MB, BUD, 600ull * MB) == false);  // under budget -> no thrash
            assert(HEAP_TEX_HIGH_PRESSURE_IDLE_FRAMES == 30);
            assert(HEAP_TEX_HIGH_PRESSURE_BACKOFF_FRAMES == 15);
            assert(HEAP_TEX_HIGH_PRESSURE_CLEAR_MB == 315);
            int hcnt = 0;
            uint64_t hbytes = 0;
            heap_tex_evict_slice_limits_p18(true, true, false, &hcnt, &hbytes);
            assert(hcnt == HEAP_TEX_EVICT_HARD_CAP_SLICE_COUNT && hbytes == 48ull * MB);
            assert(heap_tex_evict_slice_should_stop_p18(true, true, false, 63, 47ull * MB) == false);
            assert(heap_tex_evict_slice_should_stop_p18(true, true, false, 64, 10ull * MB) == true);
            assert(heap_tex_evict_slice_should_stop_p18(true, true, false, 8, 48ull * MB) == true);

            // Frame slice gate bypasses 90-300f low-yield lockouts & post-menu settle above 333 MB or gpu_mem > 540 MB:
            bool hcap = false, hemerg = false, hcont = false;
            assert(heap_tex_budget_should_evict_slice_p18(336ull * MB, BUD, 450ull * MB, TGT, 1000ull, 995ull, 999ull, 995ull,
                                                          3u, 0ull, false, false, &hcap, &hemerg, &hcont) == true);
            assert(hcap && hemerg && !hcont);
            // Also triggers high-pressure when live=300 MB (> 285 MB) and gpu_mem=550 MB (> 540 MB):
            assert(heap_tex_budget_should_evict_slice_p18(300ull * MB, BUD, 550ull * MB, TGT, 1000ull, 995ull, 999ull, 995ull,
                                                          3u, 0ull, false, false, &hcap, &hemerg, &hcont) == true);
            assert(hcap && hemerg && !hcont);
            // Same-frame dedup still prevents double eviction in one frame:
            assert(heap_tex_budget_should_evict_slice_p18(336ull * MB, BUD, 550ull * MB, TGT, 1000ull, 995ull, 1000ull, 0ull,
                                                          0u, 0ull, false, false, &hcap, &hemerg, &hcont) == false);
            // High-pressure low-yield enforces <= 15-frame anti-spin backoff (never 90-300f lockout):
            assert(heap_tex_budget_should_evict_slice_p18(336ull * MB, BUD, 450ull * MB, TGT, 1014ull, 1000ull, 1000ull, 0ull,
                                                          3u, 1000ull, true, false, &hcap, &hemerg, &hcont) == false);
            assert(heap_tex_budget_should_evict_slice_p18(336ull * MB, BUD, 450ull * MB, TGT, 1015ull, 1000ull, 1000ull, 0ull,
                                                          3u, 1000ull, true, false, &hcap, &hemerg, &hcont) == true && hcap);
            // Pre-alloc gate catches sub-4 MB (>= 512 KB) Hyrule-Field streaming floods above 333 MB or gpu_mem > 540 MB:
            assert(heap_tex_prealloc_should_evict_p18(333ull * MB, BUD, 450ull * MB, 256ull * KB, 1000ull, 990ull, 999ull,
                                                      2u, 0ull, false, &hcap, &hemerg) == false);
            assert(heap_tex_prealloc_should_evict_p18(333ull * MB, BUD, 450ull * MB, 512ull * KB, 1000ull, 990ull, 999ull,
                                                      2u, 0ull, false, &hcap, &hemerg) == true && hcap && hemerg);
            assert(heap_tex_prealloc_should_evict_p18(333ull * MB, BUD, 450ull * MB, 1ull * MB, 1000ull, 990ull, 1000ull,
                                                      0u, 0ull, false, &hcap, &hemerg) == false);

            // 3. Feedback pass-break optimization:
            //   - Filter dummy BeginRecording CMD_BARRIER=0 & non-fb/tex barriers:
            assert(heap_fb_barrier_flushes_dirty(0x00u) == false);  // BeginRecording sentinel
            assert(heap_fb_barrier_flushes_dirty(0x08u) == false);  // ORDER_INDIRECT_DATA
            assert(heap_fb_barrier_flushes_dirty(0x20u) == false);  // INVALIDATE_SHADER
            assert(heap_fb_barrier_flushes_dirty(0x40u) == false);  // INVALIDATE_TEXTURE_DESCRIPTOR
            assert(heap_fb_barrier_flushes_dirty(0x80u) == false);  // INVALIDATE_ZCULL
            assert(heap_fb_barrier_flushes_dirty(0xE8u) == false);  // all non-fb/tex combined
            assert(heap_fb_barrier_flushes_dirty(0x01u) == true);   // ORDER_PRIMITIVES
            assert(heap_fb_barrier_flushes_dirty(0x02u) == true);   // ORDER_FRAGMENTS
            assert(heap_fb_barrier_flushes_dirty(0x04u) == true);   // ORDER_FRAGMENTS_TILED
            assert(heap_fb_barrier_flushes_dirty(0x10u) == true);   // INVALIDATE_TEXTURE
            //   - Spec-valid depth pass-break enabled on both Turnip & Mali by default, env overridable:
            assert(heap_fb_depth_break_on(true, false, NULL, NULL) == true);
            assert(heap_fb_depth_break_on(false, true, NULL, NULL) == true);
            assert(heap_fb_depth_break_on(false, false, NULL, NULL) == false);
            assert(heap_fb_depth_break_on(false, true, "1", NULL) == false);  // LARECOMP_FEEDBACK_DEPTH_COPY=1
            assert(heap_fb_depth_break_on(false, true, NULL, "0") == false);  // LARECOMP_FEEDBACK_DEPTH_BREAK=0
            assert(heap_fb_depth_break_on(false, false, NULL, "1") == true);  // LARECOMP_FEEDBACK_DEPTH_BREAK=1
            //   - Smart snap_tex[8] slot picker prefers inactive slots over active slots:
            bool sok[8] = {true, true, false, true, true, true, true, true};
            uint32_t rr = 0u;
            assert(heap_fb_pick_snap_slot(sok, &rr) == 2);
            sok[2] = true;
            assert(heap_fb_pick_snap_slot(sok, &rr) == 0 && rr == 1u);
            assert(heap_fb_pick_snap_slot(sok, &rr) == 1 && rr == 2u);
            //   - Narrow barrier & dynamic-rendering pass-state preservation eligibility:
            assert(heap_fb_narrow_barrier_allow(true, true, false, false, false, 0x3u) == true);
            assert(heap_fb_narrow_barrier_allow(false, true, false, false, false, 0x3u) == false);
            assert(heap_fb_narrow_barrier_allow(true, false, false, false, false, 0x3u) == false);
            assert(heap_fb_narrow_barrier_allow(true, true, true, false, false, 0x3u) == false);
            assert(heap_fb_narrow_barrier_allow(true, true, false, true, false, 0x3u) == false);
            assert(heap_fb_narrow_barrier_allow(true, true, false, false, true, 0x3u) == false);
            assert(heap_fb_narrow_barrier_allow(true, true, false, false, false, 0u) == false);
            assert(heap_fb_keep_pass_state(true, true, true) == true);
            assert(heap_fb_keep_pass_state(true, false, true) == false);
            assert(heap_fb_keep_pass_state(true, true, false) == false);
            //   - Turnip VK_KHR_dynamic_rendering_local_read in-pass barrier (self-feedback color decals only; read-only
            //     Ultrahand/glow/water & depth still take the clean pass-break for 100% cross-tile visibility):
            assert(heap_fb_inpass_barrier_env_on(NULL) == true);
            assert(heap_fb_inpass_barrier_env_on("") == true);
            assert(heap_fb_inpass_barrier_env_on("1") == true);
            assert(heap_fb_inpass_barrier_env_on("0") == false);
            assert(heap_fb_inpass_barrier_allow(true, true, true, true, true, 1u << 0, 1u << 0, 1u << 0) == true);   // self-feedback C0
            assert(heap_fb_inpass_barrier_allow(true, true, true, true, true, 1u << 0, 0u, 1u << 0) == false);       // read-only (Ultrahand/glow) -> pass break!
            assert(heap_fb_inpass_barrier_allow(true, true, true, true, true, 1u << 8, 1u << 8, 1u << 8) == false);  // depth -> pass break!
            assert(heap_fb_inpass_barrier_allow(true, true, false, true, true, 1u << 0, 1u << 0, 1u << 0) == false); // no local_read ext -> pass break!
            assert(heap_fb_inpass_barrier_allow(true, true, true, true, false, 1u << 0, 1u << 0, 1u << 0) == false); // non-Turnip -> pass break!
            assert(heap_fb_inpass_barrier_allow(false, true, true, true, true, 1u << 0, 1u << 0, 1u << 0) == false); // env=0 -> pass break!

            // 4. Thermal-clamp gpufloor pass (41.8 C T3 cutoff, 41.2 C sust-gw cutoff, os_clamp <= 285 MHz -> 20 s backoff):
            //   - 1.0 C thermal-3 hysteresis (41.8 -> 40.8 C recovery) vs 2.0 C hard hysteresis (43.0 -> 41.0 C):
            GpuFloorSmart sp18 = {0};
            const uint64_t MS18 = 1000000ull;
            gpufloor_smart_update_p18(&sp18, 1000 * MS18, 0, 39000, 3, 1000, 43000);
            gpufloor_smart_update_p18(&sp18, 1500 * MS18, 150 * MS18, 41800, 3, 1000, 43000);
            assert(sp18.gpu_bound && sp18.temp_hot);
            gpufloor_smart_update_p18(&sp18, 1600 * MS18, 150 * MS18, 40900, 3, 1000, 43000);
            assert(sp18.temp_hot);  // still above 40.8 C
            gpufloor_smart_update_p18(&sp18, 1700 * MS18, 150 * MS18, 40800, 3, 1000, 43000);
            assert(!sp18.temp_hot); // recovered at <= 40.8 C
            //   - Escalation to hard >= 43.0 C enforces full 2.0 C hysteresis (stays hot at 41.5 C, clears at <= 41.0 C):
            gpufloor_smart_update_p18(&sp18, 1750 * MS18, 150 * MS18, 43000, 3, 1000, 43000);
            assert(sp18.temp_hot && sp18.hard_hot);
            gpufloor_smart_update_p18(&sp18, 1800 * MS18, 150 * MS18, 41500, 3, 1000, 43000);
            assert(sp18.temp_hot);
            gpufloor_smart_update_p18(&sp18, 1850 * MS18, 150 * MS18, 40800, 3, 1000, 43000);
            assert(!sp18.temp_hot && !sp18.hard_hot);
            //   - Severe gpuwait (>= 25%) rescue allowed in 41.2..41.7 C thermal-3 band:
            assert(sp18.gpuwait_pct == 30u);
            assert(gpufloor_smart_allow_severe_gw(&sp18, 41500, 3) == true);
            assert(gpufloor_smart_allow_severe_gw(&sp18, 41800, 3) == false);
            assert(gpufloor_smart_allow_severe_gw(&sp18, 41500, 4) == false);
            //   - OS thermal-clamp detector (gated=os_clamp): <= 285 MHz at thermal >= 3 for >= 2 s (or >= 200 beats) -> 20 s backoff:
            GpuFloorClamp cl = {0};
            // Time-based trigger (>= 2 s at 220 MHz):
            assert(!gpufloor_clamp_update(&cl, 1000 * MS18, true, 100ull, 220, -1, 41500, 3));
            assert(!gpufloor_clamp_update(&cl, 1500 * MS18, true, 140ull, 220, -1, 41500, 3) && !cl.clock_clamped);
            assert(!gpufloor_clamp_update(&cl, 2500 * MS18, true, 220ull, 220, -1, 41500, 3) && !cl.clock_clamped);
            assert(gpufloor_clamp_update(&cl, 3000 * MS18, true, 260ull, 220, -1, 41500, 3) && cl.clock_clamped);
            assert(!gpufloor_clamp_update(&cl, 15000 * MS18, false, 260ull, 220, 220, 41500, 3) && cl.clock_clamped);
            assert(gpufloor_clamp_update(&cl, 16000 * MS18, false, 260ull, 220, 525, 41500, 3) && !cl.clock_clamped);
            // Beat-based trigger (>= 200 beats while <= 285 MHz across >= 2 samples):
            assert(!gpufloor_clamp_update(&cl, 20000 * MS18, true, 500ull, 285, -1, 41500, 3));
            assert(gpufloor_clamp_update(&cl, 21000 * MS18, true, 700ull, 285, -1, 41500, 3) && cl.clock_clamped);
            // Holds for full 20 s unless max_freq >= 450 MHz or cooled <= 39.5 C & thermal < 3:
            assert(!gpufloor_clamp_update(&cl, 40999 * MS18, false, 700ull, 220, -1, 41200, 3) && cl.clock_clamped);
            assert(gpufloor_clamp_update(&cl, 41000 * MS18, false, 700ull, 220, -1, 41200, 3) && !cl.clock_clamped);
            // Immediate trigger when sysfs max_freq <= 285 MHz at thermal >= 3:
            assert(gpufloor_clamp_update(&cl, 42000 * MS18, true, 710ull, 220, 220, 41200, 3) && cl.clock_clamped);
            assert(gpufloor_clamp_update(&cl, 62000 * MS18, false, 710ull, 220, -1, 41200, 3) && !cl.clock_clamped);
            // Above 285 MHz (e.g. 317 MHz) or thermal < 3 does NOT trip os_clamp:
            assert(!gpufloor_clamp_update(&cl, 63000 * MS18, true, 800ull, 317, -1, 41200, 3));
            assert(!gpufloor_clamp_update(&cl, 66000 * MS18, true, 1200ull, 317, -1, 41200, 3) && !cl.clock_clamped);
            assert(!gpufloor_clamp_update(&cl, 67000 * MS18, true, 1200ull, 220, -1, 38000, 2));
            assert(!gpufloor_clamp_update(&cl, 70000 * MS18, true, 1500ull, 220, -1, 38000, 2) && !cl.clock_clamped);
            //   - Warm/thermal-3 bounded burst hold (180f hold / 300f max continuous + 90f breath; no 600..4800 runaway):
            GpuFloorAuto ga18 = {0};
            GpuFloorClamp cl18 = {0};
            const uint64_t p30 = 33333333ull;
            bool started = false;
            uint64_t start_f = 0, dropped_f = 0;
            for (uint64_t f = 1; f <= 420; f++) {
                bool b = gpufloor_auto_step_p18(&ga18, &cl18, f, 45000000ull, p30, true, true, false, true);
                if (b && !started) { started = true; start_f = f; assert(ga18.hold == GPUFLOOR_CLAMP_HOLD_FRAMES); }
                else if (!b && started && !dropped_f) { dropped_f = f; break; }
            }
            assert(started && dropped_f == start_f + GPUFLOOR_CLAMP_MAX_CONT_FRAMES);
            assert(cl18.breath_until_frame == dropped_f + GPUFLOOR_CLAMP_BREATH_FRAMES);
            //   - During 90-frame cool-off breath, floor stays 0 even with misses:
            assert(gpufloor_auto_step_p18(&ga18, &cl18, dropped_f + 10, 45000000ull, p30, true, true, false, true) == false);
            //   - Manual Mode 1 hard overheat safety (43.0 C / thermal 4 trip, 41.0 C cool):
            bool m1hot = false;
            assert(gpufloor_mode1_allow(true, 42900, 3, 43000, &m1hot) == true && !m1hot);
            assert(gpufloor_mode1_allow(true, 43000, 3, 43000, &m1hot) == false && m1hot);
            assert(gpufloor_mode1_allow(true, 41500, 3, 43000, &m1hot) == false && m1hot);
            assert(gpufloor_mode1_allow(true, 41000, 3, 43000, &m1hot) == true && !m1hot);
            assert(gpufloor_mode1_allow(true, 38000, 4, 43000, &m1hot) == false && m1hot);
            assert(gpufloor_mode1_allow(false, 45000, 4, 43000, &m1hot) == true && !m1hot);
            //   - Adaptive KGSL beat period (8 ms cool, 10 ms warm/thermal-3, env overrides):
            assert(gpufloor_beat_period_ms(0L, 38000, 1) == 8L);
            assert(gpufloor_beat_period_ms(0L, 40500, 2) == 10L);
            assert(gpufloor_beat_period_ms(0L, 38000, 3) == 10L);
            assert(gpufloor_beat_period_ms(12L, 41500, 3) == 12L);
        }

        // ---- p19 pass: (A) Android 16 Game-Hub hooks, (B) Hyrule Field thrash & 96 MB loading-ring fixes,
        //                (C) Unified <= 8 GB RAM caps across BOTH GPU-Mem-On and GPU-Mem-Off ----
        {
            // (A) Game-Hub-equivalent Android 16 hooks (android_game_hooks.h):
            assert(android_trim_memory_severity(0) == ANDROID_TRIM_NONE);
            assert(android_trim_memory_severity(5) == ANDROID_TRIM_LIGHT);   // TRIM_MEMORY_RUNNING_MODERATE
            assert(android_trim_memory_severity(10) == ANDROID_TRIM_LIGHT);  // TRIM_MEMORY_RUNNING_LOW
            assert(android_trim_memory_severity(20) == ANDROID_TRIM_LIGHT);  // TRIM_MEMORY_UI_HIDDEN
            assert(android_trim_memory_severity(15) == ANDROID_TRIM_HEAVY);  // TRIM_MEMORY_RUNNING_CRITICAL
            assert(android_trim_memory_severity(40) == ANDROID_TRIM_HEAVY);  // TRIM_MEMORY_BACKGROUND
            assert(android_trim_memory_severity(80) == ANDROID_TRIM_HEAVY);  // TRIM_MEMORY_COMPLETE

            assert(android_game_state_desired(true, false, false) == ANDROID_GAME_STATE_MENU);
            assert(android_game_state_desired(false, true, true) == ANDROID_GAME_STATE_MENU);
            assert(android_game_state_desired(false, false, false) == ANDROID_GAME_STATE_LOADING);
            assert(android_game_state_desired(false, false, true) == ANDROID_GAME_STATE_GAMEPLAY);

            AndroidGameStateTracker gst;
            android_game_state_tracker_init(&gst);
            int emit = -1;
            const uint64_t MS19 = 1000000ull;
            // Boot -> LOADING emitted immediately; repeated LOADING deduplicated:
            assert(android_game_state_step(&gst, ANDROID_GAME_STATE_LOADING, 1000 * MS19, &emit) && emit == ANDROID_GAME_STATE_LOADING);
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_LOADING, 1500 * MS19, &emit));
            // World entry -> GAMEPLAY emitted after >= 250 ms IPC gap:
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_GAMEPLAY, 1100 * MS19, &emit));
            assert(android_game_state_step(&gst, ANDROID_GAME_STATE_GAMEPLAY, 1400 * MS19, &emit) && emit == ANDROID_GAME_STATE_GAMEPLAY);
            // Brief D-pad quick-switch (< 500 ms) leaving GAMEPLAY -> debounced, 0 Binder IPCs:
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_MENU, 2000 * MS19, &emit));
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_MENU, 2400 * MS19, &emit));
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_GAMEPLAY, 2450 * MS19, &emit));
            // Sustained pause menu (>= 500 ms) -> emits MENU:
            assert(!android_game_state_step(&gst, ANDROID_GAME_STATE_MENU, 3000 * MS19, &emit));
            assert(android_game_state_step(&gst, ANDROID_GAME_STATE_MENU, 3500 * MS19, &emit) && emit == ANDROID_GAME_STATE_MENU);

            assert(android_adpf_graphics_pipeline_env_on(NULL) == true);
            assert(android_adpf_graphics_pipeline_env_on("0") == false);
            assert(android_adpf_gpu_timing_env_on(NULL, 34) == false);
            assert(android_adpf_gpu_timing_env_on(NULL, 35) == true);
            assert(android_adpf_gpu_timing_env_on(NULL, 36) == true);
            assert(android_adpf_gpu_timing_env_on("0", 36) == false);
            assert(android_adpf_gpu_timing_env_on("1", 34) == true);
            assert(android_game_state_env_on(NULL) == true);
            assert(android_game_state_env_on("0") == false);

            assert(android_adpf_workload_reset_allow(1000 * MS19, 0ull) == true);
            assert(android_adpf_workload_reset_allow(1500 * MS19, 1000 * MS19) == false);
            assert(android_adpf_workload_reset_allow(2000 * MS19, 1000 * MS19) == true);
            assert(android_adpf_workload_increase_allow(5000 * MS19, 2000 * MS19, 39000, 3, false) == true);
            assert(android_adpf_workload_increase_allow(5000 * MS19, 3500 * MS19, 39000, 3, false) == false); // < 2 s gap
            assert(android_adpf_workload_increase_allow(5000 * MS19, 2000 * MS19, 41200, 3, false) == false); // >= 41.2 C
            assert(android_adpf_workload_increase_allow(5000 * MS19, 2000 * MS19, 38000, 4, false) == false); // thermal CRITICAL
            assert(android_adpf_workload_increase_allow(5000 * MS19, 2000 * MS19, 38000, 3, true) == false);  // os_clamp active

            // (A2) SurfaceFlinger cadence lock target FPS (ANativeWindow_setFrameRateWithChangeStrategy):
            assert(near_f(heap_window_target_fps_p19(1, 30, 120, 0, false, 0), 30.0f));   // Video 30 fps -> 30.0f!
            assert(near_f(heap_window_target_fps_p19(2, 30, 120, 0, false, 0), 60.0f));   // Video 60 fps -> 60.0f!
            assert(near_f(heap_window_target_fps_p19(3, 30, 120, 0, false, 0), 20.0f));   // Video 20 fps -> 20.0f!
            assert(near_f(heap_window_target_fps_p19(4, 40, 120, 0, false, 0), 40.0f));   // 40 fps mode
            assert(near_f(heap_window_target_fps_p19(0, 30, 120, 30, false, 0), 30.0f));  // LARECOMP_S2NFG_TARGET_FPS=30
            assert(near_f(heap_window_target_fps_p19(0, 30, 120, 0, false, 0), 0.0f));    // unconstrained Auto
            assert(near_f(heap_window_target_fps_p19(1, 30, 120, 0, true, 60), 60.0f));   // FG 2x active

            // (A3) Event-driven Scudo periodic purge (45 s < 900 MB, 15 s < 550 MB, NEVER fires >= 900 MB):
            assert(heap_scudo_periodic_purge_due_p19(120000ull, 10000ull, 1200ull) == false); // >= 900 MB -> off!
            assert(heap_scudo_periodic_purge_due_p19(120000ull, 10000ull, 900ull) == false);  // == 900 MB -> off!
            assert(heap_scudo_periodic_purge_due_p19(54999ull, 10000ull, 850ull) == false);   // < 45 s gap
            assert(heap_scudo_periodic_purge_due_p19(55000ull, 10000ull, 850ull) == true);    // >= 45 s at < 900 MB
            assert(heap_scudo_periodic_purge_due_p19(24999ull, 10000ull, 500ull) == false);   // < 15 s gap at < 550 MB
            assert(heap_scudo_periodic_purge_due_p19(25000ull, 10000ull, 500ull) == true);    // >= 15 s at < 550 MB

            // (B1) p18 Hyrule Field texture thrash fixes (90f idle / 365 MB trigger / 320 MB target / 16 tex / 16 MB / 30f backoff):
            const uint64_t b285 = 285ull << 20;
            assert(heap_tex_effective_budget_bytes_p19(b285, HEAP_MEM_PRESSURE_NONE) == b285);
            assert(heap_tex_effective_budget_bytes_p19(b285, HEAP_MEM_PRESSURE_WARN) == (b285 * 90ull) / 100ull);
            assert(heap_tex_effective_budget_bytes_p19(b285, HEAP_MEM_PRESSURE_CRIT) == (b285 * 80ull) / 100ull);
            assert(heap_tex_effective_budget_bytes_p19(180ull << 20, HEAP_MEM_PRESSURE_CRIT) == (160ull << 20));
            assert(heap_tex_hard_ceiling_bytes_p19(b285) == (365ull << 20));          // budget + 80 MB = 365 MB
            assert(heap_tex_high_pressure_target_bytes_p19(b285) == (320ull << 20));  // budget + 35 MB = 320 MB

            assert(heap_tex_min_idle_p19(150ull, false, false, false, 12ull) == 150ull);
            assert(heap_tex_min_idle_p19(150ull, false, true, false, 12ull) == 90ull);  // soft emergency: 90f (~3 s)
            assert(heap_tex_min_idle_p19(150ull, true, true, false, 12ull) == 90ull);   // hard_cap: 90f (~3 s, up from 30f!)
            assert(heap_tex_min_idle_p19(150ull, true, true, true, 1ull) == 1ull);      // real hard OOM still goes to 1f

            // Thrash re-upload hold: re-uploading within 300f activates 300f non-OOM protection; hard_oom bypasses:
            assert(heap_tex_thrash_should_hold(500ull, 0ull) == false);
            assert(heap_tex_thrash_should_hold(500ull, 200ull) == true);
            assert(heap_tex_thrash_should_hold(501ull, 200ull) == false);
            assert(heap_tex_in_thrash_hold(600ull, 800ull, false) == true);
            assert(heap_tex_in_thrash_hold(800ull, 800ull, false) == false);
            assert(heap_tex_in_thrash_hold(600ull, 800ull, true) == false);

            // Bounded 30-frame low-yield backoff and smooth 16 tex / 16 MB per-frame slice:
            assert(heap_tex_hard_cap_backoff_frames_p19(0u) == 0ull);
            assert(heap_tex_hard_cap_backoff_frames_p19(1u) == 30ull);
            assert(heap_tex_hard_cap_backoff_frames_p19(3u) == 30ull);
            int p19_cnt = 0; uint64_t p19_b = 0;
            heap_tex_evict_slice_limits_p19(true, true, false, &p19_cnt, &p19_b);
            assert(p19_cnt == 16 && p19_b == (16ull << 20));
            heap_tex_evict_slice_limits_p19(true, true, true, &p19_cnt, &p19_b);
            assert(p19_cnt == HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT && p19_b == UINT64_MAX);

            // High-pressure triggers: > 365 MB OR gpu_mem > 580 MB OR MemAvailable < 550 MB (WARN):
            assert(heap_tex_high_pressure_active_p19(360ull << 20, b285, 570ull << 20, HEAP_MEM_PRESSURE_NONE) == false);
            assert(heap_tex_high_pressure_active_p19(366ull << 20, b285, 500ull << 20, HEAP_MEM_PRESSURE_NONE) == true);
            assert(heap_tex_high_pressure_active_p19(290ull << 20, b285, 585ull << 20, HEAP_MEM_PRESSURE_NONE) == true);
            assert(heap_tex_high_pressure_active_p19(325ull << 20, b285, 500ull << 20, HEAP_MEM_PRESSURE_WARN) == true);

            // Prealloc high-pressure floor at 2 MB (512 KB / 1.5 MB do NOT stall mid-draw; 2 MB triggers):
            bool p19_hc = false, p19_em = false, p19_cont = false;
            assert(!heap_tex_prealloc_should_evict_p19(370ull << 20, b285, 590ull << 20, HEAP_MEM_PRESSURE_NONE,
                                                       512ull << 10, 500ull, 490ull, 499ull, 3u, 450ull, 0u, &p19_hc, &p19_em));
            assert(!heap_tex_prealloc_should_evict_p19(370ull << 20, b285, 590ull << 20, HEAP_MEM_PRESSURE_NONE,
                                                       1536ull << 10, 500ull, 490ull, 499ull, 3u, 450ull, 0u, &p19_hc, &p19_em));
            assert(heap_tex_prealloc_should_evict_p19(370ull << 20, b285, 590ull << 20, HEAP_MEM_PRESSURE_NONE,
                                                      2ull << 20, 500ull, 490ull, 499ull, 3u, 450ull, 0u, &p19_hc, &p19_em) &&
                   p19_hc && p19_em);
            // Frame slice respects bounded 30f backoff on low-yield:
            assert(!heap_tex_budget_should_evict_slice_p19(370ull << 20, b285, 590ull << 20, HEAP_MEM_PRESSURE_NONE,
                                                           320ull << 20, 529ull, 490ull, 528ull, 0ull, 0u, 500ull, 1u, false,
                                                           &p19_hc, &p19_em, &p19_cont));
            assert(heap_tex_budget_should_evict_slice_p19(370ull << 20, b285, 590ull << 20, HEAP_MEM_PRESSURE_NONE,
                                                          320ull << 20, 530ull, 490ull, 529ull, 0ull, 0u, 500ull, 1u, false,
                                                          &p19_hc, &p19_em, &p19_cont) && p19_hc);

            // (B2) 48 MB (3-chunk) loading-ring cap & 45f overflow retirement:
            assert(heap_ring_max_chunks_p19(true, false, HEAP_MEM_PRESSURE_NONE, 0L, 16ull << 20) == 3); // 48 MB loading cap!
            assert(heap_ring_max_chunks_p19(true, true, HEAP_MEM_PRESSURE_WARN, 0L, 16ull << 20) == 3);  // 48 MB under WARN!
            assert(heap_ring_max_chunks_p19(true, true, HEAP_MEM_PRESSURE_NONE, 0L, 16ull << 20) == 3);  // 48 MB in world bursts!
            assert(heap_ring_max_chunks_p19(false, false, HEAP_MEM_PRESSURE_NONE, 0L, 64ull << 20) == 0);// 12 GB+ uncapped
            assert(heap_ring_max_chunks_p19(true, false, HEAP_MEM_PRESSURE_NONE, 80L, 16ull << 20) == 5);// LARECOMP_RING_MAX_MB

            // MRU chunk picker prefers hottest completed chunk (keeps chunks #3+ cold so loading ring retires!):
            uint64_t mru_sz[4] = {16ull << 20, 16ull << 20, 16ull << 20, 24ull << 20};
            uint64_t mru_sq[4] = {10ull, 12ull, 5ull, 4ull};
            uint64_t mru_fr[4] = {100ull, 120ull, 50ull, 40ull};
            assert(heap_ring_pick_chunk_mru(4, 0, 2, 3, 4ull << 20, 16ull << 20, 12ull, mru_sz, mru_sq, mru_fr) == 1);
            // Oversized chunk NOT reused for normal alloc when nchunks < max_chunks:
            uint64_t os_sz[2] = {16ull << 20, 24ull << 20};
            uint64_t os_sq[2] = {10ull, 5ull};
            uint64_t os_fr[2] = {100ull, 50ull};
            assert(heap_ring_pick_chunk_mru(2, 0, 2, 3, 4ull << 20, 16ull << 20, 10ull, os_sz, os_sq, os_fr) == -1);
            // Oversized chunk reused only when at max_chunks cap:
            assert(heap_ring_pick_chunk_mru(2, 0, 2, 2, 4ull << 20, 16ull << 20, 10ull, os_sz, os_sq, os_fr) == 1);

            // Deadlock-free wait-chunk selector skips active, unsubmitted (> submit_seq), pinned, and too-small chunks:
            uint64_t w_sz[4] = {16ull << 20, 16ull << 20, 16ull << 20, 8ull << 20};
            uint64_t w_sq[4] = {20ull, 15ull, 12ull, 10ull};
            bool w_pin[4] = {false, false, true, false};
            assert(heap_ring_pick_wait_chunk(4, 0, 12ull << 20, 18ull, w_sz, w_sq, w_pin) == 1);
            assert(heap_ring_pick_wait_chunk(4, 0, 12ull << 20, 14ull, w_sz, w_sq, w_pin) == -1);

            // 45f overflow idle retirement past keep=2 (0f CRIT):
            assert(heap_ring_effective_idle_frames_p19(3, 2, 150ull, true, true, HEAP_MEM_PRESSURE_NONE, 16ull << 20, 16ull << 20) == 45ull);
            assert(heap_ring_effective_idle_frames_p19(3, 2, 150ull, true, false, HEAP_MEM_PRESSURE_NONE, 16ull << 20, 16ull << 20) == 45ull);
            assert(heap_ring_effective_idle_frames_p19(3, 2, 150ull, true, true, HEAP_MEM_PRESSURE_WARN, 16ull << 20, 16ull << 20) == 45ull);
            assert(heap_ring_effective_idle_frames_p19(3, 2, 150ull, true, true, HEAP_MEM_PRESSURE_CRIT, 16ull << 20, 16ull << 20) == 0ull);
            assert(heap_ring_effective_idle_frames_p19(2, 2, 150ull, true, true, HEAP_MEM_PRESSURE_NONE, 24ull << 20, 16ull << 20) == 60ull);
            assert(heap_ring_effective_idle_frames_p19(2, 2, 150ull, true, false, HEAP_MEM_PRESSURE_NONE, 24ull << 20, 16ull << 20) == 45ull);

            // (C) Unified <= 8 GB RAM caps across BOTH GPU-Mem-On and GPU-Mem-Off:
            assert(heap_tight_ram_8gb(7400ull << 20) == true);
            assert(heap_tight_ram_8gb(8192ull << 20) == true);
            assert(heap_tight_ram_8gb(10240ull << 20) == false);
            assert(heap_tight_ram_8gb(0ull) == false);
            assert(heap_tight_ram_8gb_env(7400ull << 20, NULL) == true);
            assert(heap_tight_ram_8gb_env(7400ull << 20, "0") == false);
            assert(heap_tight_ram_8gb_env(12000ull << 20, "1") == true);

            // Unified MADV_PAGEOUT (KEEP, NEVER ZERO) on GPU-Mem-Off <= 8 GB for BOTH ALIAS_BASE and HEAP_BASE:
            const uint64_t AB = 0x100000000ull, AS = 0x100000000ull;
            const uint64_t HB = 0x340000000ull, HS = 0x100000000ull;
            // GPU-Mem-On (placed=true, tight_8gb=true): ALIAS -> KEEP, HEAP -> NONE (GPU device mem untouched!):
            assert(heap_tex_pageout_kind_p19(AB + 0x10000, 1 << 20, AB, AS, HB, HS, true, false, true, true, 0, false) == HEAP_TEX_PAGEOUT_KEEP);
            assert(heap_tex_pageout_kind_p19(HB + 0x10000, 1 << 20, AB, AS, HB, HS, true, false, true, true, 0, false) == HEAP_TEX_PAGEOUT_NONE);
            // GPU-Mem-Off (placed=false, tight_8gb=true): BOTH ALIAS and HEAP -> KEEP (MADV_PAGEOUT into zram!):
            assert(heap_tex_pageout_kind_p19(AB + 0x10000, 1 << 20, AB, AS, HB, HS, false, false, true, true, 0, false) == HEAP_TEX_PAGEOUT_KEEP);
            assert(heap_tex_pageout_kind_p19(HB + 0x10000, 1 << 20, AB, AS, HB, HS, false, false, true, true, 0, false) == HEAP_TEX_PAGEOUT_KEEP);
            // Explicit LARECOMP_TEX_DISCARD=0 disables both; 12 GB GPU-Mem-Off stays NONE:
            assert(heap_tex_pageout_kind_p19(HB + 0x10000, 1 << 20, AB, AS, HB, HS, false, false, true, true, 0, true) == HEAP_TEX_PAGEOUT_NONE);
            assert(heap_tex_pageout_kind_p19(HB + 0x10000, 1 << 20, AB, AS, HB, HS, false, false, false, true, 0, false) == HEAP_TEX_PAGEOUT_NONE);
            assert(heap_tex_pageout_kind_p19(AB + 0x10000, 1 << 20, AB, AS, HB, HS, false, false, false, true, 0, false) == HEAP_TEX_PAGEOUT_NONE);
        }

        // ---- p20 pass: (1) 2.5 s / 75f early area-load trim (<=160 MB live), (2) >385 MB / >570 MB overflow guard
        //                (60f idle / 32-tex / 24 MB / 15f backoff bypassing 90f lockout) + upgraded onTrimMemory relief
        //                (45f -> 260 MB / 1400 pipes), (3) 19.5 MiB 256/48/24/8 wb pool, (4) ADPF EOPNOTSUPP stop ----
        {
            const uint64_t MB20 = 1ull << 20;
            const uint64_t MS20 = 1000000ull;
            const uint64_t b285 = 285ull * MB20;

            // (1) Early area-load trim trigger (>= 2.5 s AND >= 75 frames away from 3D world; skips quick 0.5-1.5 s menus):
            assert(!heap_area_load_trim_due(true, false, false, 100ull, 500ull, 499ull, 5000 * MS20, false));  // in world -> false
            assert(!heap_area_load_trim_due(false, true, false, 100ull, 500ull, 400ull, 5000 * MS20, false));  // on title -> false
            assert(!heap_area_load_trim_due(false, false, true, 100ull, 500ull, 400ull, 5000 * MS20, false));  // in menu -> false
            assert(!heap_area_load_trim_due(false, false, false, 0ull, 500ull, 400ull, 5000 * MS20, false));   // pre-boot -> false
            assert(!heap_area_load_trim_due(false, false, false, 100ull, 445ull, 400ull, 1500 * MS20, false)); // 1.5 s quick menu -> false
            assert(!heap_area_load_trim_due(false, false, false, 100ull, 474ull, 400ull, 2499 * MS20, false)); // < 2.5 s & < 75f -> false
            assert(!heap_area_load_trim_due(false, false, false, 100ull, 474ull, 400ull, 2600 * MS20, false)); // < 75f -> false
            assert(!heap_area_load_trim_due(false, false, false, 100ull, 475ull, 400ull, 2000 * MS20, false)); // < 2.5 s (60fps menu) -> false
            assert(heap_area_load_trim_due(false, false, false, 100ull, 475ull, 400ull, 2500 * MS20, false) == true); // >= 2.5 s & >= 75f -> FIRE!
            assert(!heap_area_load_trim_due(false, false, false, 100ull, 500ull, 400ull, 3000 * MS20, true));  // one-shot -> false once trimmed
            assert(heap_area_load_trim_target_bytes(b285) == 160ull * MB20);
            assert(heap_area_load_trim_target_bytes(128ull * MB20) == 128ull * MB20);
            assert(HEAP_AREA_LOAD_TRIM_IDLE_FRAMES == 30);

            // (2) Overflow guard (> 385 MB live OR > 570 MB VRAM): 60f idle, 32 tex / 24 MB slice, 15f backoff:
            assert(heap_tex_overflow_ceiling_bytes_p20(b285) == 385ull * MB20);
            assert(heap_tex_overflow_active_p20(380ull * MB20, b285, 560ull * MB20, HEAP_MEM_PRESSURE_NONE) == false);
            assert(heap_tex_overflow_active_p20(386ull * MB20, b285, 540ull * MB20, HEAP_MEM_PRESSURE_NONE) == true);
            assert(heap_tex_overflow_active_p20(330ull * MB20, b285, 575ull * MB20, HEAP_MEM_PRESSURE_NONE) == true);
            assert(heap_tex_overflow_active_p20(315ull * MB20, b285, 575ull * MB20, HEAP_MEM_PRESSURE_NONE) == false); // <= 320 MB stop target
            assert(heap_tex_overflow_active_p20(330ull * MB20, b285, 500ull * MB20, HEAP_MEM_PRESSURE_CRIT) == true);

            // Progressive idle floors: normal 150f / soft-emerg 90f / 365-385 MB high-press 90f / >385 MB overflow 60f / OOM 1f:
            assert(heap_tex_min_idle_p20(150ull, false, false, false, false, 12ull) == 150ull);
            assert(heap_tex_min_idle_p20(150ull, false, false, true, false, 12ull) == 90ull);
            assert(heap_tex_min_idle_p20(150ull, false, true, true, false, 12ull) == 90ull);  // 365-385 MB keeps p19 90f smoothness!
            assert(heap_tex_min_idle_p20(150ull, true, true, true, false, 12ull) == 60ull);   // >385 MB / >570 MB uses 60f (safe from 30f thrash!)
            assert(heap_tex_min_idle_p20(150ull, true, true, true, true, 1ull) == 1ull);

            // Progressive slice limits: 16/16 MB high-pressure (365-385 MB), 32/24 MB overflow (>385 MB / >570 MB), 512/uncapped OOM:
            int p20_cnt = 0; uint64_t p20_b = 0;
            heap_tex_evict_slice_limits_p20(false, true, true, false, &p20_cnt, &p20_b);
            assert(p20_cnt == 16 && p20_b == 16ull * MB20);
            heap_tex_evict_slice_limits_p20(true, true, true, false, &p20_cnt, &p20_b);
            assert(p20_cnt == 32 && p20_b == 24ull * MB20);
            heap_tex_evict_slice_limits_p20(true, true, true, true, &p20_cnt, &p20_b);
            assert(p20_cnt == HEAP_TEX_EVICT_EMERGENCY_MAX_COUNT && p20_b == UINT64_MAX);

            // Bounded backoff: 15f under overflow vs 30f under 365-385 MB high-pressure:
            assert(heap_tex_hard_cap_backoff_frames_p20(true, 0u) == 0ull);
            assert(heap_tex_hard_cap_backoff_frames_p20(true, 1u) == 15ull);
            assert(heap_tex_hard_cap_backoff_frames_p20(false, 1u) == 30ull);

            // Overflow bypasses normal-emergency 90f/180f/300f `low_yield_streak` completely AND continues active drains
            // without mid-drain backoff; idle (`!draining`) respects bounded 15f overflow backoff:
            bool p20_ov = false, p20_hc = false, p20_em = false, p20_cont = false;
            assert(heap_tex_budget_should_evict_slice_p20(420ull * MB20, b285, 650ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                          320ull * MB20, 505ull, 500ull, 504ull, 500ull, 4u, 480ull, 0u, false,
                                                          &p20_ov, &p20_hc, &p20_em, &p20_cont) &&
                   p20_ov && p20_hc && p20_em && !p20_cont);
            // Active drain (`draining == true`) continues every frame even with hard_cap_low_yield_streak > 0:
            assert(heap_tex_budget_should_evict_slice_p20(400ull * MB20, b285, 590ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                          320ull * MB20, 506ull, 500ull, 505ull, 0ull, 4u, 505ull, 2u, true,
                                                          &p20_ov, &p20_hc, &p20_em, &p20_cont) &&
                   p20_ov && p20_hc && p20_em && p20_cont);
            // Idle (`!draining`) under overflow respects bounded 15f backoff (blocks at +14f, fires at +15f):
            assert(!heap_tex_budget_should_evict_slice_p20(400ull * MB20, b285, 590ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                           320ull * MB20, 514ull, 500ull, 513ull, 0ull, 4u, 500ull, 1u, false,
                                                           &p20_ov, &p20_hc, &p20_em, &p20_cont));
            assert(heap_tex_budget_should_evict_slice_p20(400ull * MB20, b285, 590ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                          320ull * MB20, 515ull, 500ull, 514ull, 0ull, 4u, 500ull, 1u, false,
                                                          &p20_ov, &p20_hc, &p20_em, &p20_cont) && p20_ov && p20_hc);
            // 365-385 MB high-pressure (with gpu_mem <= 570 MB) stays non-overflow with 30f backoff:
            assert(!heap_tex_budget_should_evict_slice_p20(375ull * MB20, b285, 550ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                           320ull * MB20, 529ull, 500ull, 528ull, 0ull, 0u, 500ull, 1u, false,
                                                           &p20_ov, &p20_hc, &p20_em, &p20_cont));
            assert(heap_tex_budget_should_evict_slice_p20(375ull * MB20, b285, 550ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                          320ull * MB20, 530ull, 500ull, 529ull, 0ull, 0u, 500ull, 1u, false,
                                                          &p20_ov, &p20_hc, &p20_em, &p20_cont) && !p20_ov && p20_hc);
            // Prealloc exposes overflow_cap on >385 MB / >570 MB bursts:
            assert(heap_tex_prealloc_should_evict_p20(386ull * MB20, b285, 575ull * MB20, HEAP_MEM_PRESSURE_NONE,
                                                      2ull * MB20, 600ull, 590ull, 599ull, 4u, 550ull, 0u,
                                                      &p20_ov, &p20_hc, &p20_em) &&
                   p20_ov && p20_hc && p20_em);

            // (2b) Upgraded Android onTrimMemory(level >= 15) relief targets:
            assert(HEAP_TEX_TRIM_MEM_IDLE_FRAMES_P20 == 45);
            assert(HEAP_TEX_TRIM_MEM_SLICE_COUNT_P20 == 32);
            assert(heap_tex_mem_trim_target_bytes_p20(b285) == 260ull * MB20);
            assert(heap_pipe_mem_trim_target_p20(1800, 1) == 1800);
            assert(heap_pipe_mem_trim_target_p20(1800, 2) == 1400);
            assert(heap_pipe_mem_trim_target_p20(1200, 2) == 1200);

            // (4) ADPF permanent unsupported detection (S22 pref_rate_ns=-1 / EOPNOTSUPP=95):
            assert(android_adpf_is_permanently_unsupported(-1LL, 95, 95) == true);
            assert(android_adpf_is_permanently_unsupported(-1LL, 0, 0) == true);
            assert(android_adpf_is_permanently_unsupported(16666667LL, 95, 95) == true);
            assert(android_adpf_is_permanently_unsupported(16666667LL, 95, 22) == false);
            assert(android_adpf_is_permanently_unsupported(16666667LL, 0, 0) == false);
        }

        // ---- p21 pass: (1) Proactive sticky <=8 GB survival caps (MemAvailable < 1050 MB OR onTrimMemory sev>=2,
        //                60 s >= 1450 MB release: 1400 pipes, 850 progs, 32 MB vcache, 255 MB tex / 520 MB VRAM /
        //                290 MB target, 48 MB ring; baseline overflow VRAM 570 -> 540 MB; overflow escalation bypass),
        //                (2) +64 pipeline burst slack & 64/frame burst slice cap, (3) True loading-screen frame guard
        //                (<=120 draws, <=16 passes, >=75 consecutive frames) blocking inventory/pause false-trims,
        //                (4) 60-frame post-world-entry 48 MB (3-chunk) transient ring cap ----
        {
            const uint64_t MB21 = 1ull << 20;
            const uint64_t MS21 = 1000000ull;
            const uint64_t b285 = 285ull * MB21;

            // (1a) Proactive sticky survival latch on MemAvailable < 1050 MB (gameplay) OR onTrimMemory(sev>=2),
            //      released ONLY if MemAvailable >= 1450 MB continuously for 60 s:
            HeapStickySurvivalState st = {0};
            const char *why = NULL;
            // 12 GB+ unaffected even at low MemAvailable or onTrimMemory(sev>=2):
            assert(!heap_sticky_survival_step_p21(&st, false, true, 800ull, true, 500ull, 10u, &why) && !st.active);
            // Pre-gameplay boot (frame <= 300 && !in_world) does NOT latch on MemAvailable alone:
            assert(!heap_sticky_survival_step_p21(&st, true, false, 950ull, false, 200ull, 10u, &why) && !st.active);
            // Gameplay at >= 1050 MB stays normal:
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1050ull, true, 500ull, 20u, &why) && !st.active);
            // Gameplay at 926 MB (< 1050 MB, like p20 09:14:45!) latches sticky survival ONCE:
            assert(heap_sticky_survival_step_p21(&st, true, false, 926ull, true, 500ull, 25u, &why) && st.active);
            assert(why && strcmp(why, "MemAvailable<1050MB") == 0);
            // Subsequent ticks while sticky return false (log-once):
            assert(!heap_sticky_survival_step_p21(&st, true, false, 900ull, true, 510ull, 30u, &why) && st.active);
            // MemAvailable >= 1450 MB starts 60 s hold timer; dipping below 1450 resets timer; >= 60 s releases!
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1500ull, true, 600ull, 100u, &why) && st.active);
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1500ull, true, 700ull, 159u, &why) && st.active);
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1400ull, true, 710ull, 160u, &why) && st.active); // dip resets!
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1450ull, true, 720ull, 200u, &why) && st.active);
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1450ull, true, 800ull, 259u, &why) && st.active);
            assert(!heap_sticky_survival_step_p21(&st, true, false, 1450ull, true, 810ull, 260u, &why) && !st.active); // 60 s -> released!
            // Direct onTrimMemory(sev>=2) latches immediately even at high MemAvailable:
            assert(heap_sticky_survival_step_p21(&st, true, true, 1600ull, false, 100ull, 270u, &why) && st.active);
            assert(why && strcmp(why, "onTrimMemory") == 0);
            assert(!heap_sticky_survival_step_p21(&st, true, true, 1600ull, false, 110ull, 275u, &why) && st.active);

            // (1b) Sticky survival caps: 1400 pipes, 850 progs, 32 MB vcache, 255 MB tex / 335 hp / 355 ov / 520 VRAM / 290 tgt:
            assert(heap_sticky_pipe_keep_p21(1800, true, false) == 1800);
            assert(heap_sticky_pipe_keep_p21(1800, true, true) == 1400);
            assert(heap_sticky_pipe_keep_p21(1200, true, true) == 1200);
            assert(heap_sticky_pipe_keep_p21(1800, false, true) == 1800);
            assert(heap_sticky_prog_keep_p21(1000, true, false) == 1000);
            assert(heap_sticky_prog_keep_p21(1000, true, true) == 850);
            assert(heap_sticky_prog_keep_p21(800, true, true) == 800);
            assert(heap_sticky_vc_budget_bytes_p21(48ull * MB21, true, false) == 48ull * MB21);
            assert(heap_sticky_vc_budget_bytes_p21(48ull * MB21, true, true) == 32ull * MB21);
            assert(heap_sticky_vc_budget_bytes_p21(24ull * MB21, true, true) == 24ull * MB21);

            uint64_t b255 = heap_sticky_tex_budget_bytes_p21(b285, true, true, HEAP_MEM_PRESSURE_NONE);
            assert(b255 == 255ull * MB21);
            assert(heap_tex_hard_ceiling_bytes_p19(b255) == 335ull * MB21);
            assert(heap_tex_overflow_ceiling_bytes_p20(b255) == 355ull * MB21);
            assert(heap_tex_high_pressure_target_bytes_p19(b255) == 290ull * MB21);
            assert(heap_tex_overflow_gpu_mem_bytes_p21(false) == 540ull * MB21); // tightened baseline 570 -> 540 MB!
            assert(heap_tex_overflow_gpu_mem_bytes_p21(true) == 520ull * MB21);  // sticky 520 MB!

            // Baseline >540 MB VRAM triggers overflow even before sticky engages; sticky triggers at >355 MB live OR >520 MB VRAM:
            assert(!heap_tex_overflow_active_p21(360ull * MB21, b285, 535ull * MB21, HEAP_MEM_PRESSURE_NONE, false));
            assert(heap_tex_overflow_active_p21(360ull * MB21, b285, 545ull * MB21, HEAP_MEM_PRESSURE_NONE, false));
            assert(!heap_tex_overflow_active_p21(340ull * MB21, b255, 515ull * MB21, HEAP_MEM_PRESSURE_NONE, true));
            assert(heap_tex_overflow_active_p21(356ull * MB21, b255, 500ull * MB21, HEAP_MEM_PRESSURE_NONE, true));
            assert(heap_tex_overflow_active_p21(300ull * MB21, b255, 525ull * MB21, HEAP_MEM_PRESSURE_NONE, true));
            assert(!heap_tex_overflow_active_p21(285ull * MB21, b255, 525ull * MB21, HEAP_MEM_PRESSURE_NONE, true)); // <= 290 MB target!

            // Escalating from high-pressure (prev_was_overflow=false) into overflow (e.g. 09:16:03 610 MB spike)
            // immediately bypasses high-pressure's stale 30f backoff; staying inside overflow respects 15f backoff:
            bool p21_ov = false, p21_hc = false, p21_em = false, p21_cont = false;
            assert(heap_tex_budget_should_evict_slice_p21(380ull * MB21, b285, 610ull * MB21, HEAP_MEM_PRESSURE_NONE, false,
                                                          233ull * MB21, 507ull, 500ull, 506ull, 0ull, 2u, 500ull, 1u,
                                                          false, false, &p21_ov, &p21_hc, &p21_em, &p21_cont) &&
                   p21_ov && p21_hc && p21_em);
            assert(!heap_tex_budget_should_evict_slice_p21(380ull * MB21, b285, 610ull * MB21, HEAP_MEM_PRESSURE_NONE, false,
                                                           233ull * MB21, 507ull, 500ull, 506ull, 0ull, 2u, 500ull, 1u,
                                                           true, false, &p21_ov, &p21_hc, &p21_em, &p21_cont));
            assert(heap_tex_budget_should_evict_slice_p21(380ull * MB21, b285, 610ull * MB21, HEAP_MEM_PRESSURE_NONE, false,
                                                          233ull * MB21, 515ull, 500ull, 514ull, 0ull, 2u, 500ull, 1u,
                                                          true, false, &p21_ov, &p21_hc, &p21_em, &p21_cont) && p21_ov);
            assert(heap_tex_prealloc_should_evict_p21(350ull * MB21, b255, 525ull * MB21, HEAP_MEM_PRESSURE_NONE, true,
                                                      2ull * MB21, 507ull, 500ull, 506ull, 2u, 500ull, 1u, false,
                                                      &p21_ov, &p21_hc, &p21_em) && p21_ov && p21_hc && p21_em);

            // Periodic Scudo purge runs at < 1050 MB (or while sticky) every 45 s, and every 15 s at < 550 MB:
            assert(!heap_scudo_periodic_purge_due_p21(60000ull, 0ull, 1100ull, false));
            assert(heap_scudo_periodic_purge_due_p21(45000ull, 0ull, 926ull, false));
            assert(heap_scudo_periodic_purge_due_p21(45000ull, 0ull, 1200ull, true));
            assert(heap_scudo_periodic_purge_due_p21(15000ull, 0ull, 500ull, true));

            // (2) +64 pipeline burst slack & 64/frame burst slice cap on <=8 GB (12 GB+ keeps +128 / 32):
            assert(heap_pipe_burst_slack_p21(true) == 64);
            assert(heap_pipe_burst_slack_p21(false) == 128);
            assert(heap_pipe_evict_slice_cap_p21(false, true, 1464, 1400) == 32);  // at boundary -> 32/frame
            assert(heap_pipe_evict_slice_cap_p21(false, true, 1465, 1400) == 64);  // > keep+64 burst -> 64/frame!
            assert(heap_pipe_evict_slice_cap_p21(false, false, 1600, 1400) == 32); // 12 GB+ keeps 32/frame
            assert(heap_pipe_evict_slice_cap_p21(true, true, 1465, 1400) == 0);    // OOM uncapped
            bool pb21 = false, pc21 = false;
            // Sticky keep=1400: 1464 waits for 10 s timer, 1465 fires immediately as burst!
            assert(!heap_pipe_should_evict_slice_p21(1464, 1400, false, true, 100u, 110u, 500ull, 499ull, false, 0, &pb21, &pc21));
            assert(heap_pipe_should_evict_slice_p21(1465, 1400, false, true, 100u, 110u, 500ull, 499ull, false, 0, &pb21, &pc21) && pb21 && !pc21);
            // Same-frame dedup still prevents double-evicting within the same frame; next frame fires immediately:
            assert(!heap_pipe_should_evict_slice_p21(1500, 1400, false, true, 100u, 110u, 500ull, 500ull, false, 0, &pb21, &pc21));
            assert(heap_pipe_should_evict_slice_p21(1500, 1400, false, true, 100u, 110u, 501ull, 500ull, true, 1288, &pb21, &pc21) && pb21 && pc21);

            // (3) True loading-screen frame guard (<=120 draws, <=16 passes, >=75 consecutive frames) stops menu false-trims:
            //     Inventory/pause menu (300d/50p, 578d/180p) rejected; true loading screen (36d/2p) accepted!
            assert(!heap_frame_is_true_loading_p21(false, false, false, 300u, 50u));  // pause menu rejected!
            assert(!heap_frame_is_true_loading_p21(false, false, false, 578u, 180u)); // inventory menu rejected!
            assert(!heap_frame_is_true_loading_p21(false, false, false, 121u, 2u));   // > 120 draws rejected!
            assert(!heap_frame_is_true_loading_p21(false, false, false, 36u, 17u));   // > 16 passes rejected!
            assert(!heap_frame_is_true_loading_p21(true, false, false, 36u, 2u));     // in world rejected!
            assert(heap_frame_is_true_loading_p21(false, false, false, 36u, 2u));     // true loading screen!
            uint32_t lstk = 0;
            for (int f = 0; f < 74; f++) lstk = heap_loading_streak_step_p21(lstk, false, false, false, 36u, 2u);
            assert(lstk == 74u);
            assert(!heap_area_load_trim_due_p21(false, false, false, 100ull, 500ull, 400ull, 3000 * MS21, 36u, 2u, lstk, false));
            lstk = heap_loading_streak_step_p21(lstk, false, false, false, 36u, 2u);
            assert(lstk == 75u);
            assert(heap_area_load_trim_due_p21(false, false, false, 100ull, 500ull, 400ull, 2500 * MS21, 36u, 2u, lstk, false));
            // Single menu-like frame (300 draws, 50 passes) resets streak immediately to 0 and blocks area-load trim!
            lstk = heap_loading_streak_step_p21(lstk, false, false, false, 300u, 50u);
            assert(lstk == 0u);
            assert(!heap_area_load_trim_due_p21(false, false, false, 100ull, 500ull, 400ull, 5000 * MS21, 300u, 50u, lstk, false));

            // (4) 60-frame post-world-entry 48 MB (3-chunk) transient ring cap + sticky & WARN/CRIT:
            bool prev_w = false;
            uint64_t enter_f = 0;
            // Loading (!in_world) -> 3 chunks (48 MB):
            heap_ring_track_world_entry_p21(&prev_w, &enter_f, false, 7000ull);
            assert(enter_f == 0ull);
            assert(heap_ring_max_chunks_p21(true, false, 7000ull, enter_f, false, HEAP_MEM_PRESSURE_NONE, 0L, 16ull * MB21) == 3);
            // Transition !in_world -> in_world at frame 7013 latches world_enter_frame = 7013:
            heap_ring_track_world_entry_p21(&prev_w, &enter_f, true, 7013ull);
            assert(enter_f == 7013ull);
            // Frames 7013..7072 (< 60 frames after world entry) keep strict 3-chunk (48 MB) cap!
            assert(heap_ring_max_chunks_p21(true, true, 7013ull, enter_f, false, HEAP_MEM_PRESSURE_NONE, 0L, 16ull * MB21) == 3);
            assert(heap_ring_max_chunks_p21(true, true, 7072ull, enter_f, false, HEAP_MEM_PRESSURE_NONE, 0L, 16ull * MB21) == 3);
            // Frame 7073 (>= 60 frames after entry): steady non-sticky non-WARN allows 4, while sticky or WARN/CRIT stays locked at 3!
            assert(heap_ring_max_chunks_p21(true, true, 7073ull, enter_f, false, HEAP_MEM_PRESSURE_NONE, 0L, 16ull * MB21) == 4);
            assert(heap_ring_max_chunks_p21(true, true, 7073ull, enter_f, true, HEAP_MEM_PRESSURE_NONE, 0L, 16ull * MB21) == 3);
            assert(heap_ring_max_chunks_p21(true, true, 7073ull, enter_f, false, HEAP_MEM_PRESSURE_WARN, 0L, 16ull * MB21) == 3);
            assert(heap_ring_max_chunks_p21(true, true, 7073ull, enter_f, false, HEAP_MEM_PRESSURE_CRIT, 0L, 16ull * MB21) == 3);
            assert(heap_ring_max_chunks_p21(false, true, 7013ull, enter_f, true, HEAP_MEM_PRESSURE_CRIT, 0L, 64ull * MB21) == 0);
        }

        // ---- p22 pass: (1) Lower normal-map full-res ceiling 512 -> 128 px on <=8 GB tight RAM (12 GB+ keeps 512,
        //                LARECOMP_HALF_TEX_NRM_MAX_DIM override; 256/512 normal maps with mip chains halve 75% VRAM while
        //                <=128 px normals, non-mipmapped, UI/font, and RTs stay full-res),
        //                (2) Clean romfs.bin OS page-cache drop every >=32 MB / >=2 s and on area-load/post-load/sticky
        //                (LARECOMP_ROMFS_DROP_CACHE=0 opt-out),
        //                (3) Tightened sticky <=8 GB survival caps: 1150 pipes (+64 burst slack), 700 progs, 24 MB vcache,
        //                220 MB tex (300 hp / 320 live or 460 MB VRAM overflow / 250 target, p20 60f/32-tex/24MB/15f),
        //                and 30f stale RT trim while sticky ----
        {
            const uint64_t MB22 = 1ull << 20;
            const uint64_t S22 = 1000000000ull;
            const uint64_t b285 = 285ull * MB22;

            // (1) Normal-map full-res ceiling: 128 px on <=8 GB, 512 px on 12 GB+, LARECOMP_HALF_TEX_NRM_MAX_DIM override:
            assert(heap_half_tex_normal_max_dim_p22(true, NULL) == 128u);
            assert(heap_half_tex_normal_max_dim_p22(true, "") == 128u);
            assert(heap_half_tex_normal_max_dim_p22(true, "abc") == 128u);
            assert(heap_half_tex_normal_max_dim_p22(false, NULL) == 512u);
            assert(heap_half_tex_normal_max_dim_p22(false, "") == 512u);
            assert(heap_half_tex_normal_max_dim_p22(true, "512") == 512u);
            assert(heap_half_tex_normal_max_dim_p22(true, "256") == 256u);
            assert(heap_half_tex_normal_max_dim_p22(true, "0") == 0u);
            assert(heap_half_tex_normal_max_dim_p22(true, "99999") == 16384u);

            // On <=8 GB (nrm_max=128): 256x256 and 512x512 BC5/BC4 mipmapped normal maps halve cleanly (75% VRAM cut);
            // 128x128 normal maps, non-mipmapped (levels=1), render targets (rs_group=1), and uncompressed UI stay full!
            uint32_t nrm_8gb = heap_half_tex_normal_max_dim_p22(true, NULL);
            uint32_t nrm_12gb = heap_half_tex_normal_max_dim_p22(false, NULL);
            assert(heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 6u, 6u, 256u, 256u));   // 256 BC5_SNORM halved!
            assert(heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Bu, true, false, 0u, 0u, true, 1u, 8u, 8u, 512u, 512u));   // 512 BC5_UNORM halved!
            assert(heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x49u, true, false, 0u, 0u, true, 1u, 8u, 8u, 512u, 512u));   // 512 BC4_UNORM halved!
            assert(!heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 6u, 6u, 128u, 128u));  // <=128 normal kept full!
            assert(!heap_tex_should_half_skip_p22(true, 128u, nrm_8gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 6u, 6u, 128u, 128u));  // <=128 normal kept full even if min_dim=128!
            assert(!heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 1u, 1u, 512u, 512u));  // non-mipmapped untouched!
            assert(!heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Cu, false, false, 0u, 0u, true, 1u, 6u, 6u, 512u, 512u)); // uncompressed UI/font untouched!
            assert(!heap_tex_should_half_skip_p22(true, 256u, nrm_8gb, 0x4Cu, true, false, 1u, 0u, true, 1u, 6u, 6u, 512u, 512u));  // render target untouched!
            // On 12 GB+ (nrm_max=512): 256/512 normal maps still stay full, 1024 halves:
            assert(!heap_tex_should_half_skip_p22(true, 256u, nrm_12gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 8u, 8u, 512u, 512u));
            assert(heap_tex_should_half_skip_p22(true, 256u, nrm_12gb, 0x4Cu, true, false, 0u, 0u, true, 1u, 9u, 9u, 1024u, 1024u));

            // (2) Clean romfs.bin OS page-cache drop cadence (>= 32 MB cumulative reads & >= 2 s rate limit; force on load/sticky):
            assert(heap_romfs_drop_cache_env_on_p22(true, NULL));
            assert(!heap_romfs_drop_cache_env_on_p22(false, NULL));
            assert(!heap_romfs_drop_cache_env_on_p22(true, "0"));
            assert(heap_romfs_drop_cache_env_on_p22(false, "1"));
            assert(!heap_romfs_drop_due_p22(false, 64ull * MB22, 10ull * S22, 0ull, false));
            assert(!heap_romfs_drop_due_p22(false, 0ull, 10ull * S22, 0ull, true));
            assert(!heap_romfs_drop_due_p22(true, 31ull * MB22, 10ull * S22, 0ull, false));              // < 32 MB -> wait
            assert(heap_romfs_drop_due_p22(true, 32ull * MB22, 10ull * S22, 0ull, false));               // >= 32 MB first drop -> fire!
            assert(!heap_romfs_drop_due_p22(true, 40ull * MB22, 11ull * S22 + 999999999ull, 10ull * S22, false)); // < 2 s gap -> rate-limited!
            assert(heap_romfs_drop_due_p22(true, 32ull * MB22, 12ull * S22, 10ull * S22, false));        // >= 2 s gap -> fire!
            assert(heap_romfs_drop_due_p22(true, 0ull, 10ull * S22 + 500000000ull, 10ull * S22, true));  // area-load/post-load/sticky force -> immediate!

            // (3) Tightened sticky <=8 GB survival caps: 1150 pipes (+64 burst), 700 progs, 24 MB vcache,
            //     220 MB tex (300 hp / 320 live or 460 MB VRAM overflow / 250 target), and 30f stale RT trim:
            assert(heap_sticky_pipe_keep_p22(1800, true, false) == 1800);
            assert(heap_sticky_pipe_keep_p22(1800, true, true) == 1150);
            assert(heap_sticky_pipe_keep_p22(1000, true, true) == 1000);
            assert(heap_sticky_pipe_keep_p22(1800, false, true) == 1800);
            assert(heap_pipe_mem_trim_target_p22(1800, 2, true) == 1150);
            assert(heap_pipe_mem_trim_target_p22(1800, 2, false) == 1400);
            bool pb22 = false, pc22 = false;
            // Sticky keep=1150 with +64 burst slack: 1214 waits for 10 s timer, 1215 fires immediately at 64/frame!
            assert(!heap_pipe_should_evict_slice_p21(1214, 1150, false, true, 100u, 110u, 500ull, 499ull, false, 0, &pb22, &pc22));
            assert(heap_pipe_should_evict_slice_p21(1215, 1150, false, true, 100u, 110u, 500ull, 499ull, false, 0, &pb22, &pc22) && pb22);
            assert(heap_pipe_evict_slice_cap_p21(false, true, 1215, 1150) == 64);

            assert(heap_sticky_prog_keep_p22(1000, true, false) == 1000);
            assert(heap_sticky_prog_keep_p22(1000, true, true) == 700);
            assert(heap_sticky_prog_keep_p22(650, true, true) == 650);
            assert(heap_sticky_vc_budget_bytes_p22(48ull * MB22, true, false) == 48ull * MB22);
            assert(heap_sticky_vc_budget_bytes_p22(48ull * MB22, true, true) == 24ull * MB22);
            assert(heap_sticky_vc_budget_bytes_p22(16ull * MB22, true, true) == 16ull * MB22);

            uint64_t b220 = heap_sticky_tex_budget_bytes_p22(b285, true, true, HEAP_MEM_PRESSURE_NONE);
            assert(b220 == 220ull * MB22);
            assert(heap_tex_hard_ceiling_bytes_p19(b220) == 300ull * MB22);
            assert(heap_tex_overflow_ceiling_bytes_p20(b220) == 320ull * MB22);
            assert(heap_tex_high_pressure_target_bytes_p22(b220, true) == 250ull * MB22);
            assert(heap_tex_high_pressure_target_bytes_p22(b285, false) == 320ull * MB22);
            assert(heap_tex_overflow_gpu_mem_bytes_p22(false) == 540ull * MB22);
            assert(heap_tex_overflow_gpu_mem_bytes_p22(true) == 460ull * MB22);

            // Sticky triggers high-pressure >300 MB and overflow >320 MB live OR >460 MB VRAM (stopping at 250 MB):
            assert(!heap_tex_high_pressure_active_p22(300ull * MB22, b220, 455ull * MB22, HEAP_MEM_PRESSURE_NONE, true));
            assert(heap_tex_high_pressure_active_p22(301ull * MB22, b220, 455ull * MB22, HEAP_MEM_PRESSURE_NONE, true));
            assert(!heap_tex_overflow_active_p22(320ull * MB22, b220, 460ull * MB22, HEAP_MEM_PRESSURE_NONE, true));
            assert(heap_tex_overflow_active_p22(321ull * MB22, b220, 440ull * MB22, HEAP_MEM_PRESSURE_NONE, true));
            assert(heap_tex_overflow_active_p22(251ull * MB22, b220, 461ull * MB22, HEAP_MEM_PRESSURE_NONE, true));
            assert(!heap_tex_overflow_active_p22(250ull * MB22, b220, 470ull * MB22, HEAP_MEM_PRESSURE_NONE, true)); // <= 250 MB stop target!

            // Preserves p20's smooth 60f overflow idle / 32-tex / 24 MB slice / 15f backoff + p21 escalation bypass:
            bool p22_ov = false, p22_hc = false, p22_em = false, p22_cont = false;
            assert(heap_tex_min_idle_p20(150ull, true, true, true, false, 60ull) == 60ull);
            int p22_cnt = 0; uint64_t p22_bytes = 0;
            heap_tex_evict_slice_limits_p20(true, true, true, false, &p22_cnt, &p22_bytes);
            assert(p22_cnt == 32 && p22_bytes == 24ull * MB22);
            assert(heap_tex_budget_should_evict_slice_p22(325ull * MB22, b220, 470ull * MB22, HEAP_MEM_PRESSURE_NONE, true,
                                                          180ull * MB22, 507ull, 500ull, 506ull, 0ull, 2u, 500ull, 1u,
                                                          false, false, &p22_ov, &p22_hc, &p22_em, &p22_cont) &&
                   p22_ov && p22_hc && p22_em);
            assert(!heap_tex_budget_should_evict_slice_p22(325ull * MB22, b220, 470ull * MB22, HEAP_MEM_PRESSURE_NONE, true,
                                                           180ull * MB22, 514ull, 500ull, 513ull, 0ull, 2u, 500ull, 1u,
                                                           true, false, &p22_ov, &p22_hc, &p22_em, &p22_cont));
            assert(heap_tex_budget_should_evict_slice_p22(325ull * MB22, b220, 470ull * MB22, HEAP_MEM_PRESSURE_NONE, true,
                                                          180ull * MB22, 515ull, 500ull, 514ull, 0ull, 2u, 500ull, 1u,
                                                          true, false, &p22_ov, &p22_hc, &p22_em, &p22_cont) && p22_ov);
            assert(heap_tex_prealloc_should_evict_p22(319ull * MB22, b220, 465ull * MB22, HEAP_MEM_PRESSURE_NONE, true,
                                                      2ull * MB22, 507ull, 500ull, 506ull, 2u, 500ull, 1u, false,
                                                      &p22_ov, &p22_hc, &p22_em) && p22_ov && p22_hc && p22_em);

            // Stale RT trim drops from 60f -> 30f while sticky on <=8 GB (12 GB+ stays 0; env override wins):
            assert(heap_stale_rt_idle_frames_p22(true, false, NULL) == 60ull);
            assert(heap_stale_rt_idle_frames_p22(true, true, NULL) == 30ull);
            assert(heap_stale_rt_idle_frames_p22(false, true, NULL) == 0ull);
            assert(heap_stale_rt_idle_frames_p22(true, true, "90") == 90ull);
            assert(heap_stale_rt_idle_frames_p22(true, true, "0") == 0ull);
        }

        // ---- p23 pass: (1) Sticky <=8 GB vcache raised 24 MB -> 40 MB (stops Lookout Landing 681 MB/2s ring thrash,
        //                baseline stays 48 MB), (2) 1 MB VMA blocks & 256 KB dedicated non-RT texture threshold on <=8 GB,
        //                (3) Sticky prog_evict burst (3 s / 64 max / 45 s min age when live > keep+32; Scudo purge >=16),
        //                (4) Wall-clock ~2.0 s FPS-scaled overflow texture idle floor clamped to [24, 60] ----
        {
            const uint64_t MB23 = 1ull << 20;

            // (1) Sticky <=8 GB vcache budget raised 24 MB -> 40 MB (baseline 48 MB preserved before sticky):
            assert(HEAP_STICKY_VC_BUDGET_MB_P23 == 40);
            assert(heap_sticky_vc_budget_bytes_p23(48ull * MB23, true, false) == 48ull * MB23);
            assert(heap_sticky_vc_budget_bytes_p23(48ull * MB23, true, true) == 40ull * MB23);
            assert(heap_sticky_vc_budget_bytes_p23(32ull * MB23, true, true) == 32ull * MB23);
            assert(heap_sticky_vc_budget_bytes_p23(48ull * MB23, false, true) == 48ull * MB23);
            assert(heap_sticky_vc_budget_bytes_p23(0ull, true, true) == 0ull);

            // (2) 1 MB VMA block size on <=8 GB tight RAM (overridable via LARECOMP_VMA_BLOCK_MB) &
            //     256 KB (262144 B) dedicated non-RT texture threshold on <=8 GB:
            assert(HEAP_VMA_BLOCK_TIGHT_8GB_MB_P23 == 1);
            assert(heap_vma_block_size_bytes(false, true, 0L) == (1ull * MB23));
            assert(heap_vma_block_size_bytes(true, true, 0L) == (1ull * MB23));
            assert(heap_vma_block_size_bytes(true, false, 0L) == (2ull * MB23));
            assert(heap_vma_block_size_bytes(false, false, 0L) == 0ull);
            assert(heap_vma_block_size_bytes(false, true, 1L) == (1ull * MB23));
            assert(heap_vma_block_size_bytes(false, true, 2L) == (2ull * MB23));
            assert(heap_vma_block_size_bytes(false, true, 4L) == (4ull * MB23));
            assert(HEAP_TEX_DEDICATED_MIN_BYTES == 262144);
            assert(heap_tex_dedicated_alloc_ex(false, true, false, 262144ull) == true);
            assert(heap_tex_dedicated_alloc_ex(false, true, false, 262143ull) == false);
            assert(heap_tex_dedicated_alloc_ex(false, true, true, 4ull * MB23) == true);
            assert(heap_tex_dedicated_alloc_ex(false, true, true, 1ull * MB23) == false);
            assert(heap_tex_dedicated_alloc_ex(false, false, false, 1ull * MB23) == false);

            // (3) Sticky prog_evict policy: 3 s / 64 max / 45 s min age when tight && sticky && live > keep + 32;
            //     gentle 10 s (5 s WARN/CRIT) / 32 max outside sticky burst; Scudo purge threshold >= 16:
            uint32_t pe_int = 0u, pe_age = 0u;
            int pe_max = 0;
            assert(heap_prog_evict_policy_p23(733, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &pe_int, &pe_max, &pe_age) == true);
            assert(pe_int == 3u && pe_max == 64 && pe_age == 45u);
            assert(heap_prog_evict_policy_p23(921, 700, true, true, HEAP_MEM_PRESSURE_WARN,
                                              &pe_int, &pe_max, &pe_age) == true);
            assert(pe_int == 3u && pe_max == 64 && pe_age == 45u);
            // Boundary live == keep + 32 stays on gentle 10 s / 32 pruning:
            assert(heap_prog_evict_policy_p23(732, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &pe_int, &pe_max, &pe_age) == false);
            assert(pe_int == 10u && pe_max == 32 && pe_age == 120u);
            // Non-sticky or 12 GB+ stays gentle (5 s on WARN/CRIT, 10 s normal, 32 max):
            assert(heap_prog_evict_policy_p23(850, 700, true, false, HEAP_MEM_PRESSURE_NONE,
                                              &pe_int, &pe_max, &pe_age) == false);
            assert(pe_int == 10u && pe_max == 32 && pe_age == 60u);
            assert(heap_prog_evict_policy_p23(850, 700, false, true, HEAP_MEM_PRESSURE_WARN,
                                              &pe_int, &pe_max, &pe_age) == false);
            assert(pe_int == 5u && pe_max == 32 && pe_age == 60u);
            assert(HEAP_PROG_PURGE_SCUDO_MIN_FREED_P23 == 16);

            // (4) Wall-clock ~2.0 s FPS-scaled overflow texture idle floor clamped to [24, 60]:
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 0u) == 60ull);    // unmeasured -> 60f
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 300u) == 60ull);  // 30.0 fps -> 60f
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 220u) == 60ull);  // 22.0 fps -> 60f
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 210u) == 50ull);  // 21.0 fps smooth ramp -> 50f
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 200u) == 40ull);  // 20.0 fps -> 40f (2.0 s)
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 150u) == 30ull);  // 15.0 fps -> 30f (2.0 s)
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 120u) == 24ull);  // 12.0 fps -> 24f (2.0 s)
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 100u) == 24ull);  // 10.0 fps -> clamped 24f!
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 60u) == 24ull);   // 6.0 fps -> clamped 24f!
            assert(heap_tex_min_idle_p23(150ull, true, true, true, false, 12ull, 10u) == 24ull);   // 1.0 fps -> never < 24f!
            // Non-overflow tiers & hard OOM preserved verbatim:
            assert(heap_tex_min_idle_p23(150ull, false, true, true, false, 12ull, 60u) == 90ull);  // high-pressure stays 90f
            assert(heap_tex_min_idle_p23(150ull, false, false, true, false, 12ull, 60u) == 90ull); // emergency stays 90f
            assert(heap_tex_min_idle_p23(150ull, false, false, false, false, 12ull, 60u) == 150ull);
            assert(heap_tex_min_idle_p23(150ull, true, true, true, true, 12ull, 300u) == 12ull);   // hard_oom -> oom_min_idle
            assert(heap_tex_min_idle_p23(20ull, true, true, true, false, 12ull, 300u) == 20ull);   // capped to normal_idle
        }

        // ---- p24 pass: (1) Sticky <=8 GB vcache raised 40 MB -> 48 MB (stops Castle Ruins 468-540 MB/2s ring spill),
        //                (2) pipe_evict 30-frame low-yield backoff when non-OOM burst frees < 8 pipelines,
        //                (3) Sticky prog_evict min idle age raised 45 s -> 60 s (keeping 3 s / 64 max free),
        //                (4) Prime shed delayed to >= 42.0 C / thermal >= 4 with <= 40.5 C / thermal <= 3 restore,
        //                (5) vk_pipelines.bin autosave deferred during sticky+in_world yet allowed on !in_world or bg/exit ----
        {
            const uint64_t MB24 = 1ull << 20;

            // (1) Sticky <=8 GB vcache budget raised 40 MB -> 48 MB:
            assert(HEAP_STICKY_VC_BUDGET_MB_P24 == 48);
            assert(heap_sticky_vc_budget_bytes_p24(48ull * MB24, true, false) == 48ull * MB24);
            assert(heap_sticky_vc_budget_bytes_p24(48ull * MB24, true, true) == 48ull * MB24);
            assert(heap_sticky_vc_budget_bytes_p24(64ull * MB24, true, true) == 48ull * MB24);
            assert(heap_sticky_vc_budget_bytes_p24(32ull * MB24, true, true) == 32ull * MB24);
            assert(heap_sticky_vc_budget_bytes_p24(64ull * MB24, false, true) == 64ull * MB24);
            assert(heap_sticky_vc_budget_bytes_p24(0ull, true, true) == 0ull);

            // (2) pipe_evict 30-frame low-yield backoff when non-OOM burst finishes with < 8 pipelines freed:
            assert(HEAP_PIPE_BURST_LOW_YIELD_MIN_FREED_P24 == 8);
            assert(HEAP_PIPE_BURST_LOW_YIELD_BACKOFF_FRAMES_P24 == 30);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, true, 0) == 30ull);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, true, 1) == 30ull);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, true, 7) == 30ull);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, true, 8) == 0ull);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, true, 64) == 0ull);
            assert(heap_pipe_burst_low_yield_backoff_p24(false, false, 2) == 0ull);  // non-burst -> no burst backoff
            assert(heap_pipe_burst_low_yield_backoff_p24(true, true, 1) == 0ull);   // OOM -> never backed off

            bool p24_b = false, p24_c = false;
            // After low-yield burst at frame 1000, backoff until 1030 blocks frames 1001..1029, allows frame 1030:
            assert(!heap_pipe_should_evict_slice_p24(1220, 1150, false, true, 50u, 60u, 1001ull, 1000ull, 1030ull,
                                                     false, 1058, &p24_b, &p24_c) && p24_b && !p24_c);
            assert(!heap_pipe_should_evict_slice_p24(1220, 1150, false, true, 50u, 60u, 1029ull, 1000ull, 1030ull,
                                                     false, 1058, &p24_b, &p24_c) && p24_b && !p24_c);
            assert(heap_pipe_should_evict_slice_p24(1220, 1150, false, true, 51u, 60u, 1030ull, 1000ull, 1030ull,
                                                    false, 1058, &p24_b, &p24_c) && p24_b && !p24_c);
            // Active multi-frame drain (draining=true) and OOM always bypass burst backoff:
            assert(heap_pipe_should_evict_slice_p24(1220, 1150, false, true, 50u, 60u, 1001ull, 1000ull, 1030ull,
                                                    true, 1058, &p24_b, &p24_c) && p24_c);
            assert(heap_pipe_should_evict_slice_p24(1220, 1150, true, true, 50u, 60u, 1001ull, 1000ull, 1030ull,
                                                    false, 1058, &p24_b, &p24_c));

            // (3) Sticky burst prog_evict policy: 3 s cadence / 64 max free / 60 s min idle age (up from 45 s):
            assert(HEAP_PROG_STICKY_BURST_MIN_AGE_S_P24 == 60u);
            uint32_t p24_int = 0u, p24_age = 0u;
            int p24_max = 0;
            assert(heap_prog_evict_policy_p24(733, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &p24_int, &p24_max, &p24_age) == true);
            assert(p24_int == 3u && p24_max == 64 && p24_age == 60u);
            assert(heap_prog_evict_policy_p24(921, 700, true, true, HEAP_MEM_PRESSURE_WARN,
                                              &p24_int, &p24_max, &p24_age) == true);
            assert(p24_int == 3u && p24_max == 64 && p24_age == 60u);
            assert(heap_prog_evict_policy_p24(732, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &p24_int, &p24_max, &p24_age) == false);
            assert(p24_int == 10u && p24_max == 32 && p24_age == 120u);

            // (4) Prime shed policy aligned with compiler throttle (>= 42.0 C || thermal >= 4, restore <= 40.5 C && thermal <= 3):
            assert(ECO_CPU_SHED_PRIME_TEMP_MC == 42000);
            assert(ECO_CPU_SHED_PRIME_COOL_MC == 40500);
            assert(ECO_CPU_SHED_PRIME_STATUS == 4);
            bool p24_shed = false;
            assert(eco_cpu_shed_prime_step(40100, 3, &p24_shed) == false && !p24_shed);
            assert(eco_cpu_shed_prime_step(41900, 3, &p24_shed) == false && !p24_shed);
            assert(eco_cpu_shed_prime_step(42000, 3, &p24_shed) == true && p24_shed);
            assert(eco_cpu_shed_prime_step(40600, 3, &p24_shed) == true && p24_shed);
            assert(eco_cpu_shed_prime_step(40500, 3, &p24_shed) == false && !p24_shed);
            assert(eco_cpu_shed_prime_step(39500, 4, &p24_shed) == true && p24_shed);
            assert(eco_cpu_shed_prime_step(40500, 4, &p24_shed) == true && p24_shed);
            assert(eco_cpu_shed_prime_step(40500, 3, &p24_shed) == false && !p24_shed);

            // (5) pcache autosave deferral during sticky+in_world gameplay (always allowed on !in_world or bg/exit):
            assert(heap_pcache_autosave_allow_p24(true, true, true, false) == false);   // sticky + in_world -> deferred!
            assert(heap_pcache_autosave_allow_p24(true, true, false, false) == true);   // loading/menu (!in_world) -> allowed
            assert(heap_pcache_autosave_allow_p24(true, true, true, true) == true);     // background/exit -> allowed
            assert(heap_pcache_autosave_allow_p24(true, true, false, true) == true);    // background/exit + !in_world -> allowed
            assert(heap_pcache_autosave_allow_p24(true, false, true, false) == true);   // non-sticky gameplay -> allowed
            assert(heap_pcache_autosave_allow_p24(false, true, true, false) == true);   // 12 GB+ -> allowed
        }

        // ---- p25 pass: (1) Quarter-size (skip=2) ONLY >= 1024 px compressed 2D world diffuse textures on <= 8 GB
        //                (levels >= 3, tw >= 256 && th >= 256, !normal/terrain; LARECOMP_HALF_TEX_BIG_MIN_DIM override),
        //                (2) Two-tier sticky prog_evict() min age (60 s for 733..800, 45 s for > 800, 3 s / 64 max),
        //                (3) pipe_probe default frame budget raised 3 ms -> 5 ms (5000 us, LARECOMP_PIPE_PROBE_US) ----
        {
            // (1) LARECOMP_HALF_TEX_BIG_MIN_DIM parser: 1024 on <= 8 GB, 0 on 12 GB+, 0 disables, clamped 256..16384:
            assert(HEAP_HALF_TEX_BIG_MIN_DIM_TIGHT_P25 == 1024);
            assert(HEAP_HALF_TEX_BIG_MIN_SIDE_P25 == 256);
            assert(heap_half_tex_big_min_dim_p25(true, NULL) == 1024u);
            assert(heap_half_tex_big_min_dim_p25(true, "") == 1024u);
            assert(heap_half_tex_big_min_dim_p25(true, "abc") == 1024u);
            assert(heap_half_tex_big_min_dim_p25(false, NULL) == 0u);
            assert(heap_half_tex_big_min_dim_p25(true, "0") == 0u);
            assert(heap_half_tex_big_min_dim_p25(true, "-1") == 0u);
            assert(heap_half_tex_big_min_dim_p25(true, "2048") == 2048u);
            assert(heap_half_tex_big_min_dim_p25(true, "128") == 256u);     // floor clamp 256
            assert(heap_half_tex_big_min_dim_p25(true, "99999") == 16384u); // ceiling clamp 16384
            assert(heap_half_tex_big_min_dim_p25(false, "1024") == 1024u);

            // skip=2 on >= 1024 px compressed 2D diffuse (BC1 0x46, BC3 0x48, BC7 0x4E, ASTC 0x8E) with levels>=3 & w,h>=256:
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x46, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 2u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 2u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x48, true, false, 0, 0, true, 1, 10, 10, 1024, 512) == 2u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x8E, true, false, 0, 0, true, 1, 3, 3, 1024, 256) == 2u);

            // skip=1 on 512 px / 256 px diffuse textures:
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 9, 9, 512, 512) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x46, true, false, 0, 0, true, 1, 8, 8, 256, 256) == 1u);

            // skip=1 on >= 1024 px normal maps (BC5 0x4B/0x4C) & terrain/height formats (5120x5120 BC4 0x49!):
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4B, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x49, true, false, 0, 0, true, 1, 6, 6, 5120, 5120) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4A, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 7, 7, 128, 128) == 0u);

            // skip=1 when levels == 2, layout_levels == 2, narrow side < 256 (1024x128), big_min_dim == 0, or 12 GB+ (!tight_ram_8gb):
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 2, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 10, 2, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 10, 10, 1024, 128) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 10, 10, 128, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 0, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, false, 256, 512, 1024, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 2048, 0x4E, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 2048, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 2u);

            // skip=0 when ineligible (half off, uncompressed, depth, RT/RS_SCENE, linear, non-2D, MSAA, non-mipmapped UI):
            assert(heap_tex_half_skip_levels_p25(false, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x25, false, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, true, 0, 0, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 1, 0, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 8, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0x10, true, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, false, 1, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 4, 11, 11, 2048, 2048) == 0u);
            assert(heap_tex_half_skip_levels_p25(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 1, 1, 2048, 2048) == 0u);

            // (2) Two-tier sticky prog_evict(): 60 s for 733..800 (keep+32 < live <= keep+100), 45 s for > 800 (> keep+100):
            assert(HEAP_PROG_STICKY_HIGH_BURST_SLACK_P25 == 100);
            assert(HEAP_PROG_STICKY_HIGH_MIN_AGE_S_P25 == 45u);
            uint32_t p25_int = 0u, p25_age = 0u;
            int p25_max = 0;
            // Below sticky burst (<= 732): gentle normal cadence:
            assert(heap_prog_evict_policy_p25(732, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &p25_int, &p25_max, &p25_age) == false);
            assert(p25_int == 10u && p25_max == 32 && p25_age == 120u);
            // Moderate sticky burst (733..800): 3 s / 64 max / 60 s min age:
            assert(heap_prog_evict_policy_p25(733, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &p25_int, &p25_max, &p25_age) == true);
            assert(p25_int == 3u && p25_max == 64 && p25_age == 60u);
            assert(heap_prog_evict_policy_p25(800, 700, true, true, HEAP_MEM_PRESSURE_WARN,
                                              &p25_int, &p25_max, &p25_age) == true);
            assert(p25_int == 3u && p25_max == 64 && p25_age == 60u);
            // High sticky drift (> 800, e.g. 801 / 843 / 902): 3 s / 64 max / 45 s min age (never < 45 s):
            assert(heap_prog_evict_policy_p25(801, 700, true, true, HEAP_MEM_PRESSURE_NONE,
                                              &p25_int, &p25_max, &p25_age) == true);
            assert(p25_int == 3u && p25_max == 64 && p25_age == 45u);
            assert(heap_prog_evict_policy_p25(902, 700, true, true, HEAP_MEM_PRESSURE_CRIT,
                                              &p25_int, &p25_max, &p25_age) == true);
            assert(p25_int == 3u && p25_max == 64 && p25_age == 45u);
            // Non-sticky or 12 GB+ stays on gentle path:
            assert(heap_prog_evict_policy_p25(902, 700, true, false, HEAP_MEM_PRESSURE_NONE,
                                              &p25_int, &p25_max, &p25_age) == false);
            assert(p25_int == 10u && p25_max == 32 && p25_age == 60u);
            assert(heap_prog_evict_policy_p25(902, 700, false, true, HEAP_MEM_PRESSURE_WARN,
                                              &p25_int, &p25_max, &p25_age) == false);
            assert(p25_int == 5u && p25_max == 32 && p25_age == 60u);

            // (3) pipe_probe default frame budget raised 3000 -> 5000 us (LARECOMP_PIPE_PROBE_US overrides):
            assert(HEAP_PIPE_PROBE_BUDGET_US_DEFAULT_P25 == 5000u);
            assert(heap_pipe_probe_budget_us_p25(NULL) == 5000ull);
            assert(heap_pipe_probe_budget_us_p25("") == 5000ull);
            assert(heap_pipe_probe_budget_us_p25("0") == 5000ull);
            assert(heap_pipe_probe_budget_us_p25("-100") == 5000ull);
            assert(heap_pipe_probe_budget_us_p25("3000") == 3000ull);
            assert(heap_pipe_probe_budget_us_p25("8000") == 8000ull);
        }

        // ---- p26 pass: (1) Deeper area-load trim on <=8 GB (96 MB tex target, 400 pipes >=5 s, 250 progs >=10 s),
        //                (2) 8 MB transient ring chunks on <=8 GB (16 MB keep=2 steady, 24 MB 3-chunk burst cap),
        //                (3) Sticky <=8 GB caps lowered to 850 pipes / 550 progs + 5 s severe burst pipe age floor (> keep+128),
        //                (4) skip=2 extended to >=1024 px BC5 0x4B/0x4C normal maps while strictly protecting BC4 0x49/0x4A
        //                    terrain heightmaps & <=512 px normals at skip<=1,
        //                (5) Uncapped CPU clock-cap drop logging (24 initial + 5 s rate-limited <2000 MHz / >=200 MHz) ----
        {
            const uint64_t MB26 = 1ull << 20;
            const uint64_t S26 = 1000000000ull;

            // (1) Area-load trim: 96 MB texture target + 400 pipes (>=5 s) / 250 progs (>=10 s) on <=8 GB:
            assert(HEAP_AREA_LOAD_TRIM_TARGET_TIGHT_8GB_MB_P26 == 96);
            assert(HEAP_AREA_LOAD_PIPE_KEEP_P26 == 400);
            assert(HEAP_AREA_LOAD_PIPE_MIN_AGE_S_P26 == 5u);
            assert(HEAP_AREA_LOAD_PROG_KEEP_P26 == 250);
            assert(HEAP_AREA_LOAD_PROG_MIN_AGE_S_P26 == 10u);
            assert(heap_area_load_trim_target_bytes_p26(285ull * MB26, true) == 96ull * MB26);
            assert(heap_area_load_trim_target_bytes_p26(220ull * MB26, true) == 96ull * MB26);
            assert(heap_area_load_trim_target_bytes_p26(80ull * MB26, true) == 80ull * MB26);  // capped to budget if lower
            assert(heap_area_load_trim_target_bytes_p26(0ull, true) == 96ull * MB26);
            assert(heap_area_load_trim_target_bytes_p26(285ull * MB26, false) == 160ull * MB26); // 12 GB+ stays 160 MB
            assert(heap_area_load_pipe_keep_p26(1800, true) == 400);
            assert(heap_area_load_pipe_keep_p26(300, true) == 300);
            assert(heap_area_load_pipe_keep_p26(0, true) == 0);
            assert(heap_area_load_pipe_keep_p26(1800, false) == 1800);
            assert(heap_area_load_prog_keep_p26(1000, true) == 250);
            assert(heap_area_load_prog_keep_p26(200, true) == 200);
            assert(heap_area_load_prog_keep_p26(0, true) == 0);
            assert(heap_area_load_prog_keep_p26(1000, false) == 1000);

            // (2) 8 MB transient ring chunk size on <=8 GB (16 MB keep=2 steady, 24 MB 3-chunk burst cap):
            assert(HEAP_RING_CHUNK_TIGHT_8GB_MB_P26 == 8);
            uint64_t c8 = heap_ring_chunk_size_bytes(false, true, 0L);
            int k2 = heap_ring_keep_count(false, true, 0L);
            int max3 = heap_ring_max_chunks_p21(true, true, 7013ull, 7013ull, true, HEAP_MEM_PRESSURE_NONE, 0L, c8);
            assert(c8 == 8ull * MB26 && k2 == 2 && (uint64_t)k2 * c8 == 16ull * MB26);
            assert(max3 == 3 && (uint64_t)max3 * c8 == 24ull * MB26);
            assert(heap_ring_chunk_size_bytes(true, true, 0L) == 8ull * MB26);
            assert(heap_ring_chunk_size_bytes(true, false, 0L) == 16ull * MB26);  // non-8GB low-RAM keeps 16 MB
            assert(heap_ring_chunk_size_bytes(false, false, 0L) == 64ull * MB26); // 12 GB+ keeps 64 MB
            assert(heap_ring_chunk_size_bytes(false, true, 16L) == 16ull * MB26); // LARECOMP_RING_CHUNK_MB overrides
            assert(heap_ring_chunk_size_bytes(false, true, 4L) == 4ull * MB26);

            // (3) Sticky <=8 GB caps: 850 pipes / 550 progs + 5 s severe burst pipe age floor (> keep+128):
            assert(HEAP_STICKY_PIPE_KEEP_P26 == 850);
            assert(HEAP_STICKY_PROG_KEEP_P26 == 550);
            assert(HEAP_PIPE_SEVERE_BURST_SLACK_P26 == 128);
            assert(HEAP_PIPE_SEVERE_BURST_MIN_AGE_S_P26 == 5u);
            assert(heap_sticky_pipe_keep_p26(1800, true, false) == 1800);
            assert(heap_sticky_pipe_keep_p26(1800, true, true) == 850);
            assert(heap_sticky_pipe_keep_p26(700, true, true) == 700);
            assert(heap_sticky_pipe_keep_p26(1800, false, true) == 1800);
            assert(heap_pipe_mem_trim_target_p26(1800, 2, true) == 850);
            assert(heap_pipe_mem_trim_target_p26(1800, 2, false) == 1400);
            assert(heap_pipe_mem_trim_target_p26(1800, 1, true) == 1800);
            assert(heap_sticky_prog_keep_p26(1000, true, false) == 1000);
            assert(heap_sticky_prog_keep_p26(1000, true, true) == 550);
            assert(heap_sticky_prog_keep_p26(500, true, true) == 500);
            assert(heap_sticky_prog_keep_p26(1000, false, true) == 1000);

            // Two-tier sticky prog_evict at keep=550: 60 s for 583..650, 45 s for > 650:
            uint32_t p26_int = 0u, p26_age = 0u;
            int p26_max = 0;
            assert(!heap_prog_evict_policy_p25(582, 550, true, true, HEAP_MEM_PRESSURE_NONE, &p26_int, &p26_max, &p26_age));
            assert(heap_prog_evict_policy_p25(583, 550, true, true, HEAP_MEM_PRESSURE_NONE, &p26_int, &p26_max, &p26_age) &&
                   p26_int == 3u && p26_max == 64 && p26_age == 60u);
            assert(heap_prog_evict_policy_p25(650, 550, true, true, HEAP_MEM_PRESSURE_WARN, &p26_int, &p26_max, &p26_age) &&
                   p26_int == 3u && p26_max == 64 && p26_age == 60u);
            assert(heap_prog_evict_policy_p25(651, 550, true, true, HEAP_MEM_PRESSURE_NONE, &p26_int, &p26_max, &p26_age) &&
                   p26_int == 3u && p26_max == 64 && p26_age == 45u);

            // Severe burst 5 s pipe pass ONLY when !oom && tight8 && sticky && live > keep+128 (> 978 at keep=850):
            assert(!heap_pipe_severe_burst_5s_allow_p26(false, true, true, 978, 850));  // at boundary -> 15 s floor
            assert(heap_pipe_severe_burst_5s_allow_p26(false, true, true, 979, 850));   // > keep+128 -> 5 s pass!
            assert(heap_pipe_severe_burst_5s_allow_p26(false, true, true, 1419, 850));  // Lookout Landing overhang -> 5 s pass!
            assert(!heap_pipe_severe_burst_5s_allow_p26(false, true, false, 1419, 850)); // non-sticky -> blocked
            assert(!heap_pipe_severe_burst_5s_allow_p26(false, false, true, 1419, 850)); // 12 GB+ -> blocked
            assert(!heap_pipe_severe_burst_5s_allow_p26(true, true, true, 1419, 850));   // OOM uses OOM path
            assert(heap_pipe_evict_pass_count_p26(false, false) == 4);
            assert(heap_pipe_evict_pass_count_p26(false, true) == 5);
            assert(heap_pipe_evict_pass_count_p26(true, false) == 5);
            assert(heap_pipe_evict_pass_age_s_p26(3, false, true) == 15u);
            assert(heap_pipe_evict_pass_age_s_p26(4, false, true) == 5u);
            assert(heap_pipe_evict_pass_age_s_p26(4, true, false) == 0u);  // OOM pass 4 stays 0 s (with 32-sub seq guard)

            // (4) skip=2 on >=1024 px BC5 0x4B/0x4C normal maps while keeping BC4 0x49/0x4A heightmaps & <=512 px normals at skip=1:
            assert(heap_tex_is_terrain_height_fmt_p26(0x49u) == true);
            assert(heap_tex_is_terrain_height_fmt_p26(0x4Au) == true);
            assert(heap_tex_is_terrain_height_fmt_p26(0x4Bu) == false);
            assert(heap_tex_is_terrain_height_fmt_p26(0x4Cu) == false);
            assert(heap_tex_is_terrain_height_fmt_p26(0x4Eu) == false);
            // >= 1024 px BC5 normal maps (0x4B/0x4C) -> skip=2 on <=8 GB:
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4B, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 2u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 2u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 10, 10, 1024, 512) == 2u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4B, true, false, 0, 0, true, 1, 3, 3, 1024, 256) == 2u);
            // >= 1024 px compressed diffuse still gets skip=2:
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4E, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 2u);
            // BC4 0x49 / 0x4A terrain heightmaps (including 5120x5120 partial upload) strictly stay at skip=1!
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x49, true, false, 0, 0, true, 1, 6, 6, 5120, 5120) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x49, true, false, 0, 0, true, 1, 10, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4A, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);
            // <= 512 px BC5 normal maps stay at skip=1 (even if big_min_dim=512!), <= 128 px normals stay at skip=0:
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4B, true, false, 0, 0, true, 1, 9, 9, 512, 512) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 8, 8, 256, 256) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 512, 0x4C, true, false, 0, 0, true, 1, 9, 9, 512, 512) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 7, 7, 128, 128) == 0u);
            // Edge guards: levels==2, side < 256, big_min_dim==0 (LARECOMP_HALF_TEX_BIG_MIN_DIM=0), 12 GB+ (!tight8) -> skip=1:
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 2, 10, 1024, 1024) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 1024, 0x4C, true, false, 0, 0, true, 1, 10, 10, 1024, 128) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, true, 256, 128, 0, 0x4C, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);
            assert(heap_tex_half_skip_levels_p26(true, false, 256, 512, 1024, 0x4C, true, false, 0, 0, true, 1, 11, 11, 2048, 2048) == 1u);

            // (5) Uncapped CPU clock-cap drop logging (first 24 unconditional, then 5 s rate-limited for <2000 MHz or >=200 MHz change):
            assert(!eco_cpu_clock_cap_should_log_p26(2496000, 2995200, 2496000, 2995200, 0, 10 * S26, 0));
            assert(eco_cpu_clock_cap_should_log_p26(2496000, 2800000, 2496000, 2995200, 23, 10 * S26, 9 * S26)); // < 24 logs immediately
            // After 24 logs: drop below 2000 MHz rate-limited to 5 s (never permanently silenced!):
            assert(!eco_cpu_clock_cap_should_log_p26(1785600, 1824000, 2496000, 2995200, 50, 14 * S26, 10 * S26)); // 4 s < 5 s
            assert(eco_cpu_clock_cap_should_log_p26(1785600, 1824000, 2496000, 2995200, 50, 15 * S26, 10 * S26));  // 5 s -> logs!
            // Minor jitter >= 2000 MHz (< 200 MHz delta) stays quiet after 24 logs; >= 200 MHz jump logs after 5 s:
            assert(!eco_cpu_clock_cap_should_log_p26(2400000, 2900000, 2496000, 2995200, 50, 20 * S26, 10 * S26));
            assert(eco_cpu_clock_cap_should_log_p26(2200000, 2995200, 2496000, 2995200, 50, 20 * S26, 10 * S26));
        }

        // ---- p27 pass: (1) Sticky <=8 GB pipeline cap raised 850 -> 1050 + 4-pass non-OOM gameplay ladder (no 5 s
        //                    gameplay burst pass; area-load trim still prunes to 400 pipes >=5 s / 250 progs >=10 s),
        //                (2) Sticky <=8 GB program cap restored 550 -> 700 + 15 s low-yield backoff when sticky burst
        //                    frees < 8 programs,
        //                (3) <=8 GB dedicated non-RT texture threshold lowered 256 KB -> 64 KB (reclaims evicted
        //                    87 KB / 174 KB slabs while keeping < 64 KB pooled, RTs > 2 MB, and non-8GB at 256 KB) ----
        {
            const uint64_t KB27 = 1024ull;
            const uint64_t MB27 = 1ull << 20;

            // (1) Sticky <=8 GB pipeline cap = 1050; gameplay pipe_evict stays on 4-pass 180/60/30/15 s ladder:
            assert(HEAP_STICKY_PIPE_KEEP_P27 == 1050);
            assert(heap_sticky_pipe_keep_p27(1800, true, false) == 1800);
            assert(heap_sticky_pipe_keep_p27(1800, true, true) == 1050);
            assert(heap_sticky_pipe_keep_p27(900, true, true) == 900);
            assert(heap_sticky_pipe_keep_p27(0, true, true) == 0);
            assert(heap_sticky_pipe_keep_p27(1800, false, true) == 1800);
            assert(heap_pipe_mem_trim_target_p27(1800, 2, true) == 1050);
            assert(heap_pipe_mem_trim_target_p27(1800, 2, false) == 1400);
            assert(heap_pipe_mem_trim_target_p27(1800, 1, true) == 1800);
            // Non-OOM gameplay ladder has strictly 4 passes (180 -> 60 -> 30 -> 15 s, never 5 s or 0 s):
            assert(heap_pipe_evict_pass_count(false) == 4);
            assert(heap_pipe_evict_pass_age_s(0) == 180u);
            assert(heap_pipe_evict_pass_age_s(1) == 60u);
            assert(heap_pipe_evict_pass_age_s(2) == 30u);
            assert(heap_pipe_evict_pass_age_s(3) == 15u);
            assert(heap_pipe_evict_pass_count(true) == 5);
            assert(heap_pipe_evict_pass_age_s(4) == 0u);
            // Area-load trim on true loading screens STILL keeps 400 pipes (>= 5 s) & 250 progs (>= 10 s):
            assert(heap_area_load_pipe_keep_p26(1800, true) == 400);
            assert(HEAP_AREA_LOAD_PIPE_MIN_AGE_S_P26 == 5u);
            assert(heap_area_load_prog_keep_p26(1000, true) == 250);
            assert(HEAP_AREA_LOAD_PROG_MIN_AGE_S_P26 == 10u);

            // (2) Sticky <=8 GB program cap = 700 + 15 s low-yield backoff when sticky burst frees < 8 programs:
            assert(HEAP_STICKY_PROG_KEEP_P27 == 700);
            assert(HEAP_PROG_EVICT_LOW_YIELD_MIN_FREED_P27 == 8);
            assert(HEAP_PROG_EVICT_LOW_YIELD_INTERVAL_S_P27 == 15u);
            assert(heap_sticky_prog_keep_p27(1000, true, false) == 1000);
            assert(heap_sticky_prog_keep_p27(1000, true, true) == 700);
            assert(heap_sticky_prog_keep_p27(600, true, true) == 600);
            assert(heap_sticky_prog_keep_p27(0, true, true) == 0);
            assert(heap_sticky_prog_keep_p27(1000, false, true) == 1000);
            // Two-tier sticky prog_evict at keep=700 (60 s for 733..800, 45 s for > 800):
            uint32_t p27_int = 0u, p27_age = 0u;
            int p27_max = 0;
            assert(!heap_prog_evict_policy_p25(732, 700, true, true, HEAP_MEM_PRESSURE_NONE, &p27_int, &p27_max, &p27_age));
            assert(heap_prog_evict_policy_p25(733, 700, true, true, HEAP_MEM_PRESSURE_NONE, &p27_int, &p27_max, &p27_age) &&
                   p27_int == 3u && p27_max == 64 && p27_age == 60u);
            assert(heap_prog_evict_policy_p25(801, 700, true, true, HEAP_MEM_PRESSURE_NONE, &p27_int, &p27_max, &p27_age) &&
                   p27_int == 3u && p27_max == 64 && p27_age == 45u);
            // Low-yield backoff: sticky burst with freed < 8 -> 15 s; freed >= 8 -> keeps 3 s; non-burst -> base interval:
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 0) == 15u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 1) == 15u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 2) == 15u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 7) == 15u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 8) == 3u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 3u, 64) == 3u);
            assert(heap_prog_evict_low_yield_interval_p27(false, 10u, 0) == 10u);
            assert(heap_prog_evict_low_yield_interval_p27(false, 5u, 2) == 5u);
            assert(heap_prog_evict_low_yield_interval_p27(true, 20u, 0) == 20u);

            // (3) <=8 GB dedicated non-RT texture threshold lowered 256 KB -> 64 KB (keeps < 64 KB pooled & non-8GB at 256 KB):
            assert(HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P27 == 65536);
            // <=8 GB tight RAM, non-RT: < 64 KB stays pooled in 1 MB VMA blocks; >= 64 KB (incl. 87 KB & 174 KB) is dedicated:
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 16ull * KB27) == false);
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 65535ull) == false);
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 65536ull) == true);
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 87ull * KB27) == true);
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 174ull * KB27) == true);
            assert(heap_tex_dedicated_alloc_p27(false, true, false, 256ull * KB27) == true);
            assert(heap_tex_dedicated_alloc_p27(true, true, false, 65535ull) == false);
            assert(heap_tex_dedicated_alloc_p27(true, true, false, 65536ull) == true);
            // <=8 GB tight RAM, RT: keeps existing > 2 MB dedicated / <= 2 MB pooled rule intact:
            assert(heap_tex_dedicated_alloc_p27(false, true, true, 128ull * KB27) == false);
            assert(heap_tex_dedicated_alloc_p27(false, true, true, 1ull * MB27) == false);
            assert(heap_tex_dedicated_alloc_p27(false, true, true, 2ull * MB27) == false);
            assert(heap_tex_dedicated_alloc_p27(false, true, true, 2ull * MB27 + 1ull) == true);
            assert(heap_tex_dedicated_alloc_p27(false, true, true, 4ull * MB27) == true);
            // Non-8GB low-RAM (!tight_ram_8gb && low_ram): keeps 256 KB non-RT and > 2 MB RT thresholds intact:
            assert(heap_tex_dedicated_alloc_p27(true, false, false, 65536ull) == false);
            assert(heap_tex_dedicated_alloc_p27(true, false, false, 87ull * KB27) == false);
            assert(heap_tex_dedicated_alloc_p27(true, false, false, 262143ull) == false);
            assert(heap_tex_dedicated_alloc_p27(true, false, false, 262144ull) == true);
            assert(heap_tex_dedicated_alloc_p27(true, false, true, 2ull * MB27) == false);
            assert(heap_tex_dedicated_alloc_p27(true, false, true, 4ull * MB27) == true);
            // 12 GB+ (!low_ram && !tight_ram_8gb): always suballocated:
            assert(heap_tex_dedicated_alloc_p27(false, false, false, 8ull * MB27) == false);
            assert(heap_tex_dedicated_alloc_p27(false, false, true, 8ull * MB27) == false);
        }

        // ---- p28 pass: (1) Keep 2 background compiler workers through 42.1-42.9 C / thermal 3 (dropping to 1 only at
        //                    >= 43.0 C, thermal >= 4, or MemAvailable < 700 MB; Prime shed strictly stays at 42.0 C),
        //                (2) <= 8 GB dedicated non-RT texture threshold lowered 64 KB -> 32 KB (keeps < 32 KB pooled,
        //                    RTs > 2 MB dedicated, non-8GB low-RAM at 256 KB, 12 GB+ suballocated),
        //                (3) Both base and sticky <= 8 GB vcache caps raised 48 MB -> 56 MB (env override & 12 GB+ intact),
        //                (4) Overflow texture-eviction low-yield backoff lengthened 15f -> 45f (emergency 90f unchanged) ----
        {
            const uint64_t KB28 = 1024ull;
            const uint64_t MB28 = 1ull << 20;

            // (1) Background compiler workers stay 2 through 42.1-42.9 C / thermal 3; drop to 1 at >= 43.0 C, thermal >= 4,
            //     or MemAvailable < 700 MB; render-thread Prime shed stays strictly at >= 42.0 C / thermal >= 4:
            assert(ECO_CPU_COMP_THERM_DROP_MC_P28 == 43000);
            assert(ECO_CPU_COMP_THERM_COOL_MC_P28 == 42000);
            assert(ECO_CPU_SHED_PRIME_TEMP_MC == 42000);
            assert(ECO_CPU_SHED_PRIME_STATUS == 4);
            bool hot28 = false;
            assert(eco_cpu_compile_slots_p28(4, 42100, 3, 950, &hot28) == 2 && !hot28);  // 42.1 C / thermal 3 -> stays 2!
            assert(eco_cpu_compile_slots_p28(2, 42500, 3, 950, &hot28) == 2 && !hot28);  // 42.5 C / thermal 3 -> stays 2!
            assert(eco_cpu_compile_slots_p28(2, 42900, 3, 950, &hot28) == 2 && !hot28);  // 42.9 C / thermal 3 -> stays 2!
            assert(eco_cpu_compile_slots_p28(2, 43000, 3, 700, &hot28) == 1 && hot28);   // >= 43.0 C -> drops to 1
            assert(eco_cpu_compile_slots_p28(2, 42500, 3, 700, &hot28) == 1 && hot28);   // 1 C cool-down hysteresis holds 1
            assert(eco_cpu_compile_slots_p28(2, 42000, 3, 950, &hot28) == 2 && !hot28);  // <= 42.0 C & thermal < 4 -> back to 2
            assert(eco_cpu_compile_slots_p28(2, 40000, 4, 700, &hot28) == 1 && hot28);   // thermal >= 4 -> drops to 1
            assert(eco_cpu_compile_slots_p28(2, 40000, 3, 950, &hot28) == 2 && !hot28);  // thermal < 4 & <= 42.0 C -> back to 2
            assert(eco_cpu_compile_slots_p28(2, 36400, -1, 900, &hot28) == 1 && hot28);  // fallback headroom >= 0.90 -> 1
            assert(eco_cpu_compile_slots_p28(2, 36400, -1, 800, &hot28) == 2 && !hot28); // fallback headroom <= 0.80 -> 2
            // MemAvailable < 700 MB still drops Turnip eco-cpu workers to 1:
            assert(eco_cpu_gate_mem_slots_ex(2, 700, false, true, 0L, true) == 2);
            assert(eco_cpu_gate_mem_slots_ex(2, 699, false, true, 0L, true) == 1);
            // Render-thread Prime shed STILL triggers at 42.0 C while compiler workers remain at 2:
            bool shed28 = false;
            assert(eco_cpu_shed_prime_step(41900, 3, &shed28) == false && !shed28);
            assert(eco_cpu_shed_prime_step(42000, 3, &shed28) == true && shed28);
            assert(eco_cpu_compile_slots_p28(2, 42000, 3, 950, &hot28) == 2 && !hot28);

            // (2) <= 8 GB dedicated non-RT texture threshold lowered 64 KB -> 32 KB (32768 B):
            assert(HEAP_TEX_DEDICATED_MIN_BYTES_8GB_P28 == 32768);
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 16ull * KB28) == false);  // < 32 KB pooled in 1 MB VMA
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 32767ull) == false);      // 32 KB - 1 pooled
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 32768ull) == true);       // exact 32 KB dedicated
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 44748ull) == true);       // 43.7 KB 512x512 BC1 skip=1 dedicated!
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 63ull * KB28) == true);   // 32-63 KB dedicated!
            assert(heap_tex_dedicated_alloc_p28(false, true, false, 87ull * KB28) == true);
            assert(heap_tex_dedicated_alloc_p28(true, true, false, 32767ull) == false);
            assert(heap_tex_dedicated_alloc_p28(true, true, false, 32768ull) == true);
            // RTs unchanged (> 2 MB dedicated, <= 2 MB pooled):
            assert(heap_tex_dedicated_alloc_p28(false, true, true, 64ull * KB28) == false);
            assert(heap_tex_dedicated_alloc_p28(false, true, true, 2ull * MB28) == false);
            assert(heap_tex_dedicated_alloc_p28(false, true, true, 2ull * MB28 + 1ull) == true);
            // Non-8GB low-RAM stays at 256 KB non-RT and > 2 MB RT:
            assert(heap_tex_dedicated_alloc_p28(true, false, false, 32768ull) == false);
            assert(heap_tex_dedicated_alloc_p28(true, false, false, 65536ull) == false);
            assert(heap_tex_dedicated_alloc_p28(true, false, false, 262143ull) == false);
            assert(heap_tex_dedicated_alloc_p28(true, false, false, 262144ull) == true);
            assert(heap_tex_dedicated_alloc_p28(true, false, true, 2ull * MB28) == false);
            assert(heap_tex_dedicated_alloc_p28(true, false, true, 4ull * MB28) == true);
            // 12 GB+ stays suballocated:
            assert(heap_tex_dedicated_alloc_p28(false, false, false, 8ull * MB28) == false);
            assert(heap_tex_dedicated_alloc_p28(false, false, true, 8ull * MB28) == false);

            // (3) Both base and sticky <= 8 GB vcache caps raised 48 MB -> 56 MB:
            assert(HEAP_VC_BUDGET_TIGHT_8GB_MB_P28 == 56);
            assert(HEAP_STICKY_VC_BUDGET_MB_P28 == 56);
            uint64_t vc_base_8gb_placed = heap_vc_budget_bytes_p28(true, false, false, 7220ull * MB28, 0L);
            uint64_t vc_base_8gb_copy = heap_vc_budget_bytes_p28(false, false, false, 7220ull * MB28, 0L);
            assert(vc_base_8gb_placed == 56ull * MB28);
            assert(vc_base_8gb_copy == 56ull * MB28);
            // Sticky does NOT clamp base 56 MB back down to 48 MB:
            assert(heap_sticky_vc_budget_bytes_p28(vc_base_8gb_placed, true, false) == 56ull * MB28);
            assert(heap_sticky_vc_budget_bytes_p28(vc_base_8gb_placed, true, true) == 56ull * MB28);
            assert(heap_sticky_vc_budget_bytes_p28(768ull * MB28, true, true) == 56ull * MB28);
            assert(heap_sticky_vc_budget_bytes_p28(32ull * MB28, true, true) == 32ull * MB28);
            assert(heap_sticky_vc_budget_bytes_p28(768ull * MB28, false, true) == 768ull * MB28);
            // Env override, low-RAM total/12 floor, host_import, and 12 GB+ defaults intact:
            assert(heap_vc_budget_bytes_p28(true, false, false, 7220ull * MB28, 96L) == 96ull * MB28);
            assert(heap_vc_budget_bytes_p28(true, false, false, 11500ull * MB28, 0L) == 768ull * MB28);
            assert(heap_vc_budget_bytes_p28(false, true, false, 7220ull * MB28, 0L) == 512ull * MB28);
            assert(heap_vc_budget_bytes_p28(true, false, true, 960ull * MB28, 0L) == 56ull * MB28);
            assert(heap_vc_budget_bytes_p28(true, false, true, 480ull * MB28, 0L) == 40ull * MB28);

            // (4) Overflow texture-eviction low-yield backoff lengthened 15f -> 45f (~1.5 s);
            //     non-overflow high-pressure stays 30f, emergency stays 90f:
            assert(HEAP_TEX_OVERFLOW_LOW_YIELD_BACKOFF_FRAMES_P28 == 45);
            assert(heap_tex_hard_cap_backoff_frames_p28(true, 0u) == 0ull);
            assert(heap_tex_hard_cap_backoff_frames_p28(true, 1u) == 45ull);
            assert(heap_tex_hard_cap_backoff_frames_p28(true, 3u) == 45ull);
            assert(heap_tex_hard_cap_backoff_frames_p28(false, 1u) == 30ull);
            assert(heap_tex_evict_cooldown_frames_ex(true, 1u) == 90ull);  // emergency low-yield backoff unchanged (90f)
            uint64_t b220_28 = 220ull * MB28;
            bool p28_ov = false, p28_hc = false, p28_em = false, p28_cont = false;
            // Overflow low-yield backoff blocks frames 501..544 (< 45f) and resumes at frame 545 (== 45f):
            assert(!heap_tex_budget_should_evict_slice_p28(325ull * MB28, b220_28, 470ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                           180ull * MB28, 515ull, 500ull, 514ull, 0ull, 2u, 500ull, 1u,
                                                           true, false, &p28_ov, &p28_hc, &p28_em, &p28_cont));
            assert(!heap_tex_budget_should_evict_slice_p28(325ull * MB28, b220_28, 470ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                           180ull * MB28, 544ull, 500ull, 543ull, 0ull, 2u, 500ull, 1u,
                                                           true, false, &p28_ov, &p28_hc, &p28_em, &p28_cont));
            assert(heap_tex_budget_should_evict_slice_p28(325ull * MB28, b220_28, 470ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                          180ull * MB28, 545ull, 500ull, 544ull, 0ull, 2u, 500ull, 1u,
                                                          true, false, &p28_ov, &p28_hc, &p28_em, &p28_cont) &&
                   p28_ov && p28_hc && p28_em);
            // Escalation from non-overflow high-pressure -> overflow still bypasses backoff immediately:
            assert(heap_tex_budget_should_evict_slice_p28(325ull * MB28, b220_28, 470ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                          180ull * MB28, 507ull, 500ull, 506ull, 0ull, 2u, 500ull, 1u,
                                                          false, false, &p28_ov, &p28_hc, &p28_em, &p28_cont) && p28_ov);
            // Prealloc overflow low-yield also enforces 45f backoff (blocked at 544, fires at 545):
            assert(!heap_tex_prealloc_should_evict_p28(319ull * MB28, b220_28, 465ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                       2ull * MB28, 544ull, 500ull, 543ull, 2u, 500ull, 1u, true,
                                                       &p28_ov, &p28_hc, &p28_em));
            assert(heap_tex_prealloc_should_evict_p28(319ull * MB28, b220_28, 465ull * MB28, HEAP_MEM_PRESSURE_NONE, true,
                                                      2ull * MB28, 545ull, 500ull, 544ull, 2u, 500ull, 1u, true,
                                                      &p28_ov, &p28_hc, &p28_em) && p28_ov && p28_hc && p28_em);
        }
    }

    printf("PASS: test_s22_thermal (vc_coalesce, gpufloor_10_5_t3_41.8C_headroom_fix + p18_sust_gw15_t3_41.2c + p18_thermal_clamp_os_clamp_285mhz_20s_beat10ms, eco_cpu_prime_42.0c_t4 + guest_workers + p16_boot_only_1w + p16_thermal_drs_off, heap_vb_policy 48/285/1800/1000 + vma1mb_8gb + wb256_48_24_8_19.5mb + scudo_rss_event_purge_all_api34 + font_neon_allrow_per_frame_ui + async_present_sync + half_tex_256_nrm512 + sgsr1_perceptual_near1x + s2nfg_640px_38ms_30fps + cmd_state_filter + input_latch_500ms + launcher_display_scale + huge_bands + rt_cpu_throughput + ubo_l0_xsub_stream2k + ds_cache_valid + stage_dirty + pipe_mru + low_yield_prog_backoff + pipe_evict_sync_rebuild + tex_dyn_calm_progressive + p13_evict_slice_and_chunk_split + p14_pcache_160mb_scudo_purge + p15_ring45f_descpool_nonpot + p16_smeta_recover_no_shmod_no_rtpool_pool_drain_rs_readback + p17_texfin_wb_gob_bounds_4tier19.5mb_xsub_snap_16ms_vb_fast_t3_42c + p18_hf_oom_scudo_cold12_highpress_inpass_localread_os_clamp + p19_a16_gamehub_hooks_sf30fps_hf90f_365_320_16tex_30f_ring3x16_45f_unified_48_1800_1000_scudo_rss + p20_areaload_2.5s_75f_160mb_overflow_385_570_60f_32tex_15f_trimmem_260mb_1400pipe_wb19.5mb_adpf_eopnotsupp + p21_sticky_1050mb_1400_850_32m_255m_520m_base540m_pipeburst64_loading75f_120d_16p_ring60f_48m + p22_nrm128_romfs32m2s_sticky_1150_700_24m_220m_460m_250t_rt30f + p23_vc40m_vma1mb_tex256k_progevict3s64_45s_ovfps2s_24_60f + p24_pipeprobe_vc48m_pipeburst30f_progevict60s_prime42c_t4_pcache_bg_sticky_defer + p25_skip2_1024diffuse_prog_60s45s_pipeprobe5ms + p26_areaload96m_400p_250prog_ring8m24m_sticky850_550_5sburst_bc5skip2_clkcaplog + p27_sticky1050_no5sburst_prog700_15sly_texded64k + p28_comp43c_texded32k_vc56m_ovly45f, snap_large)\n");
    return 0;
}
