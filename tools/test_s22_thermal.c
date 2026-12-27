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
#include "nvn/vulkan/vc_coalesce.h"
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

    // --- 2. gpu_floor_smart.h (LARECOMP_GPUFLOOR_SMART / LARECOMP_GPUFLOOR_MAX_TEMP) ---
    assert(gpufloor_parse_max_temp_mc(NULL, 44000) == 44000);
    assert(gpufloor_parse_max_temp_mc("", 44000) == 44000);
    assert(gpufloor_parse_max_temp_mc("44", 44000) == 44000);
    assert(gpufloor_parse_max_temp_mc("45000", 44000) == 45000);
    assert(gpufloor_parse_max_temp_mc("0", 44000) == 0);
    assert(gpufloor_parse_max_temp_mc("-1", 44000) == 0);
    assert(gpufloor_parse_max_temp_mc("abc", 44000) == 44000);

    GpuFloorSmart s = {0};
    const uint64_t MS = 1000000ull;
    // Init window at t = 1000 ms, cum_wait = 0.
    assert(!gpufloor_smart_update(&s, 1000 * MS, 0, 38000, 1, 500, 44000));
    assert(!gpufloor_smart_allow_auto(&s));

    // CPU-bound window: 0 ms GPU wait in 500 ms (0% < 15%, e.g. 50-75% res) -> stays CPU-bound (floor 0).
    assert(!gpufloor_smart_update(&s, 1500 * MS, 0 * MS, 38000, 1, 500, 44000));
    assert(s.gpuwait_pct == 0 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // Still CPU-bound at 10% (50 ms / 500 ms < 15%).
    assert(!gpufloor_smart_update(&s, 2000 * MS, 50 * MS, 38000, 1, 500, 44000));
    assert(s.gpuwait_pct == 10 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // GPU-bound window: 75 ms GPU wait in 500 ms (15% >= 15%) -> enters gpu_bound!
    assert(gpufloor_smart_update(&s, 2500 * MS, 125 * MS, 38000, 1, 500, 44000));
    assert(s.gpuwait_pct == 15 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Deadband window: 50 ms in 500 ms (10%, between 8% and 15%) -> holds gpu_bound (no oscillation).
    assert(!gpufloor_smart_update(&s, 3000 * MS, 175 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 10 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Single low window (6% < 8%): still held by 2-window exit hysteresis.
    assert(!gpufloor_smart_update(&s, 3500 * MS, 205 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 6 && s.gpu_bound && s.low_streak == 1);

    // Second consecutive low window (6% < 8%): drops back to CPU-bound (floor 0).
    assert(gpufloor_smart_update(&s, 4000 * MS, 235 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 6 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // Re-enter GPU-bound at 34% (~681 ms / 2 s), then exceed 44 C battery ceiling -> immediately blocked.
    assert(gpufloor_smart_update(&s, 4500 * MS, 405 * MS, 40000, 1, 700, 44000));
    assert(s.gpuwait_pct == 34 && gpufloor_smart_allow_auto(&s));
    assert(gpufloor_smart_update(&s, 4600 * MS, 405 * MS, 44000, 1, 700, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));

    // Still hot at 43 C (within 2 C hysteresis of 44 C).
    assert(!gpufloor_smart_update(&s, 4700 * MS, 405 * MS, 43000, 1, 700, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));

    // Cools to 42 C (<= 44000 - 2000) -> thermal ceiling clears.
    assert(gpufloor_smart_update(&s, 4800 * MS, 405 * MS, 42000, 1, 700, 44000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // PowerManager SEVERE (3) trips ceiling even when battery temp < 44 C; clears once < 3 and headroom <= 0.85.
    assert(gpufloor_smart_update(&s, 4900 * MS, 405 * MS, 41000, 3, 950, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(!gpufloor_smart_update(&s, 4950 * MS, 405 * MS, 41000, 2, 900, 44000));  // headroom 0.90 still > 0.85
    assert(s.temp_hot);
    assert(gpufloor_smart_update(&s, 5000 * MS, 405 * MS, 41000, 2, 850, 44000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // max_temp_mc == 0 disables both battery and PowerManager thermal ceilings.
    assert(!gpufloor_smart_update(&s, 5050 * MS, 405 * MS, 50000, 4, 1200, 0));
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
    // -> render (Big+Prime) = 0xF0 (2496..2995 MHz, 4 cores), non-prime bg = 0x7F (7 cores).
    const long s22_freqs[8] = {1785600, 1785600, 1785600, 1785600, 2496000, 2496000, 2496000, 2995200};
    uint64_t mask = 0;
    long min_mhz = 0, max_mhz = 0;
    int cnt = 0;
    assert(eco_cpu_render_mask(s22_freqs, 8, &mask, &min_mhz, &max_mhz, &cnt) == true);
    assert(mask == 0xF0ull && min_mhz == 2496 && max_mhz == 2995 && cnt == 4);
    assert(eco_cpu_bg_mask(s22_freqs, 8, &mask, &cnt) == true);
    assert(mask == 0x7Full && cnt == 7);

    // 4-cluster SoC (e.g. Snapdragon 8 Gen 3: 2x little + 2x mid-low + 3x mid-high + 1x prime):
    // -> render selects all non-little clusters = 0xFC (6 cores), non-prime bg = 0x7F (7 cores).
    const long four_cluster[8] = {2265600, 2265600, 2956800, 2956800, 3148800, 3148800, 3148800, 3302400};
    assert(eco_cpu_render_mask(four_cluster, 8, &mask, &min_mhz, &max_mhz, &cnt) == true);
    assert(mask == 0xFCull && min_mhz == 2956 && max_mhz == 3302 && cnt == 6);
    assert(eco_cpu_bg_mask(four_cluster, 8, &mask, &cnt) == true);
    assert(mask == 0x7Full && cnt == 7);

    // 2-cluster SoC (e.g. 6x little + 2x big): returns false (not a 3+ cluster SoC).
    const long two_cluster[8] = {1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 2200000, 2200000};
    assert(eco_cpu_render_mask(two_cluster, 8, &mask, &min_mhz, &max_mhz, &cnt) == false);
    assert(eco_cpu_bg_mask(two_cluster, 8, &mask, &cnt) == false);

    // Compiler concurrency throttling: capped at 2, drops to 1 at >= 42 C battery or thermal >= 2.
    // Headroom >= 0.90 alone MUST NOT drop to 1 when PowerManager reports thermal <= 1 (LIGHT) at cool temps (e.g. S22 36.4 C).
    bool hot = false;
    assert(eco_cpu_compile_slots(4, 38000, 1, 600, &hot) == 2 && !hot);
    assert(eco_cpu_compile_slots(2, 36400, 1, 950, &hot) == 2 && !hot); // S22 cool temp + LIGHT + noisy headroom 0.95 -> stays 2!
    assert(eco_cpu_compile_slots(2, 41900, 1, 899, &hot) == 2 && !hot);
    assert(eco_cpu_compile_slots(4, 42000, 1, 700, &hot) == 1 && hot);
    assert(eco_cpu_compile_slots(4, 41500, 1, 700, &hot) == 1 && hot);  // 1 C hysteresis holds 1 worker
    assert(eco_cpu_compile_slots(4, 41000, 1, 700, &hot) == 2 && !hot); // cooled to 41 C -> back to 2
    assert(eco_cpu_compile_slots(4, 39000, 2, 700, &hot) == 1 && hot);  // PowerManager MODERATE drops to 1
    assert(eco_cpu_compile_slots(4, 39000, 1, 850, &hot) == 1 && hot);  // headroom 0.85 > 0.80 holds 1
    assert(eco_cpu_compile_slots(4, 39000, 1, 800, &hot) == 2 && !hot); // headroom <= 0.80 clears
    assert(eco_cpu_compile_slots(2, 36400, -1, 920, &hot) == 1 && hot); // fallback when thermal status unavailable (-1)
    assert(eco_cpu_compile_slots(2, 36400, -1, 750, &hot) == 2 && !hot);
    assert(eco_cpu_compile_slots(1, 35000, 0, 200, &hot) == 1 && !hot); // respects lower memory/maps cap of 1

    // MemAvailable gate under eco-cpu: keeps 2 workers at 930-1050 MB and 640 MB, drops to 1 below 600 MB (Turnip) / 300 MB (Mali).
    assert(eco_cpu_gate_mem_slots(2, 1050, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 930, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 640, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 600, false, true, 0) == 2);
    assert(eco_cpu_gate_mem_slots(2, 599, false, true, 0) == 1);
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

    // Vertex cache budget: 8 GB placed heap caps at 256 MB (protects MemAvailable); 12 GB placed stays 768 MB; env overrides.
    assert(heap_vc_budget_bytes(true, false, false, 7400ull << 20, 0) == (256ull << 20));
    assert(heap_vc_budget_bytes(true, false, false, 11500ull << 20, 0) == (768ull << 20));
    assert(heap_vc_budget_bytes(false, false, false, 7400ull << 20, 0) == (768ull << 20));
    assert(heap_vc_budget_bytes(true, false, true, 2400ull << 20, 0) == (200ull << 20));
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

    printf("PASS: test_s22_thermal (vc_coalesce, gpufloor smart gate/auto/thermal, eco_cpu Big+Prime & compile cap, heap_vb_policy)\n");
    return 0;
}
