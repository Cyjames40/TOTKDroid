// Unit tests for S22 thermal/stability policies:
//   1. Smart 64-page vc_flush coalescing (vc_coalesce.h: LARECOMP_VC_SMART_COALESCE)
//   2. GPU-bound-only gpufloor auto gating + battery/PowerManager thermal ceiling (gpu_floor_smart.h)
//   3. Eco CPU 3-cluster middle/big + non-prime bg mask + compiler thermal slot throttling (eco_cpu.h)
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "nvn/vulkan/gpu_floor_smart.h"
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

    // CPU-bound window: 80 ms GPU wait in 500 ms (16% < 35%) -> stays CPU-bound (floor 0).
    assert(!gpufloor_smart_update(&s, 1500 * MS, 80 * MS, 38000, 1, 500, 44000));
    assert(s.gpuwait_pct == 16 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // GPU-bound window: 200 ms GPU wait in 500 ms (40% >= 35%) -> enters gpu_bound!
    assert(gpufloor_smart_update(&s, 2000 * MS, 280 * MS, 38000, 1, 500, 44000));
    assert(s.gpuwait_pct == 40 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Deadband window: 140 ms in 500 ms (28%, between 22% and 35%) -> holds gpu_bound (no oscillation).
    assert(!gpufloor_smart_update(&s, 2500 * MS, 420 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 28 && s.gpu_bound && gpufloor_smart_allow_auto(&s));

    // Single low window (10% < 22%): still held by 2-window exit hysteresis.
    assert(!gpufloor_smart_update(&s, 3000 * MS, 470 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 10 && s.gpu_bound && s.low_streak == 1);

    // Second consecutive low window (12% < 22%): drops back to CPU-bound (floor 0).
    assert(gpufloor_smart_update(&s, 3500 * MS, 530 * MS, 39000, 1, 600, 44000));
    assert(s.gpuwait_pct == 12 && !s.gpu_bound && !gpufloor_smart_allow_auto(&s));

    // Re-enter GPU-bound (50%), then exceed 44 C battery ceiling -> immediately blocked.
    assert(gpufloor_smart_update(&s, 4000 * MS, 780 * MS, 40000, 1, 700, 44000));
    assert(gpufloor_smart_allow_auto(&s));
    assert(gpufloor_smart_update(&s, 4100 * MS, 780 * MS, 44000, 1, 700, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));

    // Still hot at 43 C (within 2 C hysteresis of 44 C).
    assert(!gpufloor_smart_update(&s, 4200 * MS, 780 * MS, 43000, 1, 700, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));

    // Cools to 42 C (<= 44000 - 2000) -> thermal ceiling clears.
    assert(gpufloor_smart_update(&s, 4300 * MS, 780 * MS, 42000, 1, 700, 44000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // PowerManager SEVERE (3) trips ceiling even when battery temp < 44 C; clears once < 3 and headroom <= 0.85.
    assert(gpufloor_smart_update(&s, 4400 * MS, 780 * MS, 41000, 3, 950, 44000));
    assert(s.temp_hot && !gpufloor_smart_allow_auto(&s));
    assert(!gpufloor_smart_update(&s, 4450 * MS, 780 * MS, 41000, 2, 900, 44000));  // headroom 0.90 still > 0.85
    assert(s.temp_hot);
    assert(gpufloor_smart_update(&s, 4500 * MS, 780 * MS, 41000, 2, 850, 44000));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // max_temp_mc == 0 disables both battery and PowerManager thermal ceilings.
    assert(!gpufloor_smart_update(&s, 4550 * MS, 780 * MS, 50000, 4, 1200, 0));
    assert(!s.temp_hot && gpufloor_smart_allow_auto(&s));

    // --- 3. eco_cpu.h (LARECOMP_ECO_CPU) ---
    assert(eco_cpu_env_on(NULL) == true);
    assert(eco_cpu_env_on("") == true);
    assert(eco_cpu_env_on("1") == true);
    assert(eco_cpu_env_on("0") == false);

    // Snapdragon 8 Gen 1: 4x 1785.6 MHz + 3x 2496 MHz + 1x 2995.2 MHz
    // -> middle/big = 0x70 (2496 MHz, 3 cores), non-prime bg = 0x7F (7 cores).
    const long s22_freqs[8] = {1785600, 1785600, 1785600, 1785600, 2496000, 2496000, 2496000, 2995200};
    uint64_t mask = 0;
    long mhz = 0;
    int cnt = 0;
    assert(eco_cpu_mid_cluster(s22_freqs, 8, &mask, &mhz, &cnt) == true);
    assert(mask == 0x70ull && mhz == 2496 && cnt == 3);
    assert(eco_cpu_bg_mask(s22_freqs, 8, &mask, &cnt) == true);
    assert(mask == 0x7Full && cnt == 7);

    // 2-cluster SoC (e.g. 6x little + 2x big): returns false (not a 3-cluster SoC).
    const long two_cluster[8] = {1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 2200000, 2200000};
    assert(eco_cpu_mid_cluster(two_cluster, 8, &mask, &mhz, &cnt) == false);
    assert(eco_cpu_bg_mask(two_cluster, 8, &mask, &cnt) == false);

    // Compiler concurrency throttling: capped at 2, drops to 1 at >= 42 C battery or thermal >= 2 / headroom >= 0.90.
    bool hot = false;
    assert(eco_cpu_compile_slots(4, 38000, 1, 600, &hot) == 2 && !hot);
    assert(eco_cpu_compile_slots(2, 41900, 1, 899, &hot) == 2 && !hot);
    assert(eco_cpu_compile_slots(4, 42000, 1, 700, &hot) == 1 && hot);
    assert(eco_cpu_compile_slots(4, 41500, 1, 700, &hot) == 1 && hot);  // 1 C hysteresis holds 1 worker
    assert(eco_cpu_compile_slots(4, 41000, 1, 700, &hot) == 2 && !hot); // cooled to 41 C -> back to 2
    assert(eco_cpu_compile_slots(4, 39000, 2, 700, &hot) == 1 && hot);  // PowerManager MODERATE drops to 1
    assert(eco_cpu_compile_slots(4, 39000, 1, 850, &hot) == 1 && hot);  // headroom 0.85 > 0.80 holds 1
    assert(eco_cpu_compile_slots(4, 39000, 1, 800, &hot) == 2 && !hot); // headroom <= 0.80 clears
    assert(eco_cpu_compile_slots(1, 35000, 0, 200, &hot) == 1 && !hot); // respects lower memory/maps cap of 1

    printf("PASS: test_s22_thermal (vc_coalesce, gpufloor smart gate & thermal ceiling, eco_cpu 3-cluster & compile cap)\n");
    return 0;
}
