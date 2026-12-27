// Thermal-efficient CPU cluster selection & background shader compiler throttling policy (LARECOMP_ECO_CPU).
// Pure header shared by runtime/platform/android.c, runtime/nvn/vulkan/exec.c, and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    ECO_CPU_MAX_COMPILE_WORKERS = 2,
    ECO_CPU_THERM_DROP_MC = 42000,       // drop background compiler concurrency to 1 worker at >= 42 C battery
    ECO_CPU_THERM_COOL_MC = 41000,       // 1 C cool-down hysteresis before returning to 2 workers
    ECO_CPU_THERM_STATUS_DROP = 2,       // Android PowerManager THERMAL_STATUS_MODERATE (2)
    ECO_CPU_HEADROOM_DROP_MILLI = 900,   // PowerManager thermal headroom >= 0.90
    ECO_CPU_HEADROOM_COOL_MILLI = 800,   // hysteresis cool-down for thermal headroom (<= 0.80)
};

static inline bool eco_cpu_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Collects distinct positive frequency tiers from max_freq_khz[0..n) sorted descending.
static inline int eco_cpu_freq_tiers(const long *max_freq_khz, int n, long tiers[16]) {
    if (!max_freq_khz || n <= 0) return 0;
    if (n > 64) n = 64;
    int ntiers = 0;
    for (int c = 0; c < n; c++) {
        long f = max_freq_khz[c];
        if (f <= 0) continue;
        bool seen = false;
        for (int i = 0; i < ntiers; i++) {
            if (tiers[i] == f) { seen = true; break; }
        }
        if (!seen && ntiers < 16) tiers[ntiers++] = f;
    }
    for (int i = 0; i < ntiers; i++) {
        for (int j = i + 1; j < ntiers; j++) {
            if (tiers[j] > tiers[i]) {
                long tmp = tiers[i];
                tiers[i] = tiers[j];
                tiers[j] = tmp;
            }
        }
    }
    return ntiers;
}

// On 3+ cluster SoCs (e.g. 4x little + 3x big + 1x prime on Snapdragon 8 Gen 1), selects all non-little clusters
// (Big + Prime, every core with cpuinfo_max_freq strictly above the lowest frequency tier) so the render thread
// stays off slow little cores while keeping full Big + Prime throughput (e.g. mask 0xF0 on S22: 3x A710 + 1x X2).
// Returns true and fills *mask_out / *min_mhz_out / *max_mhz_out / *count_out when a 3+ cluster SoC is detected.
static inline bool eco_cpu_render_mask(const long *max_freq_khz, int n, uint64_t *mask_out, long *min_mhz_out,
                                       long *max_mhz_out, int *count_out) {
    if (mask_out) *mask_out = 0;
    if (min_mhz_out) *min_mhz_out = 0;
    if (max_mhz_out) *max_mhz_out = 0;
    if (count_out) *count_out = 0;
    long tiers[16] = {0};
    int ntiers = eco_cpu_freq_tiers(max_freq_khz, n, tiers);
    if (ntiers < 3) return false;
    if (n > 64) n = 64;

    long little_khz = tiers[ntiers - 1];
    uint64_t mask = 0;
    int cnt = 0;
    for (int c = 0; c < n; c++) {
        if (max_freq_khz[c] > little_khz) {
            mask |= 1ull << c;
            cnt++;
        }
    }
    if (!mask) return false;
    if (mask_out) *mask_out = mask;
    if (min_mhz_out) *min_mhz_out = tiers[ntiers - 2] / 1000L;
    if (max_mhz_out) *max_mhz_out = tiers[0] / 1000L;
    if (count_out) *count_out = cnt;
    return true;
}

// On 3+ cluster SoCs, returns the mask of all non-prime cores (little + middle/big, excluding the top Prime tier).
// Used by background shader compiler/translator threads so they do not inherit the render thread's Big+Prime mask
// (allowing spillover onto little cores) while staying strictly off the hot Prime core.
static inline bool eco_cpu_bg_mask(const long *max_freq_khz, int n, uint64_t *mask_out, int *count_out) {
    if (mask_out) *mask_out = 0;
    if (count_out) *count_out = 0;
    long tiers[16] = {0};
    int ntiers = eco_cpu_freq_tiers(max_freq_khz, n, tiers);
    if (ntiers < 3) return false;
    if (n > 64) n = 64;

    long prime_khz = tiers[0];
    uint64_t mask = 0;
    int cnt = 0;
    for (int c = 0; c < n; c++) {
        if (max_freq_khz[c] > 0 && max_freq_khz[c] < prime_khz) {
            mask |= 1ull << c;
            cnt++;
        }
    }
    if (!mask) return false;
    if (mask_out) *mask_out = mask;
    if (count_out) *count_out = cnt;
    return true;
}

// Caps background compiler concurrency to at most 2 workers, dropping to 1 when battery temp >= 42 C or Android
// PowerManager reports MODERATE (>= 2) / headroom >= 0.90 (with hysteresis back to 2 when cool).
static inline int eco_cpu_compile_slots(int slots, int batt_temp_mc, int therm_status, int headroom_milli,
                                        bool *therm_throttled) {
    if (slots > ECO_CPU_MAX_COMPILE_WORKERS) slots = ECO_CPU_MAX_COMPILE_WORKERS;
    bool hot = therm_throttled ? *therm_throttled : false;
    bool hit_temp = batt_temp_mc >= ECO_CPU_THERM_DROP_MC;
    bool hit_pm = therm_status >= ECO_CPU_THERM_STATUS_DROP || headroom_milli >= ECO_CPU_HEADROOM_DROP_MILLI;
    if (!hot) {
        if (hit_temp || hit_pm) hot = true;
    } else {
        bool cool_temp = batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_THERM_COOL_MC;
        bool cool_pm = (therm_status < 0 || therm_status < ECO_CPU_THERM_STATUS_DROP) &&
                       (headroom_milli < 0 || headroom_milli <= ECO_CPU_HEADROOM_COOL_MILLI);
        if (cool_temp && cool_pm) hot = false;
    }
    if (therm_throttled) *therm_throttled = hot;
    if (hot && slots > 1) slots = 1;
    if (slots < 1) slots = 1;
    return slots;
}
