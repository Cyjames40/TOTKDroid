// Thermal-efficient CPU cluster selection & background shader compiler throttling policy (LARECOMP_ECO_CPU).
// Pure header shared by runtime/platform/android.c, runtime/nvn/vulkan/exec.c, and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    ECO_CPU_MAX_COMPILE_WORKERS = 2,
    ECO_CPU_GATE_ONE_MB = 600,           // Turnip MemAvailable floor for 2->1 under eco-cpu (<= 640 MB; Mali stays 300 MB)
    ECO_CPU_GATE_ONE_MALI_MB = 300,
    ECO_CPU_THERM_DROP_MC = 41500,       // drop background compiler concurrency to 1 worker at >= 41.5 C battery
    ECO_CPU_THERM_COOL_MC = 40500,       // 1 C cool-down hysteresis before returning to 2 workers
    ECO_CPU_THERM_STATUS_DROP = 3,       // Android PowerManager THERMAL_STATUS_SEVERE (3); MODERATE (2) stays at 2 workers below 41.5 C
    ECO_CPU_HEADROOM_DROP_MILLI = 900,   // fallback headroom trip when PowerManager thermal status is unavailable
    ECO_CPU_HEADROOM_COOL_MILLI = 800,   // hysteresis cool-down for thermal headroom (<= 0.80)
    ECO_CPU_SHED_PRIME_TEMP_MC = 37500,  // shed Prime core on render thread (0xF0 -> 0x70) at >= 37.5 C battery
    ECO_CPU_SHED_PRIME_COOL_MC = 36500,  // 1 C cool-down hysteresis before restoring Prime core (<= 36.5 C)
    ECO_CPU_SHED_PRIME_STATUS = 2,       // Android PowerManager THERMAL_STATUS_MODERATE (2) sheds Prime; <= 1 restores
};

static inline bool eco_cpu_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// LARECOMP_ECO_SHED_PRIME (default 1): under LARECOMP_ECO_CPU=1, dynamically sheds the Prime core from the render
// thread (0xF0 -> 0x70 on S22) once battery >= 37.5 C or thermal >= 2, restoring 0xF0 at <= 36.5 C and thermal <= 1.
static inline bool eco_cpu_shed_prime_env_on(const char *env_val) {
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

// On 3+ cluster SoCs, selects the middle/Big clusters ONLY (strictly above the lowest little tier and strictly below
// the top Prime tier; e.g. mask 0x70 on S22: 3x Cortex-A710 at 2496 MHz, dropping the 2995 MHz Cortex-X2 Prime core).
// Used when adaptive thermal shedding drops Prime while warm to prevent Samsung thermal-3 CPU/GPU clamping.
static inline bool eco_cpu_big_only_mask(const long *max_freq_khz, int n, uint64_t *mask_out, long *min_mhz_out,
                                         long *max_mhz_out, int *count_out) {
    if (mask_out) *mask_out = 0;
    if (min_mhz_out) *min_mhz_out = 0;
    if (max_mhz_out) *max_mhz_out = 0;
    if (count_out) *count_out = 0;
    long tiers[16] = {0};
    int ntiers = eco_cpu_freq_tiers(max_freq_khz, n, tiers);
    if (ntiers < 3) return false;
    if (n > 64) n = 64;

    long prime_khz = tiers[0];
    long little_khz = tiers[ntiers - 1];
    uint64_t mask = 0;
    int cnt = 0;
    for (int c = 0; c < n; c++) {
        if (max_freq_khz[c] > little_khz && max_freq_khz[c] < prime_khz) {
            mask |= 1ull << c;
            cnt++;
        }
    }
    if (!mask) return false;
    if (mask_out) *mask_out = mask;
    if (min_mhz_out) *min_mhz_out = tiers[ntiers - 2] / 1000L;
    if (max_mhz_out) *max_mhz_out = tiers[1] / 1000L;
    if (count_out) *count_out = cnt;
    return true;
}

// Hysteresis state machine for thermal Prime-core shedding on the render thread:
//   - Cool (< 37.5 C and thermal <= 1): returns false -> keep Big+Prime (0xF0).
//   - Warm (batt >= 37.5 C or thermal >= 2): transitions to true -> shed Prime, use Big-only (0x70).
//   - Recovery: returns to false (0xF0) once batt <= 36.5 C (or unavailable) AND thermal <= 1 (or unavailable).
static inline bool eco_cpu_shed_prime_step(int batt_temp_mc, int therm_status, bool *shed_active) {
    bool shed = shed_active ? *shed_active : false;
    bool hit_temp = batt_temp_mc >= ECO_CPU_SHED_PRIME_TEMP_MC;
    bool hit_pm = therm_status >= ECO_CPU_SHED_PRIME_STATUS;
    if (!shed) {
        if (hit_temp || hit_pm) shed = true;
    } else {
        bool cool_temp = batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_SHED_PRIME_COOL_MC;
        bool cool_pm = therm_status < 0 || therm_status < ECO_CPU_SHED_PRIME_STATUS;
        if (cool_temp && cool_pm) shed = false;
    }
    if (shed_active) *shed_active = shed;
    return shed;
}

// Selects the active eco-cpu render-thread mask (Big+Prime while cool, Big-only when thermally shed).
static inline uint64_t eco_cpu_active_render_mask(uint64_t big_prime_mask, uint64_t big_only_mask,
                                                  bool shed_enabled, int batt_temp_mc, int therm_status,
                                                  bool *shed_active) {
    if (!shed_enabled || !big_only_mask) {
        if (shed_active) *shed_active = false;
        return big_prime_mask;
    }
    return eco_cpu_shed_prime_step(batt_temp_mc, therm_status, shed_active) ? big_only_mask : big_prime_mask;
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

// Computes memory-based compile worker cap from MemAvailable (MB).
// Under eco-cpu on Turnip (8 GB phones with placed heap where MemAvailable sits around 900-1050 MB),
// workers stay at 2 all the way down to 600 MB (below 640 MB) unless LARECOMP_GATE_ONE_MB overrides it.
static inline int eco_cpu_gate_mem_slots(int max_workers, uint64_t avail_mb, bool is_mali, bool eco_cpu,
                                         long env_one_mb) {
    int n = max_workers;
    if (n < 1) n = 1;
    uint64_t one_mb = is_mali ? ECO_CPU_GATE_ONE_MALI_MB : (eco_cpu ? ECO_CPU_GATE_ONE_MB : 600u);
    if (env_one_mb > 0) one_mb = (uint64_t)env_one_mb;
    if (avail_mb) {
        if (avail_mb < one_mb) n = 1;
        else if (avail_mb < 1200u && n > 2) n = 2;
    }
    return n;
}

// Caps background compiler concurrency to at most 2 workers, dropping to 1 only when battery temp >= 41.5 C,
// Android PowerManager reports SEVERE (>= 3), or fallback headroom >= 0.90 when thermal status is unavailable (< 0).
// Samsung Galaxy S22 reports PowerManager thermal == 2 (MODERATE) at ~37.8 C battery temp and noisy headroom >= 0.90
// even when cool, so MODERATE stays at 2 workers as long as battery temp < 41.5 C (with 1 C cool-down hysteresis back
// to 2 workers at <= 40.5 C and thermal < 3).
static inline int eco_cpu_compile_slots(int slots, int batt_temp_mc, int therm_status, int headroom_milli,
                                        bool *therm_throttled) {
    if (slots > ECO_CPU_MAX_COMPILE_WORKERS) slots = ECO_CPU_MAX_COMPILE_WORKERS;
    bool hot = therm_throttled ? *therm_throttled : false;
    bool hit_temp = batt_temp_mc >= ECO_CPU_THERM_DROP_MC;
    bool hit_pm = therm_status >= ECO_CPU_THERM_STATUS_DROP ||
                  (therm_status < 0 && headroom_milli >= ECO_CPU_HEADROOM_DROP_MILLI);
    if (!hot) {
        if (hit_temp || hit_pm) hot = true;
    } else {
        bool cool_temp = batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_THERM_COOL_MC;
        bool cool_pm = therm_status >= 0 ? (therm_status < ECO_CPU_THERM_STATUS_DROP)
                                         : (headroom_milli < 0 || headroom_milli <= ECO_CPU_HEADROOM_COOL_MILLI);
        if (cool_temp && cool_pm) hot = false;
    }
    if (therm_throttled) *therm_throttled = hot;
    if (hot && slots > 1) slots = 1;
    if (slots < 1) slots = 1;
    return slots;
}
