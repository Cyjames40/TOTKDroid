// Thermal-efficient CPU cluster selection & background shader compiler throttling policy (LARECOMP_ECO_CPU).
// Pure header shared by runtime/platform/android.c, runtime/nvn/vulkan/exec.c, and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    ECO_CPU_MAX_COMPILE_WORKERS = 2,
    ECO_CPU_GATE_ONE_MB = 700,           // Turnip MemAvailable floor for 2->1 under eco-cpu (700 MB; Mali stays 300 MB)
    ECO_CPU_LOAD_GATE_ONE_MB = 1000,     // p15: loading-screen MemAvailable floor (1000 MB) / !world_back throttles to 1 worker
    ECO_CPU_LOAD_SETTLE_FRAMES = 90,     // p19: ~3 s at 30 fps world-frame settle window for post-load Scudo M_PURGE_ALL
    ECO_CPU_LOAD_SETTLE_MS = 3000,       // p19: ~3 s wall-clock settle after [synclag] on for single post-load Scudo purge
    ECO_CPU_GATE_ONE_MALI_MB = 300,
    ECO_CPU_THERM_DROP_MC = 42000,       // drop background compiler concurrency to 1 worker at >= 42.0 C battery
    ECO_CPU_THERM_COOL_MC = 41000,       // 1 C cool-down hysteresis before returning to 2 workers
    ECO_CPU_THERM_STATUS_DROP = 4,       // Android PowerManager THERMAL_STATUS_CRITICAL (4); S22 reports SEVERE (3) at ~38 C
    ECO_CPU_HEADROOM_DROP_MILLI = 900,   // fallback headroom trip when PowerManager thermal status is unavailable
    ECO_CPU_HEADROOM_COOL_MILLI = 800,   // hysteresis cool-down for thermal headroom (<= 0.80)
    ECO_CPU_SHED_PRIME_TEMP_MC = 42000,  // p24: shed Prime core on render thread (0xF0 -> 0x70) ONLY at >= 42.0 C battery
    ECO_CPU_SHED_PRIME_COOL_MC = 40500,  // p24: 1.5 C cool-down hysteresis before restoring Prime core (<= 40.5 C)
    ECO_CPU_SHED_PRIME_STATUS = 4,       // p24: Android PowerManager THERMAL_STATUS_CRITICAL (4) sheds Prime; <= 3 & <= 40.5 C restores
    ECO_CPU_DRS_WARM_TEMP_MC = 38500,    // legacy single-threshold warm DRS trigger (>= 38.5 C)
    ECO_CPU_DRS_COOL_TEMP_MC = 37500,    // legacy 1 C cool-down hysteresis (<= 37.5 C)
    ECO_CPU_DRS_MID_TEMP_MC = 39000,     // p11 stepped DRS ceiling: 1.00x -> 0.90x at >= 39.0 C battery
    ECO_CPU_DRS_MID_COOL_MC = 37800,     // 1.2 C cool-down hysteresis before restoring 1.00x (<= 37.8 C)
    ECO_CPU_DRS_HOT_TEMP_MC = 41500,     // p11 stepped DRS ceiling: 0.90x -> 0.80x at >= 41.5 C battery or thermal >= 3
    ECO_CPU_DRS_HOT_COOL_MC = 40300,     // 1.2 C cool-down hysteresis before returning 0.80x -> 0.90x (<= 40.3 C)
    ECO_CPU_DRS_WARM_STATUS = 3,         // Android PowerManager THERMAL_STATUS_SEVERE (>= 3) triggers 0.80x ceiling
    ECO_CPU_DRS_MID_SCALE_MILLI = 900,   // 0.90x warm ceiling tier
    ECO_CPU_DRS_MIN_SCALE_MILLI = 800,   // 0.80x hot minimum DRS tier (75% * 0.80 = 60%, never blurry 50%)
    ECO_CPU_DRS_HOLD_FRAMES = 180,       // >= 180 frames (~6 s at 30 fps) minimum hold between ANY DRS scale switches
    ECO_CPU_DRS_HOLD_NS_MS = 4000,       // >= 4.0 s wall-clock minimum hold (never > 1 tier switch per 4 seconds)
    ECO_CPU_DRS_STEP_COOLDOWN_FRAMES = 300, // ~10 s legacy symmetric hold on rt_dynres_tier
    ECO_CPU_GUEST_WORKER_MIN_PRIO = 48,  // Horizon/Switch thread priority >= 48 (lower priority = higher number) pinned off Prime
    ECO_CPU_GUEST_WORKER_MAX_RAM_GB = 10, // apply low-priority guest worker Prime-offload on <10 GB Android devices
};

static inline bool eco_cpu_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// LARECOMP_ECO_SHED_PRIME (default 1): under LARECOMP_ECO_CPU=1, dynamically sheds the Prime core from the render
// thread (0xF0 -> 0x70 on S22) ONLY once battery >= 42.0 C or thermal >= 4, restoring 0xF0 at <= 40.5 C and thermal <= 3.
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

// Hysteresis state machine for thermal Prime-core shedding on the render thread (p24):
//   - Cool / S22 thermal 3 below 42.0 C (< 42.0 C and thermal <= 3): returns false -> keep Big+Prime (0xF0).
//   - Hot (batt >= 42.0 C or thermal >= 4): transitions to true -> shed Prime, use Big-only (0x70).
//   - Recovery: returns to false (0xF0) once batt <= 40.5 C (or unavailable) AND thermal <= 3 (or unavailable).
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
// workers stay at 2 while MemAvailable >= 700 MB unless LARECOMP_GATE_ONE_MB overrides it.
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

// p16: Cold-boot-only 1-worker compiler RAM spike guard.
// During initial cold boot (!first_world_seen) on Turnip eco-cpu, throttle background shader compilation to 1 worker
// so 2 simultaneous IR3/shaderc workers do not stack on top of the 2144 MB placed heap + VMA ramp during boot.
// Once the first world frame renders (first_world_seen == true), 2 workers stay active even across >15 s menu exits
// (subject to MemAvailable >= 700 MB & batt < 42.0 C & thermal < 4).
static inline int eco_cpu_gate_mem_slots_ex(int max_workers, uint64_t avail_mb, bool is_mali, bool eco_cpu,
                                            long env_one_mb, bool first_world_seen) {
    int n = eco_cpu_gate_mem_slots(max_workers, avail_mb, is_mali, eco_cpu, env_one_mb);
    if (eco_cpu && !is_mali && !first_world_seen && n > 1) n = 1;
    return n;
}

// Caps background compiler concurrency to at most 2 workers, dropping to 1 only when battery temp >= 42.0 C,
// Android PowerManager reports CRITICAL (>= 4), or fallback headroom >= 0.90 when thermal status is unavailable (< 0).
// Samsung Galaxy S22 reports PowerManager thermal == 3 (SEVERE) as low as ~38.0 C battery temp, so thermal < 4 stays
// at 2 nice+10 non-prime workers while battery temp < 42.0 C (with 1 C cool-down hysteresis back to 2 workers at
// <= 41.0 C and thermal < 4).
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

// p28: Keep 2 background compiler workers through 42.1-42.9 C (thermal 3) while render-thread Prime shed
// stays strictly at >= 42.0 C / thermal >= 4, dropping compiler workers 2 -> 1 only at >= 43.0 C battery,
// Android PowerManager CRITICAL (>= 4), or fallback headroom >= 0.90 when thermal status is unavailable (< 0)
// (with 1 C cool-down hysteresis back to 2 workers at <= 42.0 C and thermal < 4).
enum {
    ECO_CPU_COMP_THERM_DROP_MC_P28 = 43000,
    ECO_CPU_COMP_THERM_COOL_MC_P28 = 42000,
};

static inline int eco_cpu_compile_slots_p28(int slots, int batt_temp_mc, int therm_status, int headroom_milli,
                                            bool *therm_throttled) {
    if (slots > ECO_CPU_MAX_COMPILE_WORKERS) slots = ECO_CPU_MAX_COMPILE_WORKERS;
    bool hot = therm_throttled ? *therm_throttled : false;
    bool hit_temp = batt_temp_mc >= ECO_CPU_COMP_THERM_DROP_MC_P28;
    bool hit_pm = therm_status >= ECO_CPU_THERM_STATUS_DROP ||
                  (therm_status < 0 && headroom_milli >= ECO_CPU_HEADROOM_DROP_MILLI);
    if (!hot) {
        if (hit_temp || hit_pm) hot = true;
    } else {
        bool cool_temp = batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_COMP_THERM_COOL_MC_P28;
        bool cool_pm = therm_status >= 0 ? (therm_status < ECO_CPU_THERM_STATUS_DROP)
                                         : (headroom_milli < 0 || headroom_milli <= ECO_CPU_HEADROOM_COOL_MILLI);
        if (cool_temp && cool_pm) hot = false;
    }
    if (therm_throttled) *therm_throttled = hot;
    if (hot && slots > 1) slots = 1;
    if (slots < 1) slots = 1;
    return slots;
}

// LARECOMP_THERMAL_DRS (default 0, opt-in):
//   - While cool (batt < 38.5 C and thermal <= 2): holds 1.00x of the user's 75% resolution (960x538) for full sharpness.
//   - When warm (batt >= 38.5 C or thermal >= 3): unlocks TotK's built-in 0.90x / 0.80x DRS tiers (yielding ~68%-60%
//     effective resolution, cutting GPU fragment heat by ~20-35% before Samsung clamps Adreno 730 to 220 MHz), restoring
//     the 1.00x hold once cooled to <= 37.5 C and thermal <= 2, with a symmetric 300-frame minimum hold on both upward
//     and downward tier changes.
static inline bool eco_cpu_thermal_drs_env_on(const char *env_val, bool under_10gb_android) {
    (void)under_10gb_android;
    if (env_val && *env_val) return atoi(env_val) != 0;
    return false;
}

static inline bool eco_cpu_thermal_drs_step(bool drs_enabled, int batt_temp_mc, int therm_status, bool *warm_active) {
    if (!drs_enabled) {
        if (warm_active) *warm_active = false;
        return false;
    }
    bool warm = warm_active ? *warm_active : false;
    bool hit_temp = batt_temp_mc >= ECO_CPU_DRS_WARM_TEMP_MC;
    bool hit_pm = therm_status >= ECO_CPU_DRS_WARM_STATUS;
    if (!warm) {
        if (hit_temp || hit_pm) warm = true;
    } else {
        bool cool_temp = batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_DRS_COOL_TEMP_MC;
        bool cool_pm = therm_status < 0 || therm_status < ECO_CPU_DRS_WARM_STATUS;
        if (cool_temp && cool_pm) warm = false;
    }
    if (warm_active) *warm_active = warm;
    return warm;
}

static inline float eco_cpu_thermal_drs_min_scale(bool warm_active) {
    return warm_active ? ((float)ECO_CPU_DRS_MIN_SCALE_MILLI / 1000.0f) : 1.0f;
}

// Clamps TotK's requested dynamic resolution scale float (rt_dynres_scale):
//   - full_dynres (LARECOMP_DYNRES=1): passes game_scale through untouched.
//   - Cool (!warm_active): locks to 1.00f for maximum sharpness.
//   - Warm (warm_active): allows 1.00x, 0.90x, and 0.80x native tiers, clamping anything below 0.80f to 0.80f.
static inline float eco_cpu_thermal_drs_clamp_scale(float game_scale, bool full_dynres, bool warm_active) {
    if (full_dynres) return game_scale;
    if (!warm_active) return 1.0f;
    float floor_s = eco_cpu_thermal_drs_min_scale(true);
    if (game_scale < floor_s) return floor_s;
    if (game_scale > 1.0f) return 1.0f;
    return game_scale;
}

// Decides whether TotK's dynamic resolution controller may store a new tier id (rt_dynres_tier):
//   - full_dynres (LARECOMP_DYNRES=1): allows every tier transition.
//   - Suppresses equal-scale tier-id churn (e.g. -1 <-> 0, both 1.00x) because changing the stored tier triggers a
//     1-frame scenery skip in TotK's caller.
//   - Enforces a symmetric 300-frame (~10 s) minimum hold on BOTH upward and downward tier changes so TotK never
//     oscillates between tiers or triggers repeated 1-frame scenery skips.
//   - Cool (!warm_active): only allows stepping UP toward 1.00x (want_scale > cur_scale) once the 300-frame hold elapses.
//   - Warm (warm_active): allows stepping within [0.80x, 1.00x] once the 300-frame hold elapses.
static inline bool eco_cpu_thermal_drs_allow_tier(float cur_scale, float want_scale, bool full_dynres,
                                                  bool warm_active, uint64_t now_frame, uint64_t *last_step_frame) {
    if (full_dynres) return true;
    if (want_scale >= cur_scale - 0.0005f && want_scale <= cur_scale + 0.0005f) return false;
    bool held = last_step_frame && *last_step_frame &&
                now_frame >= *last_step_frame &&
                now_frame - *last_step_frame < (uint64_t)ECO_CPU_DRS_STEP_COOLDOWN_FRAMES;
    if (!warm_active) {
        if (want_scale > cur_scale + 0.0005f) {
            if (held) return false;
            if (last_step_frame) *last_step_frame = now_frame ? now_frame : 1;
            return true;
        }
        return false;
    }
    float floor_s = eco_cpu_thermal_drs_min_scale(true);
    if (want_scale < floor_s - 0.005f) return false;
    if (held) return false;
    if (last_step_frame) *last_step_frame = now_frame ? now_frame : 1;
    return true;
}

// p11 Stepped Thermal DRS Ceiling + Anti-Ping-Pong Latch:
//   TotK's dynamic resolution controller computes its candidate scale float in w23 BEFORE/INDEPENDENTLY of
//   rt_dynres_tier's stored tier clamp, so passing game_scale straight through rt_dynres_scale() while warm caused
//   1-frame 1024x576 <-> 1280x717 ping-ponging (bloating RTs from 68 MB to 121 MB and resizing S2NFG every frame).
//   Instead, LARECOMP_THERMAL_DRS=1 steps a clean thermal ceiling with 1.2 C hysteresis:
//     - tier 0 (cool < 39.0 C, thermal < 3; cool-back <= 37.8 C): 1.00x
//     - tier 1 (warm >= 39.0 C, < 41.5 C, thermal < 3; cool-back <= 40.3 C): 0.90x
//     - tier 2 (hot  >= 41.5 C or thermal >= 3): 0.80x
//   and enforces BOTH >= 180 frames AND >= 4.0 s wall-clock hold on EVERY scale switch (zero 1-frame ping-pong,
//   zero RT bloat, zero S2NFG thrashing, and rt_dynres_tier keeps the stored tier stable so TotK never skips scenery).
typedef struct {
    int thermal_tier;         // 0 = 1.00x, 1 = 0.90x, 2 = 0.80x
    float latched_scale;      // currently active output scale (0.0f = uninitialized -> 1.00f)
    uint64_t last_switch_frame;
    uint64_t last_switch_ns;
    bool has_switched;
} EcoDrsLatch;

static inline void eco_cpu_thermal_drs_latch_reset(EcoDrsLatch *l) {
    if (!l) return;
    l->thermal_tier = 0;
    l->latched_scale = 1.0f;
    l->last_switch_frame = 0ull;
    l->last_switch_ns = 0ull;
    l->has_switched = false;
}

static inline float eco_cpu_thermal_drs_tier_scale(int tier) {
    if (tier >= 2) return (float)ECO_CPU_DRS_MIN_SCALE_MILLI / 1000.0f;
    if (tier == 1) return (float)ECO_CPU_DRS_MID_SCALE_MILLI / 1000.0f;
    return 1.0f;
}

// Updates thermal tier 0/1/2 with 1.2 C cool-down hysteresis. Returns the new tier (0, 1, or 2).
static inline int eco_cpu_thermal_drs_tier_step(bool drs_enabled, int batt_temp_mc, int therm_status, int *tier_io) {
    if (!drs_enabled) {
        if (tier_io) *tier_io = 0;
        return 0;
    }
    int cur = tier_io ? *tier_io : 0;
    if (cur < 0) cur = 0;
    if (cur > 2) cur = 2;
    bool hot_trip = (batt_temp_mc >= ECO_CPU_DRS_HOT_TEMP_MC) || (therm_status >= ECO_CPU_DRS_WARM_STATUS);
    bool warm_trip = (batt_temp_mc >= ECO_CPU_DRS_MID_TEMP_MC);
    int next = cur;
    if (hot_trip) {
        next = 2;
    } else if (cur == 2) {
        bool hot_cool = (batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_DRS_HOT_COOL_MC) &&
                        (therm_status < 0 || therm_status < ECO_CPU_DRS_WARM_STATUS);
        if (hot_cool) {
            bool mid_cool = (batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_DRS_MID_COOL_MC);
            next = mid_cool ? 0 : 1;
        }
    } else if (warm_trip) {
        next = 1;
    } else if (cur == 1) {
        bool mid_cool = (batt_temp_mc < 0 || batt_temp_mc <= ECO_CPU_DRS_MID_COOL_MC) &&
                        (therm_status < 0 || therm_status < ECO_CPU_DRS_WARM_STATUS);
        if (mid_cool) next = 0;
    }
    if (tier_io) *tier_io = next;
    return next;
}

// Resolves the stabilized output scale for rt_dynres_scale():
//   - full_dynres (LARECOMP_DYNRES=1): returns game_scale untouched.
//   - Otherwise locks to the stepped thermal ceiling (1.00x / 0.90x / 0.80x) gated by BOTH >= 180 frames
//     AND >= 4.0 s wall-clock hold since the previous scale switch (guaranteed <= 1 switch per 4 s, 0 ping-pong).
static inline float eco_cpu_thermal_drs_resolve_scale(EcoDrsLatch *l, float game_scale, bool full_dynres,
                                                      uint64_t now_frame, uint64_t now_ns) {
    if (full_dynres) return game_scale;
    if (!l) return 1.0f;
    if (l->latched_scale <= 0.0f) l->latched_scale = 1.0f;
    float target = eco_cpu_thermal_drs_tier_scale(l->thermal_tier);
    if (target >= l->latched_scale - 0.0005f && target <= l->latched_scale + 0.0005f)
        return l->latched_scale;
    if (l->has_switched) {
        bool frame_held = (now_frame >= l->last_switch_frame) &&
                          (now_frame - l->last_switch_frame < (uint64_t)ECO_CPU_DRS_HOLD_FRAMES);
        bool time_held = (now_ns >= l->last_switch_ns) &&
                         (now_ns - l->last_switch_ns < (uint64_t)ECO_CPU_DRS_HOLD_NS_MS * 1000000ull);
        if (frame_held || time_held) return l->latched_scale;
    }
    l->latched_scale = target;
    l->last_switch_frame = now_frame;
    l->last_switch_ns = now_ns;
    l->has_switched = true;
    return l->latched_scale;
}

// p16: Thermal DRS dynamic resolution scaling is disabled (always 1.00x) to keep Ultrahand / Fuse / Recall picking
// 100% pixel-exact; downscaling RS_SCENE below 1.00x still caused grabbing failures on Zonai objects.
static inline float eco_cpu_thermal_drs_scene_factor_disabled(void) {
    return 1.0f;
}

static inline double eco_cpu_thermal_drs_scene_scale(double base_hs, float drs_factor) {
    if (drs_factor <= 0.0f || drs_factor >= 0.9995f) return base_hs;
    double scaled = base_hs * (double)drs_factor;
    return scaled < 0.1 ? 0.1 : scaled;
}

// p15 Ultrahand/picking DRS controller gate:
//   In TotK 1.4.3's dynamic resolution controller (main+0x5843dc..0x5843e0 -> 0x584c3c) and its caller
//   (main+0x581b58, 0x582d04), bit 0 of [ctl + 0x148] is the game's DRS-enable flag. When bit 0 is clear,
//   TotK explicitly disables DRS (forces 1.00x and ignores [ctl + 0x134]), so thermal DRS must not override
//   the returned scale or mutate [ctl + 0x134].
static inline bool eco_cpu_thermal_drs_ctl_enabled(uint32_t ctl_flags) {
    return (ctl_flags & 1u) != 0u;
}

// p14 Ultrahand/picking DRS tier synchronization:
//   Selects the TotK DRS controller tier ID ([x19 + 0x134]) that matches EcoDrsLatch's active latched_scale
//   (1.00x -> -1/0, 0.90x -> matching 0.90 tier node, 0.80x -> matching 0.80 tier node).
//   Pinning [x19 + 0x134] at -1 (1.00x) while returning 0.80f from rt_dynres_scale() desynchronized TotK's internal
//   DRS tier from the actual rendered scene RT size, breaking Ultrahand / Recall / Fuse / Camera screen-space picking.
//   Rules:
//     1. If cur_id already maps to latched_scale (within 0.005f), keep cur_id unchanged (0 tier-ID churn).
//     2. Else if want_id maps to latched_scale (within 0.005f), take want_id directly.
//     3. Else if latched_scale >= 0.995f, return 0xffffffffu (-1: native 1.00x).
//     4. Else pick the tier in tier_ids[0..ntiers) whose tier_scales[i] is closest to latched_scale (within 0.025f).
//     5. If no entry matches (e.g. empty/uninitialized list), preserve cur_id safely.
static inline uint32_t eco_cpu_thermal_drs_select_tier_id(float latched_scale, uint32_t cur_id, float cur_scale,
                                                          uint32_t want_id, float want_scale,
                                                          const uint32_t *tier_ids, const float *tier_scales,
                                                          int ntiers) {
    if (latched_scale <= 0.0f) latched_scale = 1.0f;
    float d_cur = cur_scale - latched_scale;
    if (d_cur < 0.0f) d_cur = -d_cur;
    if (d_cur <= 0.005f) return cur_id;

    float d_want = want_scale - latched_scale;
    if (d_want < 0.0f) d_want = -d_want;
    if (d_want <= 0.005f) return want_id;

    if (latched_scale >= 0.995f) return 0xffffffffu;

    if (tier_ids && tier_scales && ntiers > 0) {
        int best = -1;
        float best_d = 0.0251f;
        for (int i = 0; i < ntiers; i++) {
            float d = tier_scales[i] - latched_scale;
            if (d < 0.0f) d = -d;
            if (d < best_d - 1e-5f || (d <= best_d + 1e-5f && best >= 0 && tier_ids[i] > tier_ids[best])) {
                best_d = d;
                best = i;
            }
        }
        if (best >= 0) return tier_ids[best];
    }
    return cur_id;
}

// LARECOMP_ECO_GUEST_WORKERS (default 1): keeps low-priority background Switch guest worker threads (prio >= 48)
// off the 3.0 GHz Prime core (non-Prime mask 0x7F on S22: Little + 3x Big) on <10 GB Android devices with a Prime
// cluster, leaving high-priority main/game threads (prio < 48) unrestricted for full 30 FPS responsiveness.
static inline bool eco_cpu_guest_workers_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

static inline bool eco_cpu_guest_worker_should_pin(bool env_on, bool eco_cpu_on, uint64_t total_ram_bytes,
                                                   uint64_t non_prime_mask, int guest_prio) {
    if (!env_on || !eco_cpu_on || !non_prime_mask) return false;
    if (!total_ram_bytes || total_ram_bytes >= ((uint64_t)ECO_CPU_GUEST_WORKER_MAX_RAM_GB << 30)) return false;
    return guest_prio >= ECO_CPU_GUEST_WORKER_MIN_PRIO;
}

// p26: Uncapped CPU clock-cap drop logging (replaces hard nlog < 40 cutoff that went silent after ~100 s):
//   - First 24 logs fire on every cap change.
//   - After 24 logs, rate-limited to at most once every 5 s whenever any cluster cap drops below 2000 MHz
//     OR changes significantly (>= 200 MHz delta from last logged cap).
enum {
    ECO_CPU_CLK_LOG_BURST_CAP_P26 = 24,
    ECO_CPU_CLK_LOG_RATE_LIMIT_NS_P26 = 5000000000ull,
    ECO_CPU_CLK_LOG_DROP_KHZ_P26 = 2000000L,
    ECO_CPU_CLK_LOG_SIG_DELTA_KHZ_P26 = 200000L,
};

static inline bool eco_cpu_clock_cap_should_log_p26(long low_khz, long best_khz,
                                                    long last_logged_low_khz, long last_logged_best_khz,
                                                    int nlog, uint64_t now_ns, uint64_t last_log_ns) {
    if (low_khz == last_logged_low_khz && best_khz == last_logged_best_khz) return false;
    if (nlog < (int)ECO_CPU_CLK_LOG_BURST_CAP_P26) return true;
    if (last_log_ns && now_ns >= last_log_ns &&
        (now_ns - last_log_ns) < (uint64_t)ECO_CPU_CLK_LOG_RATE_LIMIT_NS_P26)
        return false;
    bool below_2ghz = (best_khz > 0 && best_khz < (long)ECO_CPU_CLK_LOG_DROP_KHZ_P26) ||
                      (low_khz > 0 && low_khz < (long)ECO_CPU_CLK_LOG_DROP_KHZ_P26);
    long db = best_khz - last_logged_best_khz;
    if (db < 0) db = -db;
    long dl = low_khz - last_logged_low_khz;
    if (dl < 0) dl = -dl;
    bool sig_change = db >= (long)ECO_CPU_CLK_LOG_SIG_DELTA_KHZ_P26 ||
                      dl >= (long)ECO_CPU_CLK_LOG_SIG_DELTA_KHZ_P26;
    return below_2ghz || sig_change;
}
