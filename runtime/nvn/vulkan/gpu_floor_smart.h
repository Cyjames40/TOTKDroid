// GPU-bound-only gating & thermal ceiling state machine for gpu_floor.c mode auto (LARECOMP_GPUFLOOR_SMART).
// Pure header shared by runtime/nvn/vulkan/gpu_floor.c and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    GPUFLOOR_GW_ENTER_PCT = 10u,          // gentle floor recovery when recent GPU wait >= 10% (prevents 285-317 MHz stalls)
    GPUFLOOR_GW_EXIT_PCT = 5u,            // drop to floor 0 once GPU wait < 5% (CPU-bound) ...
    GPUFLOOR_GW_EXIT_WINDOWS = 2u,        // ... for 2 consecutive windows (~1.0 s hysteresis)
    GPUFLOOR_DEFAULT_MAX_TEMP_MC = 43000, // 43.0 C default hard battery/chassis thermal ceiling (millidegrees C)
    GPUFLOOR_THERM3_MAX_BATT_MC = 42500,  // 42.5 C battery cap allowing gentle floor recovery at thermal 3 when gpuwait >= 10%
    GPUFLOOR_TEMP_HYST_MC = 2000,         // 2.0 C cool-down hysteresis before re-allowing floor
    GPUFLOOR_THERM_STATUS_SOFT = 3,       // Android PowerManager THERMAL_STATUS_SEVERE (3): allowed while batt < 42.5 C
    GPUFLOOR_THERM_STATUS_HOT = 4,        // Android PowerManager THERMAL_STATUS_CRITICAL (4): always hard-disable
    GPUFLOOR_HEADROOM_HOT_MILLI = 1000,   // PowerManager thermal headroom >= 1.00 (fallback when batt temp unavailable)
    GPUFLOOR_HEADROOM_COOL_MILLI = 850,   // hysteresis cool-down for thermal headroom fallback (<= 0.85)
    GPUFLOOR_AUTO_WINDOW = 20u,           // frames per Auto deadline-miss evaluation window
    GPUFLOOR_AUTO_MISS_TRIG = 6u,         // missed frames in window needed to request floor boost
    GPUFLOOR_AUTO_HOLD_MIN = 300u,        // initial floor hold duration (frames)
    GPUFLOOR_AUTO_HOLD_MAX = 4800u,       // max backoff hold duration (frames)
    GPUFLOOR_AUTO_RECENT_FRAMES = 30u,    // carry recent bad-window signal across smart-gate transitions
    GPUFLOOR_SUST_GW_PCT = 15u,           // p16/p17: sustained gpuwait >= 15% blind-spot threshold (catches 350 MHz 45-55 ms stalls)
    GPUFLOOR_SUST_MAX_BATT_MC = 42000,    // p17: < 42.0 C battery ceiling (fixes S22 thermal 3 blind spot; hard cap stays 42.5 C at T3 / 43.0 C / T4)
    GPUFLOOR_SUST_WINDOW = 75u,           // p16/p17: ~2.5 s slow rolling window (75 frames at 30 fps)
    GPUFLOOR_SUST_MISS_TRIG = 3u,         // p16/p17: >= 3 misses in ~2.5 s with gpuwait >= 15% triggers floor 1
};

#define GPUFLOOR_GW_WINDOW_NS 500000000ull  // 500 ms measurement window

// Parses LARECOMP_GPUFLOOR_MAX_TEMP: accepts either Celsius (1..200 -> *1000 mC) or millidegrees (>200).
// <= 0 disables the thermal ceiling; NULL/empty returns default_mc.
static inline int gpufloor_parse_max_temp_mc(const char *env_val, int default_mc) {
    if (!env_val || !*env_val) return default_mc;
    char *end = NULL;
    long v = strtol(env_val, &end, 10);
    if (end == env_val) return default_mc;
    if (v <= 0) return 0;
    if (v <= 200) return (int)(v * 1000L);
    if (v > 200000) return 200000;
    return (int)v;
}

typedef struct {
    uint64_t win_start_ns;
    uint64_t win_start_wait_ns;
    unsigned gpuwait_pct;    // most recent 500 ms window GPU wait percentage (0..100)
    unsigned low_streak;     // consecutive windows below GPUFLOOR_GW_EXIT_PCT
    bool gpu_bound;          // hysteresis-filtered GPU-bound pressure state
    bool temp_hot;           // hysteresis-filtered thermal ceiling exceeded state
} GpuFloorSmart;

// Updates rolling GPU-wait percentage and battery/PowerManager thermal ceiling hysteresis.
// batt_temp_mc: battery/chassis temperature in millidegrees C (< 0 if unavailable).
// therm_status: Android PowerManager thermal status (< 0 if unavailable, 3 = SEVERE).
// headroom_milli: Android PowerManager thermal headroom * 1000 (< 0 if unavailable, 1000 = 1.0).
// max_temp_mc: battery ceiling in millidegrees C (<= 0 disables thermal ceiling completely).
// Returns true when gpu_bound or temp_hot changes state.
static inline bool gpufloor_smart_update(GpuFloorSmart *s, uint64_t now_ns, uint64_t cum_wait_ns, int batt_temp_mc,
                                         int therm_status, int headroom_milli, int max_temp_mc) {
    if (!s) return false;
    bool prev_gb = s->gpu_bound;
    bool prev_hot = s->temp_hot;

    if (!s->win_start_ns) {
        s->win_start_ns = now_ns;
        s->win_start_wait_ns = cum_wait_ns;
    } else if (now_ns >= s->win_start_ns && now_ns - s->win_start_ns >= GPUFLOOR_GW_WINDOW_NS) {
        uint64_t dt = now_ns - s->win_start_ns;
        uint64_t dw = cum_wait_ns >= s->win_start_wait_ns ? cum_wait_ns - s->win_start_wait_ns : 0;
        unsigned pct = dt ? (unsigned)((dw * 100ull) / dt) : 0u;
        if (pct > 100u) pct = 100u;
        s->gpuwait_pct = pct;
        s->win_start_ns = now_ns;
        s->win_start_wait_ns = cum_wait_ns;

        if (pct >= GPUFLOOR_GW_ENTER_PCT) {
            s->gpu_bound = true;
            s->low_streak = 0;
        } else if (pct < GPUFLOOR_GW_EXIT_PCT) {
            if (s->gpu_bound && ++s->low_streak >= GPUFLOOR_GW_EXIT_WINDOWS) {
                s->gpu_bound = false;
                s->low_streak = 0;
            }
        } else {
            s->low_streak = 0;  // deadband [8%, 15%): hold current state without oscillating
        }
    }

    if (max_temp_mc <= 0) {
        s->temp_hot = false;
    } else {
        int therm3_cap_mc = max_temp_mc < GPUFLOOR_THERM3_MAX_BATT_MC ? max_temp_mc : GPUFLOOR_THERM3_MAX_BATT_MC;
        bool hard_temp = batt_temp_mc >= max_temp_mc;
        bool hard_pm = therm_status >= GPUFLOOR_THERM_STATUS_HOT;
        // When real battery temperature is available (batt_temp_mc >= 0), headroom_milli (which S22 PowerManager
        // reports as 1.00 even at 39.6 C) must NEVER override the batt < 42.5 C && thermal <= 3 recovery rule:
        //   - Hard-disable at thermal >= 4 (CRITICAL) or batt >= max_temp_mc (43.0 C).
        //   - At thermal 3 (SEVERE), allow floor recovery while batt < 42.5 C; gate off once batt >= 42.5 C.
        //   - Only fall back to headroom_milli >= 1000 when battery temperature is unavailable (batt_temp_mc < 0).
        bool soft_hot = batt_temp_mc >= 0
                            ? (therm_status >= GPUFLOOR_THERM_STATUS_SOFT && batt_temp_mc >= therm3_cap_mc)
                            : (therm_status >= GPUFLOOR_THERM_STATUS_SOFT ||
                               headroom_milli >= GPUFLOOR_HEADROOM_HOT_MILLI);
        if (!s->temp_hot) {
            if (hard_temp || hard_pm || soft_hot) s->temp_hot = true;
        } else {
            int cool_mc = max_temp_mc > GPUFLOOR_TEMP_HYST_MC ? max_temp_mc - GPUFLOOR_TEMP_HYST_MC : 0;
            int therm3_cool_mc = therm3_cap_mc > GPUFLOOR_TEMP_HYST_MC ? therm3_cap_mc - GPUFLOOR_TEMP_HYST_MC : 0;
            bool cool_hard = (batt_temp_mc < 0 || batt_temp_mc <= cool_mc) &&
                             (therm_status < 0 || therm_status < GPUFLOOR_THERM_STATUS_HOT);
            bool cool_soft = batt_temp_mc >= 0
                                 ? (therm_status < GPUFLOOR_THERM_STATUS_SOFT || batt_temp_mc <= therm3_cool_mc)
                                 : (therm_status < GPUFLOOR_THERM_STATUS_SOFT &&
                                    (headroom_milli < 0 || headroom_milli <= GPUFLOOR_HEADROOM_COOL_MILLI));
            if (cool_hard && cool_soft) s->temp_hot = false;
        }
    }

    return s->gpu_bound != prev_gb || s->temp_hot != prev_hot;
}

static inline bool gpufloor_smart_allow_auto(const GpuFloorSmart *s) {
    return s && s->gpu_bound && !s->temp_hot;
}

// p17: Allow sustained-gpuwait miss trigger when gpuwait >= 15% AND batt < 42.0 C && thermal <= 3
// (S22 reports thermal 3 starting around 38.5-39 C; gpufloor_smart_allow_auto still hard-blocks at batt >= 42.5 C
// at thermal 3, batt >= 43.0 C, or thermal >= 4).
static inline bool gpufloor_smart_allow_sustained_gw(const GpuFloorSmart *s, int batt_temp_mc, int therm_status) {
    if (!gpufloor_smart_allow_auto(s)) return false;
    if (s->gpuwait_pct < GPUFLOOR_SUST_GW_PCT) return false;
    if (batt_temp_mc >= 0 && batt_temp_mc >= GPUFLOOR_SUST_MAX_BATT_MC) return false;
    if (therm_status >= GPUFLOOR_THERM_STATUS_HOT) return false;
    return true;
}

typedef struct {
    uint64_t hold_until;
    uint64_t dropped_at;
    uint64_t hold;              // 0 -> initialized to GPUFLOOR_AUTO_HOLD_MIN
    uint64_t misses_total;      // all missed deadlines in mode auto (always counted, even when gated off)
    uint64_t recent_bad_until;  // frame until which recent miss pressure can trigger boost immediately
    unsigned win_n;
    unsigned win_miss;
    unsigned sust_n;            // p16: slow ~2.5 s window frame counter for sustained-gpuwait blind-spot fix
    unsigned sust_miss;         // p16: misses accumulated in slow ~2.5 s window
    bool boost;
} GpuFloorAuto;

static inline void gpufloor_auto_reset_active(GpuFloorAuto *a) {
    if (!a) return;
    a->boost = false;
    a->win_n = 0;
    a->win_miss = 0;
    a->sust_n = 0;
    a->sust_miss = 0;
    a->recent_bad_until = 0;
}

// Advances mode Auto missed-frame tracking and applies the smart gate (auto_allow) plus optional sustained-gpuwait
// trigger (sust_gw_allow: gpuwait >= 15% & batt < 42.0 C & thermal <= 3 & >= 3 misses in 75-frame / ~2.5 s window).
static inline bool gpufloor_auto_step_ex(GpuFloorAuto *a, uint64_t frame, uint64_t dt_ns, uint64_t period_ns,
                                         bool auto_allow, bool sust_gw_allow) {
    if (!a) return false;
    if (!a->hold) a->hold = GPUFLOOR_AUTO_HOLD_MIN;

    if (dt_ns > 0 && period_ns > 0) {
        bool miss = dt_ns > period_ns + period_ns / 8 && dt_ns < 250000000ull;
        a->win_n++;
        a->sust_n++;
        if (miss) {
            a->win_miss++;
            a->sust_miss++;
            a->misses_total++;
        }
        if (a->win_miss >= GPUFLOOR_AUTO_MISS_TRIG) {
            a->recent_bad_until = frame + GPUFLOOR_AUTO_RECENT_FRAMES;
        }
        if (sust_gw_allow && a->sust_miss >= GPUFLOOR_SUST_MISS_TRIG) {
            a->recent_bad_until = frame + GPUFLOOR_AUTO_RECENT_FRAMES;
        }
        if (a->win_n >= GPUFLOOR_AUTO_WINDOW) {
            if (a->win_miss >= GPUFLOOR_AUTO_MISS_TRIG)
                a->recent_bad_until = frame + GPUFLOOR_AUTO_RECENT_FRAMES;
            if (a->boost && a->win_miss && auto_allow)
                a->hold_until = frame + a->hold;  // still missing: extend hold
            a->win_n = 0;
            a->win_miss = 0;
        }
        if (a->sust_n >= GPUFLOOR_SUST_WINDOW) {
            if (sust_gw_allow && a->sust_miss >= GPUFLOOR_SUST_MISS_TRIG)
                a->recent_bad_until = frame + GPUFLOOR_AUTO_RECENT_FRAMES;
            a->sust_n = 0;
            a->sust_miss = 0;
        }
    }

    if (!auto_allow) {
        // CPU-bound or over thermal ceiling: drop floor 0 cleanly without wiping miss tracking or escalating backoff.
        a->boost = false;
        return false;
    }

    if (!a->boost && a->recent_bad_until && frame <= a->recent_bad_until) {
        if (a->dropped_at && frame >= a->dropped_at && frame - a->dropped_at < GPUFLOOR_AUTO_HOLD_MIN &&
            a->hold < GPUFLOOR_AUTO_HOLD_MAX) {
            a->hold *= 2;  // the previous release did not hold
        } else if (!a->dropped_at || frame < a->dropped_at || frame - a->dropped_at >= GPUFLOOR_AUTO_HOLD_MIN) {
            a->hold = GPUFLOOR_AUTO_HOLD_MIN;
        }
        a->boost = true;
        a->hold_until = frame + a->hold;
        a->recent_bad_until = 0;
        a->win_n = 0;
        a->win_miss = 0;
        a->sust_n = 0;
        a->sust_miss = 0;
    } else if (a->boost && frame >= a->hold_until) {
        if (a->win_miss > 0 || (sust_gw_allow && a->sust_miss >= GPUFLOOR_SUST_MISS_TRIG)) {
            a->hold_until = frame + a->hold;
        } else {
            a->boost = false;
            a->dropped_at = frame;
            a->recent_bad_until = 0;
        }
    }

    return a->boost;
}

static inline bool gpufloor_auto_step(GpuFloorAuto *a, uint64_t frame, uint64_t dt_ns, uint64_t period_ns,
                                      bool auto_allow) {
    return gpufloor_auto_step_ex(a, frame, dt_ns, period_ns, auto_allow, false);
}
