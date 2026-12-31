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
    GPUFLOOR_THERM3_MAX_BATT_MC = 41800,  // p18: 41.8 C battery cap at thermal 3 (stops heating before S22's 42.4 C cliff)
    GPUFLOOR_TEMP_HYST_MC = 2000,         // 2.0 C cool-down hysteresis before re-allowing floor
    GPUFLOOR_THERM_STATUS_SOFT = 3,       // Android PowerManager THERMAL_STATUS_SEVERE (3): allowed while batt < 41.8 C
    GPUFLOOR_THERM_STATUS_HOT = 4,        // Android PowerManager THERMAL_STATUS_CRITICAL (4): always hard-disable
    GPUFLOOR_HEADROOM_HOT_MILLI = 1000,   // PowerManager thermal headroom >= 1.00 (fallback when batt temp unavailable)
    GPUFLOOR_HEADROOM_COOL_MILLI = 850,   // hysteresis cool-down for thermal headroom fallback (<= 0.85)
    GPUFLOOR_AUTO_WINDOW = 20u,           // frames per Auto deadline-miss evaluation window
    GPUFLOOR_AUTO_MISS_TRIG = 6u,         // missed frames in window needed to request floor boost
    GPUFLOOR_AUTO_HOLD_MIN = 300u,        // initial floor hold duration (frames)
    GPUFLOOR_AUTO_HOLD_MAX = 4800u,       // max backoff hold duration (frames)
    GPUFLOOR_AUTO_RECENT_FRAMES = 30u,    // carry recent bad-window signal across smart-gate transitions
    GPUFLOOR_SUST_GW_PCT = 15u,           // p16/p17: sustained gpuwait >= 15% blind-spot threshold (catches 350 MHz 45-55 ms stalls)
    GPUFLOOR_SUST_MAX_BATT_MC = 41200,    // p18: < 41.2 C battery ceiling for sustained-gpuwait trigger (hard cap 41.8 C at T3 / 43.0 C / T4)
    GPUFLOOR_SUST_WINDOW = 75u,           // p16/p17: ~2.5 s slow rolling window (75 frames at 30 fps)
    GPUFLOOR_SUST_MISS_TRIG = 3u,         // p16/p17: >= 3 misses in ~2.5 s with gpuwait >= 15% triggers floor 1

    // p18: Thermal-clamp gpufloor duty-cycle, OS thermal-clamp (<= 285 MHz) detector, and adaptive beat period
    GPUFLOOR_THERM3_HYST_MC = 1000,          // p18: 1.0 C recovery hysteresis at thermal 3 (41.8 C -> 40.8 C)
    GPUFLOOR_CLAMP_WARM_BATT_MC = 40500,     // p18: >= 40.5 C (or thermal >= 3) enters bounded warm burst duty-cycle
    GPUFLOOR_CLAMP_HOLD_FRAMES = 180u,       // p18: ~6 s bounded floor-1 burst while warm/thermal-3
    GPUFLOOR_CLAMP_MAX_CONT_FRAMES = 300u,   // p18: ~10 s hard cap on continuous floor-1 burst while warm/thermal-3
    GPUFLOOR_CLAMP_BREATH_FRAMES = 90u,      // p18: ~3 s mandatory cool-off breath after a bounded warm burst
    GPUFLOOR_SEVERE_GW_PCT = 25u,            // p18: >= 25% gpuwait rescue burst in the 41.2..41.7 C thermal-3 band
    GPUFLOOR_CLAMP_RESCUE_HOLD_FRAMES = 120u,// p18: ~4 s short rescue burst in the 41.2..41.7 C band
    GPUFLOOR_CLAMP_RESCUE_BREATH_FRAMES = 120u, // p18: ~4 s cool-off breath after a 41.2..41.7 C rescue burst
    GPUFLOOR_OS_CLAMP_MHZ = 285,             // p18: observed KGSL clock <= 285 MHz while thermal >= 3 -> OS-clamped (e.g. Samsung 220 MHz)
    GPUFLOOR_OS_CLAMP_MIN_BEATS = 200u,      // p18: >= 200 beats (or >= 2 s continuous) stuck <= 285 MHz triggers os_clamp backoff
    GPUFLOOR_CLAMP_STUCK_MHZ = 285,          // alias for GPUFLOOR_OS_CLAMP_MHZ
    GPUFLOOR_CLAMP_RELEASE_MHZ = 450,        // p18: kernel max_freq >= 450 MHz clears os_clamp backoff early
    GPUFLOOR_CLAMP_COOL_EXIT_MC = 39500,     // p18: battery <= 39.5 C & thermal < 3 clears os_clamp backoff early
    GPUFLOOR_BEAT_COOL_MS = 8,               // p18: default 8 ms KGSL beat when cool
    GPUFLOOR_BEAT_WARM_MS = 10,              // p18: 10 ms KGSL beat when warm/thermal-3 (still ~200 beats / 2 s, 8x under ~80 ms collapse)
};

#define GPUFLOOR_GW_WINDOW_NS 500000000ull        // 500 ms measurement window
#define GPUFLOOR_OS_CLAMP_MIN_NS 2000000000ull    // p18: >= 2 s continuous floor >= 1 stuck <= 285 MHz -> os_clamp
#define GPUFLOOR_OS_CLAMP_BACKOFF_NS 20000000000ull // p18: 20 s hold-off once OS thermal clamp (<= 285 MHz) is detected
#define GPUFLOOR_CLAMP_BACKOFF_NS GPUFLOOR_OS_CLAMP_BACKOFF_NS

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
    bool hard_hot;           // p18: true when temp_hot tripped by hard ceiling (>= max_temp_mc or thermal >= 4)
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

// ---- p18: Thermal-clamp gpufloor state machine ----
// Prevents Samsung S22 thermal-3 runaway (818 MHz continuous hold driving straight into 42.5 C / 220 MHz cliff),
// detects kernel/thermal-daemon GPU clock clamps (cur_freq/max_freq <= 380 MHz), uses 1.0 C hysteresis for the soft
// thermal-3 ceiling (42.5 C -> 41.5 C instead of permanent 40.5 C lockout), bounds warm holds + cool-off breaths,
// covers the 42.0..42.4 C severe-gpuwait (>= 25%) band with short rescue bursts, relaxes warm KGSL beat cadence to
// 20 ms, and guards manual mode On against hard >= 43.0 C / thermal-4 overheat.

static inline bool gpufloor_smart_update_p18(GpuFloorSmart *s, uint64_t now_ns, uint64_t cum_wait_ns, int batt_temp_mc,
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
            s->low_streak = 0;
        }
    }

    if (max_temp_mc <= 0) {
        s->temp_hot = false;
        s->hard_hot = false;
    } else {
        int therm3_cap_mc = max_temp_mc < GPUFLOOR_THERM3_MAX_BATT_MC ? max_temp_mc : GPUFLOOR_THERM3_MAX_BATT_MC;
        bool hard_temp = batt_temp_mc >= max_temp_mc;
        bool hard_pm = therm_status >= GPUFLOOR_THERM_STATUS_HOT;
        bool soft_hot = batt_temp_mc >= 0
                            ? (therm_status >= GPUFLOOR_THERM_STATUS_SOFT && batt_temp_mc >= therm3_cap_mc)
                            : (therm_status >= GPUFLOOR_THERM_STATUS_SOFT ||
                               headroom_milli >= GPUFLOOR_HEADROOM_HOT_MILLI);
        if (!s->temp_hot) {
            if (hard_temp || hard_pm) {
                s->temp_hot = true;
                s->hard_hot = true;
            } else if (soft_hot) {
                s->temp_hot = true;
                s->hard_hot = false;
            }
        } else {
            if (hard_temp || hard_pm) s->hard_hot = true;
            // Hard ceiling keeps 2.0 C hysteresis (43.0 -> 41.0 C), while soft thermal-3 ceiling uses 1.0 C
            // hysteresis (42.5 -> 41.5 C) so brief 42.5 C peaks don't permanently lock out floor on S22.
            int cool_mc = max_temp_mc > GPUFLOOR_TEMP_HYST_MC ? max_temp_mc - GPUFLOOR_TEMP_HYST_MC : 0;
            int therm3_cool_mc = therm3_cap_mc > GPUFLOOR_THERM3_HYST_MC ? therm3_cap_mc - GPUFLOOR_THERM3_HYST_MC : 0;
            bool cool_hard = s->hard_hot
                                 ? ((batt_temp_mc < 0 || batt_temp_mc <= cool_mc) &&
                                    (therm_status < 0 || therm_status < GPUFLOOR_THERM_STATUS_HOT))
                                 : ((batt_temp_mc < 0 || batt_temp_mc < max_temp_mc) &&
                                    (therm_status < 0 || therm_status < GPUFLOOR_THERM_STATUS_HOT));
            bool cool_soft = batt_temp_mc >= 0
                                 ? (therm_status < GPUFLOOR_THERM_STATUS_SOFT || batt_temp_mc <= therm3_cool_mc)
                                 : (therm_status < GPUFLOOR_THERM_STATUS_SOFT &&
                                    (headroom_milli < 0 || headroom_milli <= GPUFLOOR_HEADROOM_COOL_MILLI));
            if (cool_hard && cool_soft) {
                s->temp_hot = false;
                s->hard_hot = false;
            }
        }
    }

    return s->gpu_bound != prev_gb || s->temp_hot != prev_hot;
}

static inline bool gpufloor_is_warm_zone(int batt_temp_mc, int therm_status) {
    return therm_status >= GPUFLOOR_THERM_STATUS_SOFT ||
           (batt_temp_mc >= 0 && batt_temp_mc >= GPUFLOOR_CLAMP_WARM_BATT_MC);
}

// p18: Allows short rescue burst in the 42.0..42.4 C thermal-3 band when GPU wait is severely elevated (>= 25%).
static inline bool gpufloor_smart_allow_severe_gw(const GpuFloorSmart *s, int batt_temp_mc, int therm_status) {
    if (!gpufloor_smart_allow_auto(s)) return false;
    if (s->gpuwait_pct < GPUFLOOR_SEVERE_GW_PCT) return false;
    if (therm_status >= GPUFLOOR_THERM_STATUS_HOT) return false;
    if (batt_temp_mc >= 0 && batt_temp_mc >= GPUFLOOR_THERM3_MAX_BATT_MC) return false;
    return true;
}

typedef struct {
    uint64_t clamp_start_ns;    // start timestamp of continuous floor >= 1 stuck <= 285 MHz at thermal >= 3
    uint64_t clamp_start_beats; // beat_count when continuous low-clock clamp streak began
    uint64_t backoff_until_ns;  // wall-clock deadline for 20 s os_clamp cool-down backoff
    uint64_t burst_start_frame; // frame when current warm/thermal-3 floor-1 burst started (0 = inactive)
    uint64_t breath_until_frame;// frame until which warm/thermal-3 cool-off breath holds floor 0
    unsigned clamp_samples;     // consecutive samples observing cur_mhz <= 285 while floor=1 & thermal>=3
    bool clock_clamped;         // true while OS thermal-clamp (gated=os_clamp) 20 s backoff is active
    bool rescue_burst;          // true if current warm burst is a short 41.2..41.7 C rescue burst
    bool mode1_hard_hot;        // hysteresis state for manual mode On hard overheat protection
} GpuFloorClamp;

static inline void gpufloor_clamp_reset_burst(GpuFloorClamp *c) {
    if (!c) return;
    c->burst_start_frame = 0;
    c->rescue_burst = false;
}

// Updates OS GPU thermal-clamp detector (gated=os_clamp, returns true when clock_clamped changes state):
//   - If floor >= 1 is active while thermal >= 3 and KGSL clock remains <= 285 MHz continuously for >= 2 s
//     (or >= 200 beats across >= 2 samples), or sysfs max_freq <= 285 MHz: immediately drops floor to 0 and
//     holds off for 20 s (clearing early if max_freq >= 450 MHz or batt <= 39.5 C & thermal < 3).
static inline bool gpufloor_clamp_update(GpuFloorClamp *c, uint64_t now_ns, bool floor_active,
                                         uint64_t beat_count, int cur_mhz, int max_mhz,
                                         int batt_temp_mc, int therm_status) {
    if (!c) return false;
    bool prev = c->clock_clamped;
    bool therm3 = therm_status >= GPUFLOOR_THERM_STATUS_SOFT;

    if (c->clock_clamped) {
        bool expired = now_ns >= c->backoff_until_ns;
        bool max_freed = max_mhz >= GPUFLOOR_CLAMP_RELEASE_MHZ;
        bool cooled = batt_temp_mc >= 0 && batt_temp_mc <= GPUFLOOR_CLAMP_COOL_EXIT_MC &&
                      (therm_status < 0 || therm_status < GPUFLOOR_THERM_STATUS_SOFT);
        if (expired || max_freed || cooled) {
            c->clock_clamped = false;
            c->clamp_start_ns = 0;
            c->clamp_start_beats = 0;
            c->clamp_samples = 0;
            c->backoff_until_ns = 0;
        }
        return c->clock_clamped != prev;
    }

    // Immediate detection if sysfs exposes a kernel thermal max_freq already clamped <= 285 MHz at thermal >= 3.
    if (floor_active && therm3 && max_mhz > 0 && max_mhz <= GPUFLOOR_OS_CLAMP_MHZ) {
        c->clock_clamped = true;
        c->clamp_start_ns = 0;
        c->clamp_start_beats = 0;
        c->clamp_samples = 0;
        c->backoff_until_ns = now_ns + GPUFLOOR_OS_CLAMP_BACKOFF_NS;
        return true;
    }

    if (!floor_active || !therm3 || cur_mhz <= 0 || cur_mhz > GPUFLOOR_OS_CLAMP_MHZ) {
        c->clamp_start_ns = 0;
        c->clamp_start_beats = 0;
        c->clamp_samples = 0;
        return false;
    }

    if (!c->clamp_start_ns) {
        c->clamp_start_ns = now_ns ? now_ns : 1ull;
        c->clamp_start_beats = beat_count;
        c->clamp_samples = 1u;
        return false;
    }
    c->clamp_samples++;
    uint64_t elapsed = now_ns >= c->clamp_start_ns ? (now_ns - c->clamp_start_ns) : 0ull;
    uint64_t dbeats = beat_count >= c->clamp_start_beats ? (beat_count - c->clamp_start_beats) : 0ull;
    if (c->clamp_samples >= 2u &&
        (elapsed >= GPUFLOOR_OS_CLAMP_MIN_NS || dbeats >= (uint64_t)GPUFLOOR_OS_CLAMP_MIN_BEATS)) {
        c->clock_clamped = true;
        c->clamp_start_ns = 0;
        c->clamp_start_beats = 0;
        c->clamp_samples = 0;
        c->backoff_until_ns = now_ns + GPUFLOOR_OS_CLAMP_BACKOFF_NS;
    }
    return c->clock_clamped != prev;
}

// p18 Thermal-clamp-aware Auto step:
//   - Cool (!warm_zone): delegates to gpufloor_auto_step_ex with full 300..4800 frame hold behavior.
//   - Warm / thermal-3 (warm_zone): bounds continuous floor-1 bursts (180f hold / 300f max continuous + 90f breath;
//     120f hold + 120f breath in 42.0..42.4 C severe-gpuwait rescue band), never escalates hold to 600..4800,
//     and drops cleanly during hardware clock-clamp backoff.
static inline bool gpufloor_auto_step_p18(GpuFloorAuto *a, GpuFloorClamp *c, uint64_t frame, uint64_t dt_ns,
                                          uint64_t period_ns, bool auto_allow, bool sust_gw_allow,
                                          bool severe_gw_allow, bool warm_zone) {
    if (!a) return false;
    if (!c) return gpufloor_auto_step_ex(a, frame, dt_ns, period_ns, auto_allow, sust_gw_allow);

    if (!warm_zone) {
        c->burst_start_frame = 0;
        c->breath_until_frame = 0;
        c->rescue_burst = false;
        return gpufloor_auto_step_ex(a, frame, dt_ns, period_ns, auto_allow && !c->clock_clamped, sust_gw_allow);
    }

    bool in_breath = c->breath_until_frame && frame < c->breath_until_frame;
    bool eff_allow = auto_allow && !c->clock_clamped && !in_breath;
    bool eff_sust = sust_gw_allow || severe_gw_allow;
    bool was_boost = a->boost;

    bool want = gpufloor_auto_step_ex(a, frame, dt_ns, period_ns, eff_allow, eff_sust);
    if (!want) {
        if (was_boost) {
            c->burst_start_frame = 0;
            c->rescue_burst = false;
        }
        return false;
    }

    if (!was_boost) {
        // Fresh warm/thermal-3 boost: bound hold duration and prevent exponential runaway (600..4800f).
        c->rescue_burst = !sust_gw_allow && severe_gw_allow;
        uint64_t hold_cap = c->rescue_burst ? (uint64_t)GPUFLOOR_CLAMP_RESCUE_HOLD_FRAMES
                                            : (uint64_t)GPUFLOOR_CLAMP_HOLD_FRAMES;
        a->hold = hold_cap;
        a->hold_until = frame + hold_cap;
        c->burst_start_frame = frame ? frame : 1ull;
    } else if (c->burst_start_frame) {
        uint64_t max_cont = c->rescue_burst ? (uint64_t)GPUFLOOR_CLAMP_RESCUE_HOLD_FRAMES
                                            : (uint64_t)GPUFLOOR_CLAMP_MAX_CONT_FRAMES;
        uint64_t hold_cap = c->rescue_burst ? (uint64_t)GPUFLOOR_CLAMP_RESCUE_HOLD_FRAMES
                                            : (uint64_t)GPUFLOOR_CLAMP_HOLD_FRAMES;
        if (a->hold > hold_cap) a->hold = hold_cap;
        if (frame >= c->burst_start_frame && frame - c->burst_start_frame >= max_cont) {
            // Mandatory brief cool-off breath before another warm burst (prevents hitting 42.5 C / 220 MHz cliff).
            uint64_t breath = c->rescue_burst ? (uint64_t)GPUFLOOR_CLAMP_RESCUE_BREATH_FRAMES
                                              : (uint64_t)GPUFLOOR_CLAMP_BREATH_FRAMES;
            a->boost = false;
            a->recent_bad_until = 0;
            c->burst_start_frame = 0;
            c->breath_until_frame = frame + breath;
            c->rescue_burst = false;
            return false;
        }
        uint64_t hard_end = c->burst_start_frame + max_cont;
        if (a->hold_until > hard_end) a->hold_until = hard_end;
    }

    return a->boost;
}

// Hard overheat safety guard for manual Mode 1 ("On"): allows Mode 1 until batt >= max_temp_mc (43.0 C) or
// thermal >= 4 (CRITICAL), cooling back with 2.0 C hysteresis. Disabled when !smart_on or max_temp_mc <= 0.
static inline bool gpufloor_mode1_allow(bool smart_on, int batt_temp_mc, int therm_status,
                                        int max_temp_mc, bool *hard_hot_io) {
    if (!smart_on || max_temp_mc <= 0) {
        if (hard_hot_io) *hard_hot_io = false;
        return true;
    }
    bool hot = hard_hot_io ? *hard_hot_io : false;
    bool hit = (batt_temp_mc >= max_temp_mc) || (therm_status >= GPUFLOOR_THERM_STATUS_HOT);
    if (!hot) {
        if (hit) hot = true;
    } else {
        int cool_mc = max_temp_mc > GPUFLOOR_TEMP_HYST_MC ? max_temp_mc - GPUFLOOR_TEMP_HYST_MC : 0;
        bool cool = (batt_temp_mc < 0 || batt_temp_mc <= cool_mc) &&
                    (therm_status < 0 || therm_status < GPUFLOOR_THERM_STATUS_HOT);
        if (cool) hot = false;
    }
    if (hard_hot_io) *hard_hot_io = hot;
    return !hot;
}

// Adaptive KGSL CP_NOP beat period: 8 ms cool, 20 ms warm/thermal-3 (still 4x below KGSL's ~80 ms idle timeout;
// cuts kernel ioctl wakeups 2.5x). Explicit LARECOMP_GPU_FLOOR_BEAT_MS (> 0) always wins.
static inline long gpufloor_beat_period_ms(long env_ms, int batt_temp_mc, int therm_status) {
    if (env_ms > 0) return env_ms;
    return gpufloor_is_warm_zone(batt_temp_mc, therm_status)
               ? (long)GPUFLOOR_BEAT_WARM_MS
               : (long)GPUFLOOR_BEAT_COOL_MS;
}
