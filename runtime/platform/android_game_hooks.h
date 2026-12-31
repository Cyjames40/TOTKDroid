// Game-Hub-equivalent Android 16 (API 36) performance-stability hooks policy.
// Pure header shared by runtime/platform/android.c, runtime/nvn/vulkan/exec.c, runtime/nvn/objects.c, and unit tests.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    // Logical Android GameManager GameState modes bridged to TOTKRecompAndroidActivity.setGameState(int):
    //   0 = MENU / INTERRUPTIBLE (isLoading=false, MODE_GAMEPLAY_INTERRUPTIBLE)
    //   1 = LOADING (isLoading=true, MODE_NONE — triggers PowerHAL GAME_LOADING CPU/I/O boost)
    //   2 = GAMEPLAY (isLoading=false, MODE_GAMEPLAY_UNINTERRUPTIBLE — Game-Hub-equivalent sustained play mode)
    ANDROID_GAME_STATE_UNKNOWN = -1,
    ANDROID_GAME_STATE_MENU = 0,
    ANDROID_GAME_STATE_LOADING = 1,
    ANDROID_GAME_STATE_GAMEPLAY = 2,

    // Debounce leaving GAMEPLAY -> MENU/LOADING so brief D-pad quick-switches never spam GameManager Binder IPC.
    ANDROID_GAME_STATE_LEAVE_DEBOUNCE_NS = 500000000LL,   // 500 ms
    ANDROID_GAME_STATE_MIN_IPC_GAP_NS = 250000000LL,      // 250 ms minimum gap between any two setGameState IPCs

    // Android 16 (API 36) ADPF workload-reset / workload-increase rate-limiting & thermal safety cutoffs.
    ANDROID_ADPF_WORKLOAD_RESET_GAP_NS = 1000000000LL,    // >= 1.0 s between notifyWorkloadReset calls
    ANDROID_ADPF_WORKLOAD_INC_GAP_NS = 2000000000LL,      // >= 2.0 s between notifyWorkloadIncrease calls
    ANDROID_ADPF_INC_MAX_BATT_MC = 41200,                 // suppress workload-increase hints at >= 41.2 C
    ANDROID_ADPF_INC_MAX_THERM = 4,                       // suppress workload-increase hints at thermal >= 4 (CRITICAL)

    // Android ComponentCallbacks2 TRIM_MEMORY_* severity mapping for native memory relief (helps Game Hub survive lmkd).
    ANDROID_TRIM_NONE = 0,
    ANDROID_TRIM_LIGHT = 1,   // RUNNING_MODERATE (5), RUNNING_LOW (10), UI_HIDDEN (20)
    ANDROID_TRIM_HEAVY = 2,   // RUNNING_CRITICAL (15), BACKGROUND (40), MODERATE (60), COMPLETE (80), onLowMemory
};

// Classifies Android ComponentCallbacks2.onTrimMemory(level) into native relief severity.
static inline int android_trim_memory_severity(int level) {
    if (level <= 0) return ANDROID_TRIM_NONE;
    if (level == 15 || level >= 40) return ANDROID_TRIM_HEAVY;  // RUNNING_CRITICAL, BACKGROUND, MODERATE, COMPLETE
    return ANDROID_TRIM_LIGHT;                                  // RUNNING_MODERATE (5), RUNNING_LOW (10), UI_HIDDEN (20)
}

// Determines the desired Android GameState from runtime scene/menu/title flags.
static inline int android_game_state_desired(bool on_title, bool in_menu, bool in_world) {
    if (on_title || in_menu) return ANDROID_GAME_STATE_MENU;
    return in_world ? ANDROID_GAME_STATE_GAMEPLAY : ANDROID_GAME_STATE_LOADING;
}

typedef struct {
    int published_state;       // last state sent via GameManager.setGameState (-1 = none)
    int pending_state;         // candidate state awaiting debounce (-1 = none)
    uint64_t pending_since_ns; // timestamp when pending_state was first observed
    uint64_t last_ipc_ns;      // timestamp of last Binder setGameState IPC
} AndroidGameStateTracker;

static inline void android_game_state_tracker_init(AndroidGameStateTracker *t) {
    if (!t) return;
    t->published_state = ANDROID_GAME_STATE_UNKNOWN;
    t->pending_state = ANDROID_GAME_STATE_UNKNOWN;
    t->pending_since_ns = 0ull;
    t->last_ipc_ns = 0ull;
}

// Updates debounced GameState state machine. Returns true and writes *out_state ONLY when a new Binder
// setGameState() call should be emitted (zero per-frame Binder spam; 500 ms debounce leaving GAMEPLAY).
static inline bool android_game_state_step(AndroidGameStateTracker *t, int desired, uint64_t now_ns, int *out_state) {
    if (!t || desired < ANDROID_GAME_STATE_MENU || desired > ANDROID_GAME_STATE_GAMEPLAY) return false;
    if (desired == t->published_state) {
        t->pending_state = ANDROID_GAME_STATE_UNKNOWN;
        t->pending_since_ns = 0ull;
        return false;
    }
    if (t->last_ipc_ns && now_ns >= t->last_ipc_ns &&
        (now_ns - t->last_ipc_ns) < (uint64_t)ANDROID_GAME_STATE_MIN_IPC_GAP_NS)
        return false;

    bool leaving_gameplay = (t->published_state == ANDROID_GAME_STATE_GAMEPLAY) &&
                            (desired != ANDROID_GAME_STATE_GAMEPLAY);
    if (leaving_gameplay) {
        if (t->pending_state != desired) {
            t->pending_state = desired;
            t->pending_since_ns = now_ns ? now_ns : 1ull;
            return false;
        }
        if (now_ns < t->pending_since_ns ||
            (now_ns - t->pending_since_ns) < (uint64_t)ANDROID_GAME_STATE_LEAVE_DEBOUNCE_NS)
            return false;
    }

    t->published_state = desired;
    t->pending_state = ANDROID_GAME_STATE_UNKNOWN;
    t->pending_since_ns = 0ull;
    t->last_ipc_ns = now_ns ? now_ns : 1ull;
    if (out_state) *out_state = desired;
    return true;
}

// LARECOMP_ADPF_GRAPHICS_PIPELINE (default 1): enables Android 16 (API 36) ASessionCreationConfig graphics-pipeline
// mode (setGraphicsPipeline(true) + setPreferPowerEfficiency(false)) when creating the ADPF hint session.
static inline bool android_adpf_graphics_pipeline_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// LARECOMP_ADPF_GPU: enables API 35+ APerformanceHint_reportActualWorkDuration2 GPU duration reporting.
// Default ON on Android 15/16 (API >= 35) so PowerHAL coordinates CPU+GPU clocks like Game Hub; explicit 0 disables.
static inline bool android_adpf_gpu_timing_env_on(const char *env_val, int api_level) {
    if (env_val && *env_val) return atoi(env_val) != 0;
    return api_level >= 35;
}

// LARECOMP_GAME_STATE (default 1): enables Android 13+ GameManager.setGameState transitions.
static inline bool android_game_state_env_on(const char *env_val) {
    if (!env_val || !*env_val) return true;
    return atoi(env_val) != 0;
}

// Rate-limit gate for Android 16 APerformanceHint_notifyWorkloadReset() on Loading/Menu -> World transitions.
static inline bool android_adpf_workload_reset_allow(uint64_t now_ns, uint64_t last_reset_ns) {
    if (!last_reset_ns || now_ns < last_reset_ns) return true;
    return (now_ns - last_reset_ns) >= (uint64_t)ANDROID_ADPF_WORKLOAD_RESET_GAP_NS;
}

// Rate-limit & thermal-safe gate for Android 16 APerformanceHint_notifyWorkloadIncrease() on sudden CPU/GPU misses.
// Suppressed at batt >= 41.2 C or thermal >= 4 (CRITICAL) so ADPF hints never fight S22 thermal protection.
static inline bool android_adpf_workload_increase_allow(uint64_t now_ns, uint64_t last_inc_ns,
                                                        int batt_temp_mc, int therm_status, bool os_clamped) {
    if (os_clamped) return false;
    if (therm_status >= ANDROID_ADPF_INC_MAX_THERM) return false;
    if (batt_temp_mc >= 0 && batt_temp_mc >= ANDROID_ADPF_INC_MAX_BATT_MC) return false;
    if (!last_inc_ns || now_ns < last_inc_ns) return true;
    return (now_ns - last_inc_ns) >= (uint64_t)ANDROID_ADPF_WORKLOAD_INC_GAP_NS;
}

// p20: Detect permanently unsupported device PowerHAL ADPF (e.g. Samsung S22 returns pref_rate_ns < 0 and
// gfx_rc=95, cpu_cfg_rc=95 = EOPNOTSUPP) so we log once and never retry every 10 s.
static inline bool android_adpf_is_permanently_unsupported(int64_t pref_rate_ns, int rc_gfx, int rc_cpu_cfg) {
    if (pref_rate_ns < 0) return true;
    return rc_gfx == 95 && rc_cpu_cfg == 95;
}
