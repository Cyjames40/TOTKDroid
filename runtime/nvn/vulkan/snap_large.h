// The large draws that sample a colour target they write, on Turnip (exec.c resolve_feedback): which of them read a copy.
// A shrine has about two such draws a frame, its floor, and needs the copies; the open world has at least SNAP_LARGE_MAX
// in every frame, 24 full-screen copies that cost an Adreno 740 its frame rate (#218). So a frame that reaches the
// limit ends the copies (in-place mode), until `hold` (LARECOMP_INPLACE_HOLD, default 30) consecutive active frames
// with 1..7 large depth-writing draws stay below the limit. Quiet frames with 0 large draws (pause menu, ability wheel,
// map, loading screens) do NOT increment `calm`, so brief transitions never flip-flop back to copies + synclag on the
// first frame returning to the open world.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum { SNAP_LARGE_MAX = 8, SNAP_LARGE_CALM = 30, SNAP_LARGE_HOLD_MAX = 600 };

typedef struct {
    uint64_t frame;  // the frame `draws` counts
    int draws;       // such draws in it, copied or not
    int calm;        // consecutive active frames (1..SNAP_LARGE_MAX-1 draws) below the limit, while busy
    bool busy;       // too many a frame: no copies (in-place mode)
} SnapLarge;

// Parses LARECOMP_INPLACE_HOLD (default SNAP_LARGE_CALM = 30 consecutive active frames below 8 draws).
// Explicit 0 disables hysteresis (immediate exit on the first active frame below 8 draws).
static inline int snap_large_hold_parse(const char *env_val) {
    if (!env_val || !*env_val) return SNAP_LARGE_CALM;
    int v = atoi(env_val);
    if (v <= 0) return 0;
    return v > SNAP_LARGE_HOLD_MAX ? SNAP_LARGE_HOLD_MAX : v;
}

// True when the user explicitly forced in-place feedback target reads (Settings > Driver compatibility > In-place reads
// On: inplace_reads_setting > 0, or LARECOMP_FEEDBACK_INPLACE=1) without LARECOMP_FEEDBACK_COPY or an explicit
// LARECOMP_FEEDBACK_SNAP_LARGE=1 override. Under explicit in-place settings, snap_large must NEVER flip back to
// "large draws read copies again" after 30 quiet Scope/menu frames (preventing the post-Scope 171-fbcopy / 122 ms stall).
static inline bool snap_large_forced_inplace(int inplace_reads_setting, const char *feedback_inplace_env,
                                             const char *feedback_copy_env, const char *snap_large_env) {
    if (feedback_copy_env && *feedback_copy_env) return false;
    if (snap_large_env && *snap_large_env && atoi(snap_large_env) != 0) return false;
    bool env_inplace = feedback_inplace_env && *feedback_inplace_env && atoi(feedback_inplace_env) != 0;
    return inplace_reads_setting > 0 || env_inplace;
}

// Before each candidate draw: closes the previous active frame. adapt false: only the limit per frame (as 0.5.6-0.5.8).
// When forced_inplace is true, holds s->busy = true and returns false so Scope/menu narrow-FOV frames (1..7 draws)
// never exit in-place mode into post-Scope full-screen copy bursts.
static inline bool snap_large_may_copy_forced(SnapLarge *s, uint64_t frame, bool adapt, int hold, bool forced_inplace) {
    if (forced_inplace) {
        s->frame = frame;
        s->draws = 0;
        s->calm = 0;
        s->busy = true;
        return false;
    }
    if (frame != s->frame) {
        if (s->draws >= SNAP_LARGE_MAX) s->busy = true, s->calm = 0;
        else if (s->busy && s->draws > 0) {
            s->calm++;
            if (s->calm >= hold) s->busy = false, s->calm = 0;
        }
        s->frame = frame, s->draws = 0;
    }
    return !(adapt && s->busy) && s->draws < SNAP_LARGE_MAX;
}

// True: this draw may read copies.
static inline bool snap_large_may_copy_ex(SnapLarge *s, uint64_t frame, bool adapt, int hold) {
    return snap_large_may_copy_forced(s, frame, adapt, hold, false);
}

static inline bool snap_large_may_copy(SnapLarge *s, uint64_t frame, bool adapt) {
    return snap_large_may_copy_ex(s, frame, adapt, SNAP_LARGE_CALM);
}

// Once for each draw that does sample a colour target it writes
static inline void snap_large_count(SnapLarge *s) { if (s->draws < SNAP_LARGE_MAX) s->draws++; }
