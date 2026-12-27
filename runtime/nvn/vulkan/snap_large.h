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

// Before each candidate draw: closes the previous active frame. adapt false: only the limit per frame (as 0.5.6-0.5.8).
// True: this draw may read copies.
static inline bool snap_large_may_copy_ex(SnapLarge *s, uint64_t frame, bool adapt, int hold) {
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

static inline bool snap_large_may_copy(SnapLarge *s, uint64_t frame, bool adapt) {
    return snap_large_may_copy_ex(s, frame, adapt, SNAP_LARGE_CALM);
}

// Once for each draw that does sample a colour target it writes
static inline void snap_large_count(SnapLarge *s) { if (s->draws < SNAP_LARGE_MAX) s->draws++; }
