// Android: the game's command lists translated on a render thread of their own (LARECOMP_VK_ASYNC=0: off).
//
// The game's thread records its commands into its own command memory (cmdbuf.c) and, at submit, used to translate
// them to Vulkan right there: 3.5-5.5 ms of each frame, a third of a 60 fps frame on top of the game's own work. Here
// the game's thread only queues the request and goes on; the render thread runs the same translation in the same order.
// That is the contract a real GPU has too: the game reuses command memory, and rewrites what the GPU reads, only after
// waiting on a fence - so the fences cover the translation: a fence gets a logical number when it is queued (or when
// its command list is), and a wait first waits for the render thread to reach it, then for the GPU as before.
//
// Requests: EXEC (a command list), PRESENT (the window's half of backend_present: the game's half - pacing, input,
// tests - stays on the game's thread), FENCE (nvnQueueFenceSync), TEXREG (texture pool
// slots registered, in order: objects.c). Everything else that reaches into the renderer from
// the game's thread (a texture destroyed, a movie frame, the heap, a reset) first waits for the queue to empty
// (vk_async_drain): those are rare, and so they run as before, with the render thread idle.
#ifdef __ANDROID__
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../nvn.h"
#include "../../platform.h"
#include "../../rt.h"
#include "../../kernel.h"
#include "vk_fpenv.h"
#include "vk_divisor.h"
#include "watchdog.h"
#include "heap_vb_policy.h"

enum { REQ_EXEC, REQ_PRESENT, REQ_FENCE, REQ_TEXREG, REQ_TEXFLUSH };
typedef struct SnapDataChunk {
    struct SnapDataChunk *next;
    size_t cap, used;
    uint64_t pad;  // keeps data[] 16-byte aligned
    uint8_t data[];
} SnapDataChunk;
static void snap_buf_put(uint8_t *b);  // (below: a list copy's buffer back to the pool)
static uint8_t *snap_buf_grow(uint8_t *b, size_t want);
static void snap_data_put(SnapDataChunk *head);
typedef struct { int type; uint64_t a; void *p; SnapDataChunk *d; uint64_t id; } Req;

#define QN 4096  // requests in flight (a frame has a few dozen)
static Req q[QN];
static uint64_t q_head, q_tail;   // q_tail: next id to queue (ids start at 1), q_head: next to run
static uint64_t q_done;           // the last id the render thread finished
static int q_presents;            // PRESENT requests queued and not finished (the game's lead)
static pthread_mutex_t q_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_more = PTHREAD_COND_INITIALIZER, q_less = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t p_lock = PTHREAD_MUTEX_INITIALIZER;  // producers: an id, its list's fences and its push together
__attribute__((visibility("hidden"))) pthread_t g_vk_render_thread;  // (also read by device.c renderer_present_count, many times a draw)
__attribute__((visibility("hidden"))) bool g_vk_render_started;
static int on = -1;

// The game's thread may run this many frames ahead of the render thread (the translation of one frame overlaps the
// game's work on the next; more only adds latency). LARECOMP_VK_ASYNC_AHEAD=n.
static int ahead = 1;

// The render thread's work for its last frame (requests run between two presents, ns): the frame pacer's other half
static uint64_t frame_work, last_frame_work, frame_cpu, last_frame_cpu;
uint64_t vk_async_frame_work_ns(void) { return __atomic_load_n(&last_frame_work, __ATOMIC_RELAXED); }
uint64_t vk_async_frame_cpu_ns(void) { return __atomic_load_n(&last_frame_cpu, __ATOMIC_RELAXED); }

void kernel_blocking_begin(void);        // kernel.c: core 0 to the game's other threads while a guest thread waits here
void kernel_blocking_end(void);
void vk_execute_now(uint64_t handle);    // exec.c: translate and submit a command list
void vk_present_now(NvnTexture *t);      // device.c: the window's half of backend_present
void nvn_sync_set_seq(uint64_t guest, uint64_t seq);
uint64_t renderer_fence_seq(void);
uint64_t vk_pending_seq(void);
bool vk_has_unsubmitted_work(void);
void vk_submit_for_fence(void);
bool vk_profile_on(void);
void vk_profile_add_game_wait(uint64_t ns);

static _Atomic int g_async_waiters;
static _Atomic uint64_t g_async_flush_req_seq;

bool vk_async_has_waiters(void) {
    return atomic_load_explicit(&g_async_waiters, memory_order_acquire) > 0;
}

void vk_async_request_flush(uint64_t seq) {
    uint64_t cur = atomic_load_explicit(&g_async_flush_req_seq, memory_order_relaxed);
    while (seq > cur && !atomic_compare_exchange_weak_explicit(&g_async_flush_req_seq, &cur, seq,
                                                               memory_order_release, memory_order_relaxed)) {}
}

bool vk_async_flush_needed(uint64_t pending_seq) {
    uint64_t req = atomic_load_explicit(&g_async_flush_req_seq, memory_order_acquire);
    return req != 0 && req <= pending_seq;
}

// Render-thread peek: true when another REQ_EXEC is already queued ahead of REQ_PRESENT
// (optionally separated by REQ_TEXREG or mid-frame REQ_FENCE), allowing vk_execute_now() to coalesce
// consecutive command lists into one Vulkan submission whenever no game thread is waiting on a fence.
bool vk_async_next_is_exec(void) {
    if (vk_async_has_waiters()) return false;
    if (__atomic_load_n(&q_tail, __ATOMIC_ACQUIRE) <= __atomic_load_n(&q_head, __ATOMIC_RELAXED) + 1ull)
        return false;
    pthread_mutex_lock(&q_lock);
    bool yes = false;
    for (uint64_t idx = q_head + 1; idx < q_tail; idx++) {
        int t = q[idx % QN].type;
        if (t == REQ_EXEC) { yes = true; break; }
        if (t == REQ_TEXREG || t == REQ_FENCE || t == REQ_TEXFLUSH) continue;
        break;
    }
    pthread_mutex_unlock(&q_lock);
    return yes;
}

bool vk_async_on(void) {
    if (on < 0) {
        const char *e = getenv("LARECOMP_VK_ASYNC");  // (on by default: =0 turns it off)
        on = !e || atoi(e) != 0;
        const char *a = getenv("LARECOMP_VK_ASYNC_AHEAD");
        if (a && atoi(a) > 0) ahead = atoi(a);
        if (on) LOG("[vk] async: command lists translated on a render thread (%d frame%s ahead)\n", ahead, ahead > 1 ? "s" : "");
    }
    return on;
}

bool vk_async_is_render_thread(void) { return g_vk_render_started && pthread_equal(pthread_self(), g_vk_render_thread); }

// Thread CPU time excludes GPU fences, swapchain acquisition and time descheduled by Android.
static uint64_t render_cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void *render_main(void *arg) {
    (void)arg;
    vk_fp_thread("vk-render");  // (made from a game thread: its FPCR - vk_fpenv.h)
    extern void plat_thread_unpin(void);
    plat_thread_unpin();
#ifdef __ANDROID__
    extern void plat_render_thread_pin(void);
    plat_render_thread_pin();
#endif
    // Keep the established ADPF signal by default. CPU-only timing is an explicit experiment:
    // excluding descheduling/waits can understate the work seen by Android's frequency governor.
    const char *timing = getenv("LARECOMP_ADPF_CPU_TIME");
    bool cpu_timing = timing && atoi(timing) != 0;
    pthread_mutex_lock(&q_lock);
    for (;;) {
        if (q_head == q_tail) {
            if (vk_has_unsubmitted_work()) {
                pthread_mutex_unlock(&q_lock);
                vk_submit_for_fence();
                pthread_mutex_lock(&q_lock);
                continue;
            }
            vk_wd_set(WD_R_WAIT_GAME, 0);  // (freeze watchdog: where this thread is; from BOTWRecomp 3f9d546)
        }
        while (q_head == q_tail) pthread_cond_wait(&q_more, &q_lock);
        Req r = q[q_head % QN];
        pthread_mutex_unlock(&q_lock);
        vk_wd_set(r.type == REQ_EXEC ? WD_R_TRANSLATE : r.type == REQ_PRESENT ? WD_R_PRESENT_REQ : r.type == REQ_FENCE ? WD_R_FENCE_REQ
                  : WD_R_CALL_REQ, r.id);  // (REQ_TEXREG: the texture batch, shown as a call)
        uint64_t t0 = plat_now_ns(), cpu0 = cpu_timing ? render_cpu_ns() : 0;
        extern void vk_tl(const char *what, uint64_t a, uint64_t b);  // (exec.c: LARECOMP_FRAME_TIMELINE)
        extern void nvn_texreg_apply(void *batch);  // (objects.c)
        extern void vk_font_atlas_apply_flush(void *pkt);  // (textures.c)
        extern void vk_exec_set_snap_data(const uintptr_t *lo, const uintptr_t *hi, int n);
        extern void vk_exec_clear_snap_data(void);
        if (r.type == REQ_TEXREG) nvn_texreg_apply(r.p);
        else if (r.type == REQ_TEXFLUSH) vk_font_atlas_apply_flush(r.p);
        else {
            vk_tl(r.type == REQ_EXEC ? "render: list start" : r.type == REQ_PRESENT ? "render: present start" : "render: fence", r.id, 0);
            if (r.type == REQ_EXEC) {
                if (r.d) {
                    uintptr_t lo[16], hi[16];
                    int nc = 0;
                    for (SnapDataChunk *c = r.d; c && nc < 16; c = c->next) {
                        if (c->used) {
                            lo[nc] = (uintptr_t)c->data;
                            hi[nc] = (uintptr_t)(c->data + c->used);
                            nc++;
                        }
                    }
                    if (nc) vk_exec_set_snap_data(lo, hi, nc);
                }
                vk_execute_now(r.a);
                if (r.d) vk_exec_clear_snap_data();
                snap_buf_put(r.p);
                snap_data_put(r.d);
            }  // (r.p: the list copy, r.d: submit-time UI/2D data snapshots)
            else if (r.type == REQ_PRESENT) vk_present_now((NvnTexture *)r.p);
            if (r.type != REQ_FENCE) vk_tl(r.type == REQ_EXEC ? "render: list end" : "render: present end", r.id, 0);
            else if (r.type == REQ_FENCE) {
                nvn_sync_set_seq(r.a, renderer_fence_seq());
                if (vk_async_has_waiters() || vk_async_flush_needed(vk_pending_seq()))
                    vk_submit_for_fence();
            }
        }
        uint64_t elapsed = plat_now_ns() - t0;
        frame_cpu += cpu_timing ? render_cpu_ns() - cpu0 : elapsed;
        frame_work += elapsed;
        if (r.type == REQ_PRESENT) {
            __atomic_store_n(&last_frame_work, frame_work, __ATOMIC_RELAXED);
            extern void plat_render_work(uint64_t work_ns, uint64_t target_ns);
            __atomic_store_n(&last_frame_cpu, frame_cpu, __ATOMIC_RELAXED);
            plat_render_work(frame_cpu, 16666667ull);  // (ADPF: clocks for 60 fps on this thread too)
            extern void plat_render_follow_clock(void);
            plat_render_follow_clock();  // (on the cores clocked higher now: platform/android.c)
            frame_work = frame_cpu = 0;
        }
        pthread_mutex_lock(&q_lock);
        q_head++;
        q_done = r.id;
        if (r.type == REQ_PRESENT) q_presents--;
        pthread_cond_broadcast(&q_less);
    }
    return NULL;
}

static uint64_t push_ex(int type, uint64_t a, void *p, SnapDataChunk *d) {
    pthread_mutex_lock(&q_lock);
    if (!g_vk_render_started) {
        g_vk_render_started = true;
        pthread_create(&g_vk_render_thread, NULL, render_main, NULL);
    }
    if (q_tail - q_head >= QN || (type == REQ_PRESENT && q_presents >= ahead)) {
        pthread_mutex_unlock(&q_lock);
        uint64_t pw_t0 = vk_profile_on() ? plat_now_ns() : 0;
        WdMark wm = vk_wd_enter(WD_G_QUEUE_FULL, q_tail - q_head);  // (freeze watchdog)
        kernel_blocking_begin();
        pthread_mutex_lock(&q_lock);
        while (q_tail - q_head >= QN || (type == REQ_PRESENT && q_presents >= ahead)) pthread_cond_wait(&q_less, &q_lock);
        pthread_mutex_unlock(&q_lock);
        kernel_blocking_end();
        vk_wd_leave(wm);
        if (pw_t0) vk_profile_add_game_wait(plat_now_ns() - pw_t0);
        pthread_mutex_lock(&q_lock);
    }
    uint64_t id = ++q_tail;  // (ids 1, 2, ...: the request at index id - 1)
    {
        extern void vk_tl(const char *what, uint64_t a, uint64_t b);
        if (type != REQ_TEXREG && type != REQ_TEXFLUSH)
            vk_tl(type == REQ_EXEC ? "game: list sent" : type == REQ_PRESENT ? "game: present sent" : "game: fence sent", id, 0);
    }
    q[(id - 1) % QN] = (Req){type, a, p, d, id};
    if (type == REQ_PRESENT) q_presents++;
    pthread_cond_signal(&q_more);
    pthread_mutex_unlock(&q_lock);
    return id;
}

static uint64_t push(int type, uint64_t a, void *p) {
    return push_ex(type, a, p, NULL);
}

// The texture pool slots the game registered since the last request (objects.c register_texture): applied by the
// render thread in their place in the queue - after the lists sent before them, before the ones sent after - instead of
// the game waiting for the whole queue to drain at each one (p_lock held).
static void push_texregs(void) {
    extern void *nvn_texreg_take(void);
    void *b = nvn_texreg_take();
    if (b) push(REQ_TEXREG, 0, b);
}

// Until the render thread has finished request `id` (0: nothing to wait for).
// Both waits hand core 0 to the game's other threads while they wait (kernel_blocking_begin, as push's queue-full wait
// does), only when there is something to wait for: a core-0 thread whose sleep ended waited behind the render thread's
// whole backlog (from BOTWRecomp 1a6b7f5, #497: a 100 ms sleep 10 s long).
void vk_async_wait_id(uint64_t id) {
    if (!id || !g_vk_render_started || vk_async_is_render_thread()) return;
    pthread_mutex_lock(&q_lock);
    bool waits = q_done < id;
    if (!waits) {
        pthread_mutex_unlock(&q_lock);
        return;
    }
    pthread_mutex_unlock(&q_lock);
    extern void vk_tl(const char *what, uint64_t a, uint64_t b);
    vk_tl("host: wait for request (id, guest thread)", id, kernel_current_thread() ? kernel_current_thread()->id : 0);
    uint64_t pw_t0 = vk_profile_on() ? plat_now_ns() : 0;
    atomic_fetch_add_explicit(&g_async_waiters, 1, memory_order_acq_rel);
    WdMark wm = vk_wd_enter(WD_G_WAIT_ID, id);  // (freeze watchdog)
    kernel_blocking_begin();
    pthread_mutex_lock(&q_lock);
    while (q_done < id) pthread_cond_wait(&q_less, &q_lock);
    pthread_mutex_unlock(&q_lock);
    kernel_blocking_end();
    vk_wd_leave(wm);
    atomic_fetch_sub_explicit(&g_async_waiters, 1, memory_order_release);
    if (pw_t0) vk_profile_add_game_wait(plat_now_ns() - pw_t0);
    vk_tl("host: wait for request end", id, 0);
}

// The freeze watchdog's look at the queue: no lock (the render thread may be stuck holding it), plain reads - a stale
// number is fine there. queued: requests ever queued, done: the last the render thread finished (from BOTWRecomp 3f9d546).
void vk_async_wd_info(uint64_t *queued, uint64_t *done, int *presents) {
    *queued = __atomic_load_n(&q_tail, __ATOMIC_RELAXED);
    *done = __atomic_load_n(&q_done, __ATOMIC_RELAXED);
    *presents = __atomic_load_n(&q_presents, __ATOMIC_RELAXED);
}

// Until every request queued so far has run (the render thread is idle after it).
void vk_async_drain(void) {
    if (!g_vk_render_started || vk_async_is_render_thread()) return;
    pthread_mutex_lock(&p_lock);
    push_texregs();
    pthread_mutex_unlock(&p_lock);
    pthread_mutex_lock(&q_lock);
    uint64_t id = q_tail;
    bool waits = q_done < id;
    pthread_mutex_unlock(&q_lock);
    extern void vk_tl(const char *what, uint64_t a, uint64_t b);  // (LARECOMP_FRAME_TIMELINE: who waits, from where)
    extern void vk_rp_drain_at(void *ra);
    if (waits) {
        Dl_info di = {0};
        void *ra = __builtin_return_address(0);
        dladdr(ra, &di);  // (the caller as an offset in libmain.so, for llvm-symbolizer)
        vk_tl("host: drain wait (caller offset, guest thread)", (uint64_t)((uintptr_t)ra - (uintptr_t)di.dli_fbase),
              kernel_current_thread() ? kernel_current_thread()->id : 0);
        uint64_t pw_t0 = vk_profile_on() ? plat_now_ns() : 0;
        atomic_fetch_add_explicit(&g_async_waiters, 1, memory_order_acq_rel);
        WdMark wm = vk_wd_enter(WD_G_DRAIN, id);  // (freeze watchdog)
        kernel_blocking_begin();
        pthread_mutex_lock(&q_lock);
        while (q_done < id) pthread_cond_wait(&q_less, &q_lock);
        pthread_mutex_unlock(&q_lock);
        vk_wd_leave(wm);
        atomic_fetch_sub_explicit(&g_async_waiters, 1, memory_order_release);
        // Keep core 0 released while draining the replay thread's packets too.
        vk_rp_drain_at(ra);
        kernel_blocking_end();
        if (pw_t0) vk_profile_add_game_wait(plat_now_ns() - pw_t0);
        vk_tl("host: drain wait end", id, 0);
        return;
    }
    // Queue already idle: still ensure any published replay packets have landed (releases core 0 if it waits).
    vk_rp_drain_at(__builtin_return_address(0));
}

// The fences a command list signals (CMD_FENCE_SYNC, in it or in the lists it calls) get the list's request: a wait
// on one first waits for the render thread to have translated it (its GPU submission is only known then).
static void mark_fences(uint64_t p, uint64_t id, int depth) {
    for (int guard = 0; guard < 10000000; guard++) {
        const CmdRec *r = (const CmdRec *)(uintptr_t)p;
        if (r->op == CMD_END) return;
        if (r->op == CMD_JUMP) { p = r->x[0]; continue; }
        if (r->op == CMD_CALL && depth < 8) {
            const uint64_t *h = (const uint64_t *)r->extra;
            for (uint64_t i = 0; i < r->x[0]; i++) mark_fences(h[i], id, depth + 1);
        } else if (r->op == CMD_FENCE_SYNC && r->x[1]) {
            NvnSync *s = HOST(NvnSync, r->x[1]);
            if (!s) { s = calloc(1, sizeof *s); SET_HOST(r->x[1], s); }
            s->signaled = 1;
            s->lseq = id;
        }
        if (!r->size) return;
        p += r->size;
    }
}

// A copy of a submitted list, the lists it calls inlined: NVN reads the lists (in control memory) when they are
// submitted, so a game may record over them right after (BOTW does), while the render thread runs them later.
// The list's fences are noted on the way (one walk instead of a second one, mark_fences, on the game's submitting
// thread: ~0.15 ms a frame of TOTK's; nfence -1: more than 64 fences, or a call deeper than 8 copied as a record,
// walk the copy as mark_fences does; from BOTWRecomp b2384c5 / b6c0499).
enum {
    SNAP_DATA_CHUNK_SZ = 256u << 10,
    SNAP_DATA_POOL_MAX = 8,
    SNAP_DATA_DEDUP_N = 128,
    SNAP_DATA_MAX_CHUNKS = 16,
    SNAP_INLINE_UPD_MAX = 64,
};

typedef struct { uint64_t addr, size; } AsyncRange;
typedef struct {
    uint64_t tex[8];
    NvnTextureView views[8];
    uint8_t has_view[8];
    uint64_t depth;
    NvnTextureView dview;
    uint8_t has_dview;
} AsyncRtRec;
typedef struct { uint64_t gaddr, glen, saddr; } SnapDedupEnt;
typedef struct { uint64_t dst, sz; size_t rec_data_off; } SnapInlineUpd;

typedef struct {
    uint8_t *b;
    size_t n, cap;
    size_t fence[64];
    int nfence;
    bool hist;
    bool has_draw;
    bool ui_snap;
    bool rt_seen, rt_has_depth, rt_is_rs_out, ds_depth_test, ds_stencil_test, cur_ui2d;
    bool prim_restart;
    uint32_t restart_idx;
    AsyncRange ubuf[2][18];
    uint32_t ubuf_dirty[2];
    uint32_t ubuf_redirected[2];
    AsyncRange vbuf[16];
    uint64_t vbuf_snap_len[16];
    uint32_t vbuf_dirty;
    uint32_t vbuf_redirected;
    uint32_t vstride[16], vdiv[16];
    int nstream;
    uint32_t vattr_streams;
    SnapDataChunk *data_head, *data_tail;
    int nchunks;
    size_t data_bytes;
    SnapDedupEnt dedup[SNAP_DATA_DEDUP_N];
    SnapInlineUpd inl[SNAP_INLINE_UPD_MAX];
    int ninl;
} Snap;

static _Atomic bool g_snap_last_ui2d;

// LARECOMP_CMD_HIST=1 (G06, docs/TODO-GERAL-CLAUDE.md): the records copied per opcode - how many, their bytes, the
// bytes past the fixed header (copied data) and the largest - logged every 3000 lists with the frames in between.
// Atomic counters: several of the game's threads submit lists. Off: one test per list.
static _Atomic uint64_t hist_n[CMD_COUNT + 1], hist_bytes[CMD_COUNT + 1], hist_extra[CMD_COUNT + 1];
static _Atomic uint32_t hist_max[CMD_COUNT + 1];
static void hist_note(uint32_t op, uint32_t size) {
    uint32_t k = op < CMD_COUNT ? op : CMD_COUNT;
    atomic_fetch_add_explicit(&hist_n[k], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist_bytes[k], size, memory_order_relaxed);
    atomic_fetch_add_explicit(&hist_extra[k], size > sizeof(CmdRec) ? size - sizeof(CmdRec) : 0, memory_order_relaxed);
    uint32_t m = atomic_load_explicit(&hist_max[k], memory_order_relaxed);
    while (size > m && !atomic_compare_exchange_weak_explicit(&hist_max[k], &m, size, memory_order_relaxed, memory_order_relaxed)) {}
}
static void hist_report(uint64_t lists) {
    static const char *names[CMD_COUNT + 1] = {"END", "JUMP", "CALL", "BIND_PROGRAM", "BIND_BLEND", "BIND_CHANNEL_MASK", "BIND_COLOR", "BIND_DEPTH_STENCIL", "BIND_MULTISAMPLE", "BIND_POLYGON", "BIND_VERTEX_ATTRIB", "BIND_VERTEX_STREAM", "BIND_VERTEX_BUFFERS", "BIND_UNIFORM_BUFFERS", "BIND_STORAGE_BUFFERS", "BIND_TEXTURES", "BIND_IMAGES", "SET_TEXTURE_POOL", "SET_SAMPLER_POOL", "SET_RENDER_TARGETS", "SET_VIEWPORTS", "SET_SCISSORS", "SET_DEPTH_RANGES", "SET_BLEND_COLOR", "SET_STENCIL", "SET_PRIMITIVE_RESTART", "SET_ALPHA_REF", "SET_DEPTH_BOUNDS", "SET_POLYGON_OFFSET", "SET_LINE_WIDTH", "SET_POINT_SIZE", "SET_SAMPLE_MASK", "SET_RENDER_ENABLE", "CLEAR_COLOR", "CLEAR_DEPTH_STENCIL", "CLEAR_TEXTURE", "CLEAR_BUFFER", "DRAW_ARRAYS", "DRAW_ELEMENTS", "DRAW_ARRAYS_INDIRECT", "DRAW_ELEMENTS_INDIRECT", "DISPATCH", "DISPATCH_INDIRECT", "COPY_BUFFER_TO_BUFFER", "COPY_BUFFER_TO_TEXTURE", "COPY_TEXTURE_TO_BUFFER", "COPY_TEXTURE_TO_TEXTURE", "DOWNSAMPLE", "UPDATE_UNIFORM_BUFFER", "FENCE_SYNC", "WAIT_SYNC", "BARRIER", "SIGNAL_EVENT", "WAIT_EVENT", "REPORT_COUNTER", "DISCARD_COLOR", "DISCARD_DEPTH_STENCIL", "SET_COPY_STRIDES", "DRAW_TEXTURE", "RESOLVE_DEPTH", "SET_DEPTH_CLAMP", "BIND_TEXTURES_DEFERRED", "SET_RENDER_ENABLE_COND", "?"};
    extern uint64_t renderer_present_count(void);
    static uint64_t last_frame;
    uint64_t frame = renderer_present_count(), frames = frame - last_frame;
    last_frame = frame;
    uint64_t n[CMD_COUNT + 1], b[CMD_COUNT + 1], x[CMD_COUNT + 1], tn = 0, tb = 0, tx = 0;
    uint32_t mx[CMD_COUNT + 1];
    for (int i = 0; i <= CMD_COUNT; i++) {
        n[i] = atomic_exchange_explicit(&hist_n[i], 0, memory_order_relaxed);
        b[i] = atomic_exchange_explicit(&hist_bytes[i], 0, memory_order_relaxed);
        x[i] = atomic_exchange_explicit(&hist_extra[i], 0, memory_order_relaxed);
        mx[i] = atomic_exchange_explicit(&hist_max[i], 0, memory_order_relaxed);
        tn += n[i], tb += b[i], tx += x[i];
    }
    if (!frames) frames = 1;
    LOG("[cmdhist] %llu lists, %llu frames: %llu records %.1f KB a frame (%.1f KB of it copied data, header %u bytes)\n",
        (unsigned long long)lists, (unsigned long long)frames, (unsigned long long)(tn / frames), tb / 1024.0 / frames,
        tx / 1024.0 / frames, (unsigned)sizeof(CmdRec));
    for (int shown = 0; shown < 16; shown++) {  // (the largest by bytes first)
        int best = -1;
        for (int i = 0; i <= CMD_COUNT; i++)
            if (b[i] && (best < 0 || b[i] > b[best])) best = i;
        if (best < 0) break;
        LOG("[cmdhist]   %-24s %7llu a frame, %7.1f KB a frame (data %6.1f KB), largest %u bytes\n", names[best],
            (unsigned long long)(n[best] / frames), b[best] / 1024.0 / frames, x[best] / 1024.0 / frames, mx[best]);
        b[best] = 0;
    }
}

// The copies' buffers come from a small pool, the render thread giving each back once its list has run: a fresh buffer
// per list - TOTK's are megabytes - grew by doubling reallocs and was shrunk by another, each copying the list so
// far, and freed by munmap; a simpleperf of Lookout Landing had the submitting thread spend 2/3 of its time in those
// copies (2026-11-28). A buffer starts at the last list's size. LARECOMP_AB=<n>:snappool, side 0: a buffer per list.
#define SNAP_HDR 16  // (the buffer's capacity, before its data)
#define SNAP_KEEP_MAX (8u << 20)
static pthread_mutex_t snap_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *snap_pool[8];
static int snap_npool;
static size_t snap_hint = 0x10000;  // (snap_pool_lock)
static SnapDataChunk *snap_data_pool[SNAP_DATA_POOL_MAX];
static int snap_data_npool;
static size_t snap_cap(const uint8_t *b) { return *(const size_t *)(b - SNAP_HDR); }
static bool snap_pool_on(void) { extern int vk_ab(const char *what); return vk_ab("snappool") != 0; }

static SnapDataChunk *snap_data_chunk_get(size_t want) {
    size_t cap = want > SNAP_DATA_CHUNK_SZ ? want : SNAP_DATA_CHUNK_SZ;
    SnapDataChunk *c = NULL;
    pthread_mutex_lock(&snap_pool_lock);
    for (int i = 0; i < snap_data_npool; i++) {
        if (snap_data_pool[i]->cap >= cap) {
            c = snap_data_pool[i];
            snap_data_pool[i] = snap_data_pool[--snap_data_npool];
            break;
        }
    }
    pthread_mutex_unlock(&snap_pool_lock);
    if (!c) {
        c = malloc(sizeof(SnapDataChunk) + cap);
        if (!c) return NULL;
        c->cap = cap;
    }
    c->next = NULL;
    c->used = 0;
    return c;
}

static void snap_data_put(SnapDataChunk *head) {
    while (head) {
        SnapDataChunk *c = head;
        head = head->next;
        c->next = NULL;
        if (c->cap <= SNAP_DATA_CHUNK_SZ) {
            pthread_mutex_lock(&snap_pool_lock);
            if (snap_data_npool < SNAP_DATA_POOL_MAX) {
                snap_data_pool[snap_data_npool++] = c;
                c = NULL;
            }
            pthread_mutex_unlock(&snap_pool_lock);
        }
        free(c);
    }
}

static uint8_t *snap_data_alloc(Snap *s, size_t n, size_t align) {
    if (!n || s->data_bytes + n > (size_t)HEAP_ASYNC_UI_LIST_MAX_BYTES) return NULL;
    if (align < 16) align = 16;
    SnapDataChunk *c = s->data_tail;
    if (c) {
        size_t off = (c->used + align - 1u) & ~(align - 1u);
        if (off + n <= c->cap) {
            c->used = off + n;
            s->data_bytes += n;
            return c->data + off;
        }
    }
    if (s->nchunks >= SNAP_DATA_MAX_CHUNKS) return NULL;
    c = snap_data_chunk_get(n + align);
    if (!c) return NULL;
    c->used = n;
    if (!s->data_head) s->data_head = s->data_tail = c;
    else { s->data_tail->next = c; s->data_tail = c; }
    s->nchunks++;
    s->data_bytes += n;
    return c->data;
}

static inline bool snap_guest_range_ok(uint64_t addr, uint64_t sz) {
    return sz > 0ull && addr >= GUEST_LO && addr < GUEST_HI && sz <= GUEST_HI - addr;
}

static uint64_t snap_copy_bytes(Snap *s, uint64_t addr, uint64_t sz, bool apply_inline) {
    if (!snap_guest_range_ok(addr, sz)) return 0ull;
    uint32_t slot = (uint32_t)(((addr >> 4) * 0x9E3779B97F4A7C15ull) >> 57) & (SNAP_DATA_DEDUP_N - 1u);
    SnapDedupEnt *de = &s->dedup[slot];
    if (de->gaddr == addr && de->glen >= sz && de->saddr) return de->saddr;
    uint8_t *dst = snap_data_alloc(s, (size_t)sz, 16);
    if (!dst) return 0ull;
    memcpy(dst, (const void *)(uintptr_t)addr, (size_t)sz);
    if (apply_inline && s->ninl > 0) {
        uint64_t a_end = addr + sz;
        for (int i = 0; i < s->ninl; i++) {
            uint64_t u_lo = s->inl[i].dst, u_hi = u_lo + s->inl[i].sz;
            if (u_hi <= addr || u_lo >= a_end) continue;
            uint64_t ov_lo = u_lo > addr ? u_lo : addr;
            uint64_t ov_hi = u_hi < a_end ? u_hi : a_end;
            memcpy(dst + (ov_lo - addr), s->b + s->inl[i].rec_data_off + (ov_lo - u_lo), (size_t)(ov_hi - ov_lo));
        }
    }
    de->gaddr = addr;
    de->glen = sz;
    de->saddr = (uint64_t)(uintptr_t)dst;
    return de->saddr;
}

static void snap_emit_rec(Snap *s, uint32_t op, const uint64_t x[8], const void *extra, uint32_t extra_len) {
    uint32_t sz = (uint32_t)(sizeof(CmdRec) + extra_len);
    if (s->n + sz > s->cap) {
        s->cap = (s->n + sz) * 2 > 0x10000 ? (s->n + sz) * 2 : 0x10000;
        s->b = snap_buf_grow(s->b, s->cap);
    }
    CmdRec *out = (CmdRec *)(s->b + s->n);
    memset(out, 0, sizeof(CmdRec));
    out->op = op;
    out->size = sz;
    if (x) memcpy(out->x, x, sizeof out->x);
    if (extra && extra_len) memcpy(out->extra, extra, extra_len);
    s->n += sz;
}

static void snap_emit_bind_ubo1(Snap *s, uint32_t sg, uint32_t slot, AsyncRange rg) {
    uint64_t x[8] = {sg, slot, 1, 0, 0, 0, 0, 0};
    snap_emit_rec(s, CMD_BIND_UNIFORM_BUFFERS, x, &rg, sizeof rg);
}

static void snap_emit_bind_vb1(Snap *s, uint32_t slot, AsyncRange rg) {
    uint64_t x[8] = {slot, 1, 0, 0, 0, 0, 0, 0};
    snap_emit_rec(s, CMD_BIND_VERTEX_BUFFERS, x, &rg, sizeof rg);
}

static void snap_update_ui2d(Snap *s) {
    s->cur_ui2d = (!s->rt_has_depth || s->rt_is_rs_out || (!s->ds_depth_test && s->ds_stencil_test));
}

static void snap_prepare_ui2d_draw(Snap *s, const CmdRec *r, bool indexed, bool has_verts, uint64_t *out_iaddr) {
    if (out_iaddr) *out_iaddr = 0ull;
    // 1. Snapshot every dirty bound VS/FS UBO (<= 64 KB) with inline CMD_UPDATE_UNIFORM_BUFFER replay.
    for (uint32_t sg = 0u; sg < 2u; sg++) {
        uint32_t m = s->ubuf_dirty[sg];
        while (m) {
            uint32_t slot = (uint32_t)__builtin_ctz(m);
            m &= m - 1u;
            AsyncRange ur = s->ubuf[sg][slot];
            if (ur.addr && ur.size) {
                uint64_t csz = ur.size > (uint64_t)HEAP_ASYNC_UI_UBO_MAX_BYTES ? (uint64_t)HEAP_ASYNC_UI_UBO_MAX_BYTES : ur.size;
                uint64_t sa = snap_copy_bytes(s, ur.addr, csz, true);
                if (sa) {
                    snap_emit_bind_ubo1(s, sg, slot, (AsyncRange){sa, csz});
                    s->ubuf_redirected[sg] |= 1u << slot;
                }
            }
        }
        s->ubuf_dirty[sg] = 0u;
    }
    if (!has_verts) return;
    // 2. Snapshot index buffer (for indexed UI/2D draws) and determine max vertex index.
    uint32_t max_v = 0u, base_inst = 0u, inst = 1u;
    bool have_max_v = false;
    if (!indexed) {
        uint32_t first = (uint32_t)r->x[1], count = (uint32_t)r->x[2];
        base_inst = (uint32_t)r->x[3];
        inst = (uint32_t)r->x[4] ? (uint32_t)r->x[4] : 1u;
        max_v = first + count;
        have_max_v = (count > 0u);
    } else {
        uint32_t itype = (uint32_t)r->x[1], count = (uint32_t)r->x[2];
        uint64_t iaddr = r->x[3];
        int32_t base_vertex = (int32_t)r->x[4];
        base_inst = (uint32_t)r->x[5];
        inst = (uint32_t)r->x[6] ? (uint32_t)r->x[6] : 1u;
        uint32_t isz = itype == 0u ? 1u : itype == 1u ? 2u : 4u;
        uint64_t ibytes = (uint64_t)count * isz;
        if (count > 0u && ibytes > 0ull && ibytes <= (uint64_t)HEAP_ASYNC_UI_VB_MAX_BYTES) {
            uint64_t sia = snap_copy_bytes(s, iaddr, ibytes, false);
            if (sia) {
                if (out_iaddr) *out_iaddr = sia;
                uint32_t mx = 0u;
                uint32_t restart = s->prim_restart ? s->restart_idx : 0xFFFFFFFFu;
                if (isz == 1u) {
                    const uint8_t *q = (const uint8_t *)(uintptr_t)sia;
                    for (uint32_t i = 0; i < count; i++) if ((!s->prim_restart || q[i] != 0xFFu) && q[i] > mx) mx = q[i];
                } else if (isz == 2u) {
                    const uint16_t *q = (const uint16_t *)(uintptr_t)sia;
                    uint16_t r16 = (uint16_t)restart;
                    for (uint32_t i = 0; i < count; i++) if ((!s->prim_restart || q[i] != r16) && q[i] > mx) mx = q[i];
                } else {
                    const uint32_t *q = (const uint32_t *)(uintptr_t)sia;
                    for (uint32_t i = 0; i < count; i++) if ((!s->prim_restart || q[i] != restart) && q[i] > mx) mx = q[i];
                }
                max_v = mx + 1u + (base_vertex > 0 ? (uint32_t)base_vertex : 0u);
                have_max_v = true;
            }
        }
    }
    // 3. Snapshot active UI/2D vertex streams (<= 256 KB reach; <= 64 KB full buffer deduplicated across draws).
    uint32_t smask = s->vattr_streams ? s->vattr_streams : 0xFFFFu;
    for (uint32_t m = smask; m; ) {
        uint32_t st_i = (uint32_t)__builtin_ctz(m);
        m &= m - 1u;
        AsyncRange vr = s->vbuf[st_i];
        if (!vr.addr) continue;
        uint64_t need = 0ull;
        if (vr.size > 0ull && vr.size <= (64ull << 10)) {
            need = vr.size;
        } else if (have_max_v) {
            uint32_t stride = (int)st_i < s->nstream ? s->vstride[st_i] : 0u;
            uint32_t div = (int)st_i < s->nstream ? s->vdiv[st_i] : 0u;
            if (!stride) need = 256ull;
            else if (div) need = vk_divisor_reach(stride, div, base_inst, inst) + 256ull;
            else need = (uint64_t)max_v * stride + 256ull;
            if (vr.size > 0ull && need > vr.size) need = vr.size;
        }
        if (!need || need > (uint64_t)HEAP_ASYNC_UI_VB_MAX_BYTES) continue;
        if (!(s->vbuf_dirty & (1u << st_i)) && (s->vbuf_redirected & (1u << st_i)) && s->vbuf_snap_len[st_i] >= need)
            continue;
        uint64_t sva = snap_copy_bytes(s, vr.addr, need, false);
        if (sva) {
            snap_emit_bind_vb1(s, st_i, (AsyncRange){sva, need});
            s->vbuf_redirected |= 1u << st_i;
            s->vbuf_snap_len[st_i] = need;
            s->vbuf_dirty &= ~(1u << st_i);
        }
    }
}

static void snap_restore_bindings(Snap *s) {
    for (uint32_t sg = 0u; sg < 2u; sg++) {
        uint32_t m = s->ubuf_redirected[sg];
        while (m) {
            uint32_t slot = (uint32_t)__builtin_ctz(m);
            m &= m - 1u;
            snap_emit_bind_ubo1(s, sg, slot, s->ubuf[sg][slot]);
        }
        s->ubuf_redirected[sg] = 0u;
    }
    uint32_t vm = s->vbuf_redirected;
    while (vm) {
        uint32_t slot = (uint32_t)__builtin_ctz(vm);
        vm &= vm - 1u;
        snap_emit_bind_vb1(s, slot, s->vbuf[slot]);
    }
    s->vbuf_redirected = 0u;
}
static uint8_t *snap_buf_grow(uint8_t *b, size_t want) {
    uint8_t *h = realloc(b ? b - SNAP_HDR : NULL, SNAP_HDR + want);
    if (!h) FATAL("vk: out of memory for a command list copy\n");
    *(size_t *)h = want;
    return h + SNAP_HDR;
}
static uint8_t *snap_buf_get(size_t want, bool pool) {
    uint8_t *b = NULL;
    if (pool) {
        pthread_mutex_lock(&snap_pool_lock);
        for (int i = 0; i < snap_npool; i++)
            if (snap_cap(snap_pool[i]) >= want) { b = snap_pool[i]; snap_pool[i] = snap_pool[--snap_npool]; break; }
        pthread_mutex_unlock(&snap_pool_lock);
    }
    return b ? b : snap_buf_grow(NULL, want);
}
static void snap_buf_put(uint8_t *b) {  // (the render thread, a list run)
    if (!b) return;
    extern bool vk_low_ram(void), vk_placed_tight_ram(void);
    uint64_t keep_max = heap_snap_keep_max_bytes(vk_low_ram(), vk_placed_tight_ram());
    if (snap_pool_on() && snap_cap(b) <= keep_max) {
        pthread_mutex_lock(&snap_pool_lock);
        if (snap_npool < (int)(sizeof snap_pool / sizeof *snap_pool)) {
            snap_pool[snap_npool++] = b;
            b = NULL;
        } else {  // (full: the smallest one goes instead, so a load's small lists don't keep the large ones out)
            int least = 0;
            for (int i = 1; i < snap_npool; i++)
                if (snap_cap(snap_pool[i]) < snap_cap(snap_pool[least])) least = i;
            if (snap_cap(b) > snap_cap(snap_pool[least])) {
                uint8_t *old = snap_pool[least];
                snap_pool[least] = b;
                b = old;
            }
        }
        pthread_mutex_unlock(&snap_pool_lock);
    }
    if (b) free(b - SNAP_HDR);
}

static void mark_fence(const CmdRec *r, uint64_t id) {
    NvnSync *s = HOST(NvnSync, r->x[1]);
    if (!s) { s = calloc(1, sizeof *s); SET_HOST(r->x[1], s); }
    s->signaled = 1;
    s->lseq = id;
}

static void snap_add(Snap *s, uint64_t p, int depth) {
    extern bool vk_tex_is_ui_out_target(const NvnTexture *t);
    for (int guard = 0; guard < 10000000; guard++) {
        const CmdRec *r = (const CmdRec *)(uintptr_t)p;
        if (r->op == CMD_END) return;
        if (r->op == CMD_JUMP) { p = r->x[0]; continue; }
        if (!r->size) return;
        if (r->op == CMD_CALL && depth < 8) {
            const uint64_t *h = (const uint64_t *)r->extra;
            for (uint64_t i = 0; i < r->x[0]; i++) snap_add(s, h[i], depth + 1);
        } else if (r->op == CMD_BIND_TEXTURES_DEFERRED && r->x[0] < 6 && r->x[1] < 32 && r->x[2] > 0 &&
                   snap_guest_range_ok(r->x[3], r->x[2] * 8ull)) {
            // Snapshot deferred texture handles at submit time (eliminating 1-frame-late guest pointer race).
            uint64_t n = r->x[2] < 32 - r->x[1] ? r->x[2] : 32 - r->x[1];
            uint64_t x[8] = {r->x[0], r->x[1], n, 0, 0, 0, 0, 0};
            snap_emit_rec(s, CMD_BIND_TEXTURES, x, (const void *)(uintptr_t)r->x[3], (uint32_t)(n * 8ull));
            if (s->hist) hist_note(CMD_BIND_TEXTURES, (uint32_t)(sizeof(CmdRec) + n * 8ull));
        } else {
            uint64_t snap_iaddr = 0ull;
            if (s->ui_snap) {
                switch (r->op) {
                case CMD_SET_RENDER_TARGETS: {
                    const AsyncRtRec *rt = (const AsyncRtRec *)r->extra;
                    s->rt_seen = true;
                    s->rt_has_depth = (rt->depth != 0);
                    s->rt_is_rs_out = (r->x[0] > 0 && rt->tex[0] &&
                                       vk_tex_is_ui_out_target((const NvnTexture *)(uintptr_t)rt->tex[0]));
                    snap_update_ui2d(s);
                    break;
                }
                case CMD_BIND_DEPTH_STENCIL:
                    s->ds_depth_test = (r->extra[0] != 0);
                    s->ds_stencil_test = (r->extra[3] != 0);
                    snap_update_ui2d(s);
                    break;
                case CMD_SET_PRIMITIVE_RESTART:
                    s->prim_restart = (r->x[0] != 0);
                    s->restart_idx = (uint32_t)r->x[1];
                    break;
                case CMD_BIND_VERTEX_ATTRIB: {
                    int na = (int)r->x[0] > 16 ? 16 : (int)r->x[0];
                    uint32_t mask = 0u;
                    for (int i = 0; i < na; i++) {
                        uint32_t a = 0;
                        memcpy(&a, r->extra + (size_t)i * 4u, 4);
                        uint32_t fmt = a & 0xFFu, stream = (a >> 8) & 0x1Fu;
                        if (fmt && stream < 16u) mask |= 1u << stream;
                    }
                    s->vattr_streams = mask;
                    break;
                }
                case CMD_BIND_VERTEX_STREAM: {
                    int ns = (int)r->x[0] > 16 ? 16 : (int)r->x[0];
                    s->nstream = ns;
                    for (int i = 0; i < ns; i++) {
                        memcpy(&s->vstride[i], r->extra + (size_t)i * 8u, 4);
                        memcpy(&s->vdiv[i], r->extra + (size_t)i * 8u + 4u, 4);
                    }
                    break;
                }
                case CMD_BIND_UNIFORM_BUFFERS:
                    if (r->x[0] < 2 && r->x[1] < 18 && r->x[2]) {
                        uint32_t sg = (uint32_t)r->x[0], first = (uint32_t)r->x[1];
                        uint32_t n = (uint32_t)(r->x[2] < 18 - first ? r->x[2] : 18 - first);
                        for (uint32_t i = 0; i < n; i++) {
                            AsyncRange nr;
                            memcpy(&nr, r->extra + (size_t)i * sizeof nr, sizeof nr);
                            s->ubuf[sg][first + i] = nr;
                            s->ubuf_dirty[sg] |= 1u << (first + i);
                            s->ubuf_redirected[sg] &= ~(1u << (first + i));
                        }
                    }
                    break;
                case CMD_BIND_VERTEX_BUFFERS:
                    if (r->x[0] < 16 && r->x[1]) {
                        uint32_t first = (uint32_t)r->x[0];
                        uint32_t n = (uint32_t)(r->x[1] < 16 - first ? r->x[1] : 16 - first);
                        for (uint32_t i = 0; i < n; i++) {
                            AsyncRange nr;
                            memcpy(&nr, r->extra + (size_t)i * sizeof nr, sizeof nr);
                            s->vbuf[first + i] = nr;
                            s->vbuf_dirty |= 1u << (first + i);
                            s->vbuf_redirected &= ~(1u << (first + i));
                            s->vbuf_snap_len[first + i] = 0ull;
                        }
                    }
                    break;
                case CMD_DRAW_ARRAYS:
                    if (s->cur_ui2d) snap_prepare_ui2d_draw(s, r, false, true, NULL);
                    break;
                case CMD_DRAW_ELEMENTS:
                    if (s->cur_ui2d) snap_prepare_ui2d_draw(s, r, true, true, &snap_iaddr);
                    break;
                case CMD_DRAW_TEXTURE:
                    if (s->cur_ui2d) snap_prepare_ui2d_draw(s, r, false, false, NULL);
                    break;
                default:
                    break;
                }
            }
            if (s->n + r->size > s->cap) {
                s->cap = (s->n + r->size) * 2 > 0x10000 ? (s->n + r->size) * 2 : 0x10000;
                s->b = snap_buf_grow(s->b, s->cap);
            }
            if (r->op == CMD_FENCE_SYNC && r->x[1] && s->nfence >= 0) {
                if (s->nfence < (int)(sizeof s->fence / sizeof *s->fence)) s->fence[s->nfence++] = s->n;
                else s->nfence = -1;
            } else if (r->op == CMD_CALL) s->nfence = -1;
            if (!s->has_draw &&
                (r->op == CMD_DRAW_ARRAYS || r->op == CMD_DRAW_ELEMENTS ||
                 r->op == CMD_DRAW_ARRAYS_INDIRECT || r->op == CMD_DRAW_ELEMENTS_INDIRECT ||
                 r->op == CMD_DRAW_TEXTURE || r->op == CMD_COPY_TEXTURE_TO_TEXTURE ||
                 r->op == CMD_COPY_TEXTURE_TO_BUFFER || r->op == CMD_DISPATCH ||
                 r->op == CMD_DISPATCH_INDIRECT))
                s->has_draw = true;
            size_t rec_off = s->n;
            memcpy(s->b + rec_off, r, r->size);
            if (snap_iaddr) ((CmdRec *)(s->b + rec_off))->x[3] = snap_iaddr;
            s->n += r->size;
            if (s->ui_snap && r->op == CMD_UPDATE_UNIFORM_BUFFER && r->x[3] > 0) {
                uint64_t dst = r->x[0] + r->x[2], sz = r->x[3];
                if (s->ninl < SNAP_INLINE_UPD_MAX)
                    s->inl[s->ninl++] = (SnapInlineUpd){dst, sz, rec_off + offsetof(CmdRec, extra)};
                for (int i = 0; i < SNAP_DATA_DEDUP_N; i++) {
                    if (s->dedup[i].saddr && heap_ubo_range_overlaps(s->dedup[i].gaddr, s->dedup[i].glen, dst, dst + sz))
                        s->dedup[i].saddr = 0ull;
                }
                for (uint32_t sg = 0u; sg < 2u; sg++) {
                    for (uint32_t sl = 0u; sl < 18u; sl++) {
                        if (s->ubuf[sg][sl].addr && s->ubuf[sg][sl].size &&
                            heap_ubo_range_overlaps(s->ubuf[sg][sl].addr, s->ubuf[sg][sl].size, dst, dst + sz))
                            s->ubuf_dirty[sg] |= 1u << sl;
                    }
                }
            }
            if (s->hist) hist_note(r->op, r->size);
        }
        p += r->size;
    }
}
static uint8_t *snap_list(uint64_t handle, Snap *s) {
    static int hist = -1;
    if (hist < 0) hist = getenv("LARECOMP_CMD_HIST") && atoi(getenv("LARECOMP_CMD_HIST")) != 0;
    static int ui_snap_env = -1;
    if (ui_snap_env < 0) {
        ui_snap_env = heap_async_ui_snap_env_on(getenv("LARECOMP_ASYNC_UI_SNAP")) ? 1 : 0;
        if (ui_snap_env) LOG("[vk] async UI/2D submit-snapshot active (UBOs <= 64 KB, VBs/IBs <= 256 KB, deferred tex)\n");
    }
    s->hist = hist;
    s->ui_snap = ui_snap_env != 0;
    s->cur_ui2d = atomic_load_explicit(&g_snap_last_ui2d, memory_order_relaxed);
    s->rt_has_depth = !s->cur_ui2d;
    s->ds_depth_test = true;
    bool pool = snap_pool_on();
    pthread_mutex_lock(&snap_pool_lock);
    size_t want = pool ? snap_hint : 0x10000;
    pthread_mutex_unlock(&snap_pool_lock);
    s->b = snap_buf_get(want, pool);
    s->cap = snap_cap(s->b);
    snap_add(s, handle, 0);
    if (s->ui_snap && (s->ubuf_redirected[0] || s->ubuf_redirected[1] || s->vbuf_redirected))
        snap_restore_bindings(s);
    size_t need = s->n + sizeof(CmdRec);
    if (need > s->cap) s->b = snap_buf_grow(s->b, s->cap = need);
    if (pool) {  // (the next list: about this one's size)
        pthread_mutex_lock(&snap_pool_lock);
        snap_hint = need + need / 4;
        pthread_mutex_unlock(&snap_pool_lock);
    }
    memset(s->b + s->n, 0, sizeof(CmdRec));  // CMD_END
    ((CmdRec *)(s->b + s->n))->size = sizeof(CmdRec);
    return s->b;
}

void vk_async_execute(uint64_t handle) {
    static int no_copy = -1;  // (LARECOMP_NO_LIST_COPY, read once: this runs for every list)
    if (no_copy < 0) no_copy = getenv("LARECOMP_NO_LIST_COPY") != NULL;
    extern int vk_ab(const char *what);
    int ab_side = vk_ab(NULL);
    uint64_t snap_t0 = ab_side >= 0 ? plat_now_ns() : 0;
    Snap s = {0};
    uint8_t *copy = no_copy ? NULL : snap_list(handle, &s);
    if (ab_side >= 0) {   // (the copies' time on this thread, per LARECOMP_AB side, logged every 300 lists)
        static uint64_t ns[3], nl[3], total;
        int side = ab_side + 1;
        ns[side] += plat_now_ns() - snap_t0, nl[side]++;
        if (!(++total % 300)) {
            LOG("[vk] list copies: off %llu lists %.1f ms | ab0 %llu lists %.1f ms | ab1 %llu lists %.1f ms\n",
                (unsigned long long)nl[0], ns[0] / 1e6, (unsigned long long)nl[1], ns[1] / 1e6, (unsigned long long)nl[2], ns[2] / 1e6);
            memset(ns, 0, sizeof ns), memset(nl, 0, sizeof nl);
        }
    }
    if (copy) handle = (uint64_t)(uintptr_t)copy;
    void *tex_pkts[64];
    int n_tex_pkts = 0;
    {
        extern bool vk_font_atlas_has_active(void);
        extern int vk_font_atlas_capture_collect(void **out_pkts, int max_pkts);
        if ((s.has_draw || !copy) && vk_font_atlas_has_active())
            n_tex_pkts = vk_font_atlas_capture_collect(tex_pkts, 64);
    }
    {
        static int hist = -1;
        static _Atomic uint64_t lists;
        if (hist < 0) hist = getenv("LARECOMP_CMD_HIST") && atoi(getenv("LARECOMP_CMD_HIST")) != 0;
        if (hist && copy) {
            uint64_t k = atomic_fetch_add_explicit(&lists, 1, memory_order_relaxed) + 1;
            if (!(k % 3000)) hist_report(3000);
        }
    }
    pthread_mutex_lock(&p_lock);
    push_texregs();
    for (int i = 0; i < n_tex_pkts; i++) push(REQ_TEXFLUSH, 0, tex_pkts[i]);
    if (s.rt_seen) atomic_store_explicit(&g_snap_last_ui2d, s.cur_ui2d, memory_order_relaxed);
    pthread_mutex_lock(&q_lock);
    uint64_t next = q_tail + 1;  // (the id the push gets: the list's fences carry it before the render thread sees them)
    pthread_mutex_unlock(&q_lock);
    if (copy && s.nfence >= 0)
        for (int i = 0; i < s.nfence; i++) mark_fence((const CmdRec *)(copy + s.fence[i]), next);
    else mark_fences(handle, next, 0);
    push_ex(REQ_EXEC, handle, copy, s.data_head);  // (the render thread frees copy and data_head once run)
    pthread_mutex_unlock(&p_lock);
}

void vk_async_present(NvnTexture *t) {
    pthread_mutex_lock(&p_lock);
    atomic_store_explicit(&g_snap_last_ui2d, false, memory_order_relaxed);
    push_texregs();
    push(REQ_PRESENT, 0, t);
    pthread_mutex_unlock(&p_lock);
}

uint64_t vk_async_fence(uint64_t guest_sync) {
    pthread_mutex_lock(&p_lock);
    push_texregs();
    uint64_t id = push(REQ_FENCE, guest_sync, NULL);
    pthread_mutex_unlock(&p_lock);
    return id;
}

void vk_async_texflush(void *pkt) {
    if (!pkt) return;
    pthread_mutex_lock(&p_lock);
    push_texregs();
    push(REQ_TEXFLUSH, 0, pkt);
    pthread_mutex_unlock(&p_lock);
}
#else
typedef int vk_async_unused;  // (Android only)
#endif
