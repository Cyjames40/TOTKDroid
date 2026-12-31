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
#include "watchdog.h"
#include "heap_vb_policy.h"

enum { REQ_EXEC, REQ_PRESENT, REQ_FENCE, REQ_TEXREG, REQ_TEXFLUSH };
static void snap_buf_put(uint8_t *b);  // (below: a list copy's buffer back to the pool)
typedef struct { int type; uint64_t a; void *p; uint64_t id; } Req;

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
bool vk_has_unsubmitted_main_work(void);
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
            // Only flush on empty queue when real draw/command work (main_begun) is pending, or a waiter/fence
            // explicitly asked for a flush: standalone REQ_TEXFLUSH (upload_begun only) coalesces cleanly with
            // the immediately following REQ_EXEC instead of firing extra VK_FLUSH_FENCE submits.
            if (vk_has_unsubmitted_main_work() ||
                (vk_has_unsubmitted_work() && (vk_async_has_waiters() || vk_async_flush_needed(vk_pending_seq())))) {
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
        if (r.type == REQ_TEXREG) nvn_texreg_apply(r.p);
        else if (r.type == REQ_TEXFLUSH) vk_font_atlas_apply_flush(r.p);
        else {
            vk_tl(r.type == REQ_EXEC ? "render: list start" : r.type == REQ_PRESENT ? "render: present start" : "render: fence", r.id, 0);
            if (r.type == REQ_EXEC) { vk_execute_now(r.a); snap_buf_put(r.p); }  // (r.p: the list copy, vk_async_execute)
            else if (r.type == REQ_PRESENT) vk_present_now((NvnTexture *)r.p);
            if (r.type != REQ_FENCE) vk_tl(r.type == REQ_EXEC ? "render: list end" : "render: present end", r.id, 0);
            else if (r.type == REQ_FENCE) {
                if (r.a) {
                    nvn_sync_set_seq(r.a, renderer_fence_seq());
                    if (vk_async_has_waiters() || vk_async_flush_needed(vk_pending_seq()))
                        vk_submit_for_fence();
                } else {
                    vk_submit_for_fence();
                }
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
        __atomic_store_n(&q_done, r.id, __ATOMIC_RELEASE);
        if (r.type == REQ_PRESENT) q_presents--;
        pthread_cond_broadcast(&q_less);
    }
    return NULL;
}

static uint64_t push(int type, uint64_t a, void *p) {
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
    q[(id - 1) % QN] = (Req){type, a, p, id};
    if (type == REQ_PRESENT) q_presents++;
    pthread_cond_signal(&q_more);
    pthread_mutex_unlock(&q_lock);
    return id;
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

// Present-tail translation barrier: waits ONLY until the render thread finishes CPU translation of Frame N's
// final REQ_EXEC (id), WITHOUT bumping g_async_waiters (so Frame N's final UI list coalesces cleanly into
// REQ_PRESENT instead of triggering an extra VK_FLUSH_FENCE submit) and WITHOUT waiting on REQ_PRESENT or GPU.
static void vk_async_wait_exec_id(uint64_t id) {
    if (!id || !g_vk_render_started || vk_async_is_render_thread()) return;
    if (__atomic_load_n(&q_done, __ATOMIC_ACQUIRE) >= id) return;
    uint64_t pw_t0 = vk_profile_on() ? plat_now_ns() : 0;
    WdMark wm = vk_wd_enter(WD_G_WAIT_ID, id);
    kernel_blocking_begin();
    pthread_mutex_lock(&q_lock);
    while (q_done < id) pthread_cond_wait(&q_less, &q_lock);
    pthread_mutex_unlock(&q_lock);
    kernel_blocking_end();
    vk_wd_leave(wm);
    if (pw_t0) vk_profile_add_game_wait(plat_now_ns() - pw_t0);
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

// p17 SIGSEGV-fix: safely submit any unsubmitted render-thread command buffer from a non-render thread (e.g.
// nvnMemoryPoolFinalize / nvnBufferFinalize waiting on a pending gpu_buffer_copy) without calling renderer_flush()
// off-thread while the render thread owns subs[cur_sub] and replay state.
void vk_async_flush_sub(void) {
    if (!g_vk_render_started || vk_async_is_render_thread()) {
        extern void renderer_submit(void);
        renderer_submit();
        return;
    }
    uint64_t id = push(REQ_FENCE, 0, NULL);
    vk_async_wait_id(id);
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
typedef struct {
    uint64_t tex[8];
    NvnTextureView views[8];
    uint8_t has_view[8];
    uint64_t depth;
    NvnTextureView dview;
    uint8_t has_dview;
} AsyncRtRec;

typedef struct {
    uint8_t *b;
    size_t n, cap;
    size_t fence[64];
    int nfence;
    bool hist;
    bool has_draw;
    bool draw_before_rt;
    bool saw_rt;
    bool has_ui_rt;
    bool end_rt_ui;
} Snap;

// Per-frame tracking on producer side (under p_lock / plain atomic reads for font-capture gating):
static uint64_t g_last_exec_id;
static uint64_t g_fa_frame_gen = 1;
static uint64_t g_fa_captured_gen;
static uint32_t g_fa_captured_cnt;
static uint8_t g_last_rt_ui;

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
static size_t snap_cap(const uint8_t *b) { return *(const size_t *)(b - SNAP_HDR); }
static bool snap_pool_on(void) { extern int vk_ab(const char *what); return vk_ab("snappool") != 0; }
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
    extern uint8_t vk_tex_ui_snap_kind(uint32_t ncolor, const NvnTexture *t0);
    for (int guard = 0; guard < 10000000; guard++) {
        const CmdRec *r = (const CmdRec *)(uintptr_t)p;
        if (r->op == CMD_END) return;
        if (r->op == CMD_JUMP) { p = r->x[0]; continue; }
        if (!r->size) return;
        if (r->op == CMD_CALL && depth < 8) {
            const uint64_t *h = (const uint64_t *)r->extra;
            for (uint64_t i = 0; i < r->x[0]; i++) snap_add(s, h[i], depth + 1);
        } else {
            if (r->op == CMD_SET_RENDER_TARGETS) {
                const AsyncRtRec *rt = (const AsyncRtRec *)r->extra;
                const NvnTexture *t0 = (r->x[0] > 0 && rt->tex[0]) ? (const NvnTexture *)(uintptr_t)rt->tex[0] : NULL;
                // Track BOTH full-res RS_OUT/DISPLAY UI targets AND offscreen single-mip LDR UI layout caches
                // so mid-frame offscreen text/banner layout passes also trigger submit-time glyph capture.
                bool is_ui = vk_tex_ui_snap_kind((uint32_t)r->x[0], t0) != HEAP_UI_RT_NONE;
                s->saw_rt = true;
                s->end_rt_ui = is_ui;
                if (is_ui) s->has_ui_rt = true;
            }
            if (s->n + r->size > s->cap) {
                s->cap = (s->n + r->size) * 2 > 0x10000 ? (s->n + r->size) * 2 : 0x10000;
                s->b = snap_buf_grow(s->b, s->cap);
            }
            if (r->op == CMD_FENCE_SYNC && r->x[1] && s->nfence >= 0) {
                if (s->nfence < (int)(sizeof s->fence / sizeof *s->fence)) s->fence[s->nfence++] = s->n;
                else s->nfence = -1;
            } else if (r->op == CMD_CALL) s->nfence = -1;
            if (r->op == CMD_DRAW_ARRAYS || r->op == CMD_DRAW_ELEMENTS ||
                r->op == CMD_DRAW_ARRAYS_INDIRECT || r->op == CMD_DRAW_ELEMENTS_INDIRECT ||
                r->op == CMD_DRAW_TEXTURE || r->op == CMD_COPY_TEXTURE_TO_TEXTURE ||
                r->op == CMD_COPY_TEXTURE_TO_BUFFER || r->op == CMD_DISPATCH ||
                r->op == CMD_DISPATCH_INDIRECT) {
                s->has_draw = true;
                if (!s->saw_rt) s->draw_before_rt = true;
            }
            memcpy(s->b + s->n, r, r->size);
            s->n += r->size;
            if (s->hist) hist_note(r->op, r->size);
        }
        p += r->size;
    }
}
static uint8_t *snap_list(uint64_t handle, Snap *s) {
    static int hist = -1;
    if (hist < 0) hist = getenv("LARECOMP_CMD_HIST") && atoi(getenv("LARECOMP_CMD_HIST")) != 0;
    s->hist = hist;
    bool pool = snap_pool_on();
    pthread_mutex_lock(&snap_pool_lock);
    size_t want = pool ? snap_hint : 0x10000;
    pthread_mutex_unlock(&snap_pool_lock);
    s->b = snap_buf_get(want, pool);
    s->cap = snap_cap(s->b);
    snap_add(s, handle, 0);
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

void vk_async_reset(void) {
    pthread_mutex_lock(&p_lock);
    g_last_exec_id = 0;
    __atomic_store_n(&g_last_rt_ui, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fa_captured_gen, 0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fa_captured_cnt, 0u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&p_lock);
}

void vk_async_execute(uint64_t handle) {
    static int no_copy = -1;  // (LARECOMP_NO_LIST_COPY, read once: this runs for every list)
    if (no_copy < 0) no_copy = getenv("LARECOMP_NO_LIST_COPY") != NULL;
    static int fa_once = -1;
    if (fa_once < 0) fa_once = heap_font_capture_per_frame_env_on(getenv("LARECOMP_FONT_CAPTURE_PER_FRAME")) ? 1 : 0;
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
        // Gate the 8 MB glyph-atlas scan so it runs ONLY on UI-targeted lists (HEAP_UI_RT_OUT / HEAP_UI_RT_OFFSCREEN_LDR,
        // or continuation lists drawing before their first CMD_SET_RENDER_TARGETS while g_last_rt_ui is active), never on
        // 3D shadow/G-buffer/lighting lists, while allowing up to HEAP_FONT_CAPTURE_MAX_PER_FRAME UI lists per frame so
        // mid-frame offscreen UI layout caches and broken-shield / Flurry Rush / pickup banners never miss new glyphs.
        bool prev_rt_ui = __atomic_load_n(&g_last_rt_ui, __ATOMIC_ACQUIRE) != 0;
        uint64_t fgen = __atomic_load_n(&g_fa_frame_gen, __ATOMIC_ACQUIRE);
        uint64_t cgen = __atomic_load_n(&g_fa_captured_gen, __ATOMIC_ACQUIRE);
        uint32_t ccnt = __atomic_load_n(&g_fa_captured_cnt, __ATOMIC_ACQUIRE);
        if (heap_font_capture_should_run(!copy, s.has_draw, s.has_ui_rt, s.draw_before_rt, prev_rt_ui,
                                         fa_once != 0, fgen, cgen, ccnt) &&
            vk_font_atlas_has_active()) {
            n_tex_pkts = vk_font_atlas_capture_collect(tex_pkts, 64);
            if (cgen != fgen) {
                __atomic_store_n(&g_fa_captured_cnt, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&g_fa_captured_gen, fgen, __ATOMIC_RELEASE);
            } else {
                __atomic_fetch_add(&g_fa_captured_cnt, 1u, __ATOMIC_RELEASE);
            }
        }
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
    if (s.saw_rt) __atomic_store_n(&g_last_rt_ui, s.end_rt_ui ? 1 : 0, __ATOMIC_RELEASE);
    push_texregs();
    for (int i = 0; i < n_tex_pkts; i++) push(REQ_TEXFLUSH, 0, tex_pkts[i]);
    pthread_mutex_lock(&q_lock);
    uint64_t next = q_tail + 1;  // (the id the push gets: the list's fences carry it before the render thread sees them)
    pthread_mutex_unlock(&q_lock);
    if (copy && s.nfence >= 0)
        for (int i = 0; i < s.nfence; i++) mark_fence((const CmdRec *)(copy + s.fence[i]), next);
    else mark_fences(handle, next, 0);
    g_last_exec_id = push(REQ_EXEC, handle, copy);  // (the render thread frees the copy once run)
    pthread_mutex_unlock(&p_lock);
}

void vk_async_present(NvnTexture *t) {
    static int present_sync = -1;
    if (present_sync < 0) {
        present_sync = heap_async_present_sync_env_on(getenv("LARECOMP_ASYNC_PRESENT_SYNC")) ? 1 : 0;
        if (present_sync) LOG("[vk] async present-tail translation sync active (LARECOMP_ASYNC_PRESENT_SYNC=1)\n");
    }
    pthread_mutex_lock(&p_lock);
    push_texregs();
    uint64_t exec_id = g_last_exec_id;
    // Clear g_last_rt_ui across the frame boundary so Frame N's ending RS_OUT target never falsely triggers
    // a premature glyph-atlas scan on Frame N+1's first 3D command list before nn::ui2d writes Frame N+1's glyphs.
    __atomic_store_n(&g_last_rt_ui, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fa_captured_cnt, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_fa_frame_gen, 1ull, __ATOMIC_RELEASE);
    push(REQ_PRESENT, 0, t);
    pthread_mutex_unlock(&p_lock);
    // Wait ONLY for Frame N's final REQ_EXEC CPU translation (not REQ_PRESENT / swapchain / GPU) so Frame N+1
    // cannot overwrite Frame N's UI UBOs, VBs, glyph atlas, or texture_pool while Frame N is still translating.
    if (present_sync && exec_id) vk_async_wait_exec_id(exec_id);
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
