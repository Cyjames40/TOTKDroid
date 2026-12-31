// GPU clock floor through the kernel driver (KGSL) for Turnip on Adreno. Extended with the "beat" from
// BOTWRecompAndroid's gpu_floor.c (same author, MIT); the idea of the beat is Peanuts Native's (GPL-3.0-or-later; its
// code was read for the kernel ABI and the idea only, this is written here).
//
// Why a floor: Turnip has no VK_QCOM_queue_perf_hint, and the ADPF session (platform/android.c) does not raise the GPU
// clock. When the GPU idles between frames its clock drops, and the next frame then costs more GPU time (the "clock
// trap", 21.8 against 12.3 ms in the cave).
//
// The constraint. IOCTL_KGSL_SETPROPERTY KGSL_PROP_PWR_CONSTRAINT {KGSL_CONSTRAINT_PWRLEVEL, context, level}: level 1 =
// the highest clock, 2-100 = a floor at that % of it (GMU DCVS, the Adreno 8xx; host-DCVS kernels take only 1). A
// descriptor may set it only on contexts it owns, so Turnip's contexts are those this process's /dev/kgsl-3d0 descriptors
// own after vkCreateDevice and did not own before (one per VkQueue); the ownership test is the same ioctl with
// KGSL_CONSTRAINT_NONE. The rule reaches the GMU only while the context is registered, so it is sent again every 30
// frames.
//
// The beat. On host-DCVS kernels (e.g. Adreno 730, Adreno 830 - the kernel takes the constraint and the clock does not
// move) the constraint is applied only to commands of a context created with KGSL_CONTEXT_PWR_CONSTRAINT (0x800) or
// carrying that flag, and Turnip sets neither. So this file opens a descriptor of its own, creates a context with the
// flag, puts the constraint on it, and submits one CP_NOP there (from the render thread, at most every 8 ms, from the
// submissions). Each submission applies the constraint device-wide; the kernel holds the clock until the command has
// retired and its idle interval has passed (~80 ms), so the floor lapses by itself when no frames come.
//
// Policy (Video > "GPU clock floor", settings.h gpu_floor): Off (default: the GPU clock dominates the watts, so it
// heats and drains), On (held while frames come), Auto: held while frames miss their deadline (the present interval
// longer than the frame rate's period by 12 %), released after a hold of 300 frames in which none did; if the release is
// followed by misses within 300 frames the next hold doubles (up to 4800), so a frame that needs the clock does not
// oscillate. Binary: host-DCVS kernels take no step in between.
//
// LARECOMP_GPU_FLOOR=0 / 1 / auto (over the setting; a number 2-100: On, as that % of the highest clock where the
//   kernel takes it - GMU DCVS - else the highest).
// LARECOMP_GPU_FLOOR_BEAT=0: no beat (the constraint alone); LARECOMP_GPU_FLOOR_BEAT_MS=<n>: its period (8).
// LARECOMP_GPUFLOOR_SMART=0: legacy miss-only auto mode (default 1: mode auto raises floor 1 when recent GPU wait
//   reaches >= 10% of elapsed frame time with < 5% 2-window exit hysteresis, and drops to floor 0 when CPU-bound or over thermal ceiling).
// LARECOMP_GPUFLOOR_MAX_TEMP=<C or mC>: hard battery/chassis thermal ceiling for mode auto (default 43000 mC / 43.0 C,
//   plus Android PowerManager CRITICAL thermal >= 4; thermal 3 allows gentle recovery while batt < 42.5 C; 0 disables).
// LARECOMP_AB=<n>:gpufloor: on (the mode above, On if it is off) on side 1, off on side 0, every n frames.
// LARECOMP_LOG_GPU_FLOOR=1: each change, and the GPU clock every 2 s (every 10 s while the floor is on, whatever the
//   variable). A line "[gpufloor] clock N MHz ... floor 0/1" is what the phone A/B reads.
// Anything that fails (no /dev/kgsl-3d0, a refused ioctl, not Turnip) is logged once and leaves the floor off.
#ifdef __ANDROID__
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "vk.h"
#include "gpu_floor_smart.h"
#include "../../platform.h"
#include "../../rt.h"
#include "../../settings.h"

// msm_kgsl.h (uapi), the parts used here
struct kgsl_dc { unsigned int type, context_id; void *data; size_t size; };
struct kgsl_gp { unsigned int type; void *value; size_t sizebytes; };
struct kgsl_ctx_create { unsigned int flags, id; };
struct kgsl_mem_alloc { unsigned int id, flags; size_t size, mmapsize; unsigned long gpuaddr, pad[2]; };
struct kgsl_cmd_obj { uint64_t offset, gpuaddr, size; unsigned int flags, id; };
struct kgsl_gpu_cmd {
    uint64_t flags, cmdlist;
    unsigned int cmdsize, numcmds;
    uint64_t objlist;
    unsigned int objsize, numobjs;
    uint64_t synclist;
    unsigned int syncsize, numsyncs, context_id, timestamp;
};
#define KGSL_IOCTL_SETPROPERTY _IOW(0x09, 0x32, struct kgsl_gp)
#define KGSL_IOCTL_CTX_CREATE _IOWR(0x09, 0x13, struct kgsl_ctx_create)
#define KGSL_IOCTL_MEM_ALLOC _IOWR(0x09, 0x34, struct kgsl_mem_alloc)
#define KGSL_IOCTL_GPU_COMMAND _IOWR(0x09, 0x4A, struct kgsl_gpu_cmd)
#define KGSL_PROP_PWR_CONSTRAINT 0x12
#define KGSL_CTX_NO_GMEM_ALLOC 0x2u
#define KGSL_CTX_PREAMBLE 0x10u
#define KGSL_CTX_PWR_CONSTRAINT 0x800u
#define KGSL_CMDLIST_IB 0x1u
#define CP_NOP_PACKET 0x70108000u  // type-7 packet, CP_NOP, no payload, parity bits included
enum { KG_FDS = 4, KG_IDS = 1024, KG_CTX = 8 };

static int kg_fd[KG_FDS], kg_nfd;
static uint8_t kg_own[KG_FDS][KG_IDS / 8];
static int was_fd[KG_FDS], was_n;
static uint8_t was_own[KG_FDS][KG_IDS / 8];
static struct { int fd; unsigned id; } kg[KG_CTX];
static int kg_n, kg_host, is_turnip;

static int ioc(int fd, unsigned long req, void *arg) {
    int r;
    do r = ioctl(fd, req, arg);
    while (r < 0 && (errno == EINTR || errno == EAGAIN));
    return r < 0 ? -errno : 0;
}

static int kg_set(int fd, unsigned id, int type, unsigned level) {
    unsigned lv = level;
    struct kgsl_dc c = {(unsigned)type, id, &lv, sizeof lv};
    struct kgsl_gp g = {KGSL_PROP_PWR_CONSTRAINT, &c, sizeof c};
    return ioc(fd, KGSL_IOCTL_SETPROPERTY, &g);
}

static void kg_scan(void) {  // this process's descriptors on /dev/kgsl-3d0 and the context ids each owns
    kg_nfd = 0;
    DIR *d = opendir("/proc/self/fd");
    if (!d) return;
    struct dirent *de;
    char path[64], to[64];
    while ((de = readdir(d)) && kg_nfd < KG_FDS) {
        int fd = atoi(de->d_name);
        if (fd <= 2) continue;
        snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
        ssize_t n = readlink(path, to, sizeof to - 1);
        if (n <= 0) continue;
        to[n] = 0;
        if (!strncmp(to, "/dev/kgsl-3d", 12)) kg_fd[kg_nfd++] = fd;
    }
    closedir(d);
    for (int i = 0; i < kg_nfd; i++) {
        memset(kg_own[i], 0, sizeof kg_own[i]);
        for (unsigned id = 1; id < KG_IDS; id++)
            if (!kg_set(kg_fd[i], id, 0, 0)) kg_own[i][id / 8] |= (uint8_t)(1u << (id % 8));
    }
}

// ---- the policy's inputs: the mode (-1: the setting), 0 off, 1 on, 2 auto; pct: the level asked by a number
static int env_mode(int *pct) {
    static int mode = -2, p = 100;
    if (mode == -2) {
        const char *e = getenv("LARECOMP_GPU_FLOOR");
        if (!e || !*e) mode = -1;
        else if (!strcmp(e, "auto")) mode = 2;
        else {
            int v = atoi(e);
            mode = v <= 0 ? 0 : 1;
            if (v >= 2) p = v > 100 ? 100 : v;
        }
    }
    *pct = p;
    return mode;
}

static bool log_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("LARECOMP_LOG_GPU_FLOOR") && atoi(getenv("LARECOMP_LOG_GPU_FLOOR"));
    return v;
}

// ---- the beat: a kernel context of its own with KGSL_CONTEXT_PWR_CONSTRAINT and one CP_NOP now and then
static pthread_mutex_t beat_mu = PTHREAD_MUTEX_INITIALIZER;
static int beat_state;  // 0 not set up, 1 ready, -1 off (failed, or switched off)
static int beat_fd = -1;
static unsigned beat_ctx, beat_buf_id;
static uint64_t beat_va, beat_last, beat_count, beat_fail;
static _Atomic int beat_wanted;  // (the game thread's policy: the render thread's submissions beat while it is set)
static _Atomic long beat_period_ms = GPUFLOOR_BEAT_COOL_MS;  // p18: 8 ms cool, 10 ms warm/thermal-3 (unless env overrides)
static _Atomic bool g_gpufloor_os_clamped;

bool vk_gpu_floor_os_clamped(void) {
    return atomic_load_explicit(&g_gpufloor_os_clamped, memory_order_relaxed);
}

static bool beat_enabled(void) {
    const char *e = getenv("LARECOMP_GPU_FLOOR_BEAT");
    return !e || atoi(e) != 0;
}

static int beat_setup(void) {  // (beat_mu held)
    if (!beat_enabled()) {
        LOG("[gpufloor] beat: off (LARECOMP_GPU_FLOOR_BEAT=0)\n");
        return -1;
    }
    beat_fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
    if (beat_fd < 0) {
        LOG("[gpufloor] beat: /dev/kgsl-3d0 not opened (%d): off\n", errno);
        return -1;
    }
    struct kgsl_ctx_create c = {KGSL_CTX_NO_GMEM_ALLOC | KGSL_CTX_PREAMBLE | KGSL_CTX_PWR_CONSTRAINT, 0};
    int r = ioc(beat_fd, KGSL_IOCTL_CTX_CREATE, &c);
    if (r) {
        LOG("[gpufloor] beat: no kernel context (%d): off\n", r);
        goto fail;
    }
    beat_ctx = c.id;
    struct kgsl_mem_alloc a = {0};
    a.size = 4096;
    r = ioc(beat_fd, KGSL_IOCTL_MEM_ALLOC, &a);
    if (r || !a.gpuaddr) {
        LOG("[gpufloor] beat: no command buffer (%d): off\n", r);
        goto fail;
    }
    beat_buf_id = a.id;
    beat_va = a.gpuaddr;
    void *m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, beat_fd, (off_t)a.id << 12);
    if (m == MAP_FAILED) {
        LOG("[gpufloor] beat: the command buffer is not mapped (%d): off\n", errno);
        goto fail;
    }
    for (int i = 0; i < 4; i++) ((volatile uint32_t *)m)[i] = CP_NOP_PACKET;
    munmap(m, 4096);
    r = kg_set(beat_fd, beat_ctx, 1, 1);
    if (r) {
        LOG("[gpufloor] beat: the constraint was refused (%d): off\n", r);
        goto fail;
    }
    LOG("[gpufloor] beat: kernel context %u with KGSL_CONTEXT_PWR_CONSTRAINT, one CP_NOP at most every %d ms\n", beat_ctx,
        getenv("LARECOMP_GPU_FLOOR_BEAT_MS") ? atoi(getenv("LARECOMP_GPU_FLOOR_BEAT_MS")) : 8);
    return 1;
fail:
    close(beat_fd);  // (closing the descriptor destroys its context and frees its memory)
    beat_fd = -1;
    return -1;
}

void vk_gpu_floor_beat(void) {  // (exec.c, each submission, on the render thread)
    if (!atomic_load_explicit(&beat_wanted, memory_order_relaxed) || beat_state < 0) return;
    long ms = atomic_load_explicit(&beat_period_ms, memory_order_relaxed);
    if (ms < 1) ms = GPUFLOOR_BEAT_COOL_MS;
    uint64_t now = plat_now_ns();
    if (beat_state && now - beat_last < (uint64_t)ms * 1000000ull) return;
    pthread_mutex_lock(&beat_mu);
    if (!beat_state) beat_state = beat_setup();
    if (beat_state > 0) {
        struct kgsl_cmd_obj o = {0, beat_va, 4, KGSL_CMDLIST_IB, beat_buf_id};
        struct kgsl_gpu_cmd gc = {0};
        gc.flags = KGSL_CTX_PWR_CONSTRAINT;
        gc.cmdlist = (uint64_t)(uintptr_t)&o;
        gc.cmdsize = sizeof o;
        gc.numcmds = 1;
        gc.context_id = beat_ctx;
        int r = ioc(beat_fd, KGSL_IOCTL_GPU_COMMAND, &gc);
        beat_last = now;
        if (r) {
            if (++beat_fail <= 4) LOG("[gpufloor] beat: submission refused (%d)%s\n", r, beat_fail >= 4 ? ": off" : "");
            if (beat_fail >= 4) beat_state = -1;
        } else if (__atomic_add_fetch(&beat_count, 1, __ATOMIC_RELAXED) == 1)
            LOG("[gpufloor] beat: first command submitted (timestamp %u)\n", gc.timestamp);
    }
    pthread_mutex_unlock(&beat_mu);
}

// ---- Turnip's own contexts (the constraint alone)
void vk_gpu_floor_before(bool turnip) {  // (device.c, right before vkCreateDevice)
    is_turnip = turnip;
    if (!turnip) return;
    kg_scan();
    was_n = kg_nfd;
    memcpy(was_fd, kg_fd, sizeof kg_fd);
    memcpy(was_own, kg_own, sizeof kg_own);
}

void vk_gpu_floor_after(void) {  // (device.c, right after vkCreateDevice)
    if (!is_turnip) return;
    kg_scan();
    kg_n = 0;
    for (int i = 0; i < kg_nfd; i++) {
        int w = -1;
        for (int j = 0; j < was_n; j++)
            if (was_fd[j] == kg_fd[i]) w = j;
        for (unsigned id = 1; id < KG_IDS && kg_n < KG_CTX; id++)
            if ((kg_own[i][id / 8] >> (id % 8) & 1) && !(w >= 0 && (was_own[w][id / 8] >> (id % 8) & 1))) {
                kg[kg_n].fd = kg_fd[i];
                kg[kg_n].id = id;
                kg_n++;
            }
    }
    if (kg_n) {  // the level form the kernel takes: 2-100 % with GMU DCVS, else -EINVAL and only 1 (the highest)
        kg_host = kg_set(kg[0].fd, kg[0].id, 1, 50) == -EINVAL;
        kg_set(kg[0].fd, kg[0].id, 0, 0);
    }
    char b[96];
    size_t o = 0;
    b[0] = 0;
    for (int k = 0; k < kg_n && o < sizeof b; k++) o += (size_t)snprintf(b + o, sizeof b - o, "%s%u", k ? "," : "", kg[k].id);
    if (kg_n)
        LOG("[gpufloor] KGSL: Turnip's kernel context%s %s (%d descriptor%s; %s)\n", kg_n > 1 ? "s" : "", b, kg_nfd,
            kg_nfd == 1 ? "" : "s", kg_host ? "host DCVS: highest clock only, applied through the beat" : "GMU DCVS: floor in % of the highest clock");
    else
        LOG("[gpufloor] KGSL: %s (the beat's context alone)\n", kg_nfd ? "no kernel context of the device's own" : "no /dev/kgsl-3d0 descriptor");
}

// ---- the clock
static int gpu_clock_mhz(void) {  // (-1 when the app may not read it)
    static const char *const paths[] = {"/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq", "/sys/class/kgsl/kgsl-3d0/gpuclk",
                                        "/sys/class/devfreq/3d00000.qcom,kgsl-3d0/cur_freq"};
    static int fd = -2;
    if (fd == -2) {
        fd = -1;
        for (size_t i = 0; i < sizeof paths / sizeof *paths && fd < 0; i++) fd = open(paths[i], O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) return -1;
    char b[32];
    ssize_t n = pread(fd, b, sizeof b - 1, 0);
    if (n <= 0) return -1;
    b[n] = 0;
    unsigned long long v = strtoull(b, NULL, 10);
    return (int)(v >= 1000000ull ? v / 1000000ull : v);  // (Hz; a bare MHz is left as it is)
}

static int gpu_max_clock_mhz(void) {  // (-1 when unreadable; detects kernel thermal devfreq max_freq clamps)
    static const char *const paths[] = {"/sys/class/kgsl/kgsl-3d0/devfreq/max_freq",
                                        "/sys/class/devfreq/3d00000.qcom,kgsl-3d0/max_freq"};
    static int fd = -2;
    if (fd == -2) {
        fd = -1;
        for (size_t i = 0; i < sizeof paths / sizeof *paths && fd < 0; i++) fd = open(paths[i], O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) return -1;
    char b[32];
    ssize_t n = pread(fd, b, sizeof b - 1, 0);
    if (n <= 0) return -1;
    b[n] = 0;
    unsigned long long v = strtoull(b, NULL, 10);
    return (int)(v >= 1000000ull ? v / 1000000ull : v);
}

// GPU turbo (LARECOMP_GPU_TURBO=1; LARECOMP_AB=<n>:gputurbo for an A/B): the device's power control off through KGSL
// (IOCTL_KGSL_SETPROPERTY KGSL_PROP_PWRCTRL 0, as libadrenotools' adrenotools_set_turbo), so the GPU holds its top clock
// whatever driver draws - the clock trap's other lever. WINDROID-EMU's DARK-SOULS-ANDROID 66b232fb (DM_GPU_TURBO) on
// this game, Legion Y700: a shrine's GPU 18 -> 15 ms, the open world 30 -> 60 fps with drops, the GPU 53 -> 75 C.
// It is the whole device's: given back when the app goes to the background and at exit (00c5ddea), and sent again
// every 60 frames while on. Opt-in: heat and battery. The kernel keeps it after the process dies (a force stop, a crash):
// a file in the app's own folder says it was left on, and the next start gives it back (LARECOMP_GPU_TURBO=0 does too).
// POCO F7 Ultra (Adreno 830), Great Sky Island at a forced 60, LARECOMP_AB=300:gputurbo twice (2026-12-11): 48.8 / 47.1 fps
// off, 47.4 / 45.2 on, p95 worse - no gain there.
#define KGSL_PROP_PWRCTRL 0xE
static int turbo_cur = -1;
static const char *turbo_mark(void) {
    static char path[512];
    if (!path[0]) {
        extern const char *SDL_GetAndroidInternalStoragePath(void);
        const char *d = SDL_GetAndroidInternalStoragePath();
        snprintf(path, sizeof path, "%s/gpu_turbo_on", d ? d : ".");
    }
    return path;
}
static void turbo_set(int on) {
    if (on == turbo_cur) return;
    int fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
    if (fd < 0) { if (turbo_cur < 0) LOG("[vk] GPU turbo: no /dev/kgsl-3d0 (%d)\n", errno); turbo_cur = on; return; }
    unsigned v = on ? 0u : 1u;
    struct kgsl_gp gp = {.type = KGSL_PROP_PWRCTRL, .value = &v, .sizebytes = sizeof v};
    int r = ioctl(fd, KGSL_IOCTL_SETPROPERTY, &gp);
    int err = r ? errno : 0;
    close(fd);
    if (turbo_cur < 0 || on != turbo_cur) LOG("[vk] GPU turbo (KGSL power control %s): %s\n", on ? "off" : "back on", r ? strerror(err) : "ok");
    if (!r && on) { FILE *f = fopen(turbo_mark(), "w"); if (f) fclose(f); }
    if (!r && !on) unlink(turbo_mark());
    turbo_cur = on;
}
static bool turbo_bg;
void vk_gpu_turbo_background(bool bg) {  // (device.c background_watch; at exit with true)
    turbo_bg = bg;
    if (bg && turbo_cur > 0) turbo_set(0);
}
static void turbo_frame(uint64_t frame) {
    static int env = -2;
    if (env == -2) { const char *e = getenv("LARECOMP_GPU_TURBO"); env = e ? atoi(e) : -1; }
    extern int vk_ab(const char *what);
    int ab = vk_ab("gputurbo"), on = ab >= 0 ? ab : env > 0;
    if (turbo_bg) on = 0;
    static bool checked;
    if (!checked) {  // (left on by a run that died, or asked off: given back once)
        checked = true;
        if (!on && (env == 0 || access(turbo_mark(), F_OK) == 0)) turbo_cur = 1, turbo_set(0);
    }
    if (on <= 0 && turbo_cur <= 0) return;
    static uint64_t sent;
    if (on && turbo_cur > 0 && frame < sent + 60 && frame >= sent) return;
    sent = frame;
    if (on && turbo_cur > 0) turbo_cur = -1;  // (sent again: another app may have set it back)
    turbo_set(on);
}

// ---- the frame's policy, each present on the game thread
void vk_gpu_floor_frame(uint64_t frame) {
    turbo_frame(frame);
    if (!is_turnip) return;
    extern int vk_ab(const char *what);
    extern uint64_t framepace_period_ns(void);
    int pct = 100, mode = env_mode(&pct);
    if (mode < 0) mode = g_settings.gpu_floor;
    int ab = vk_ab("gpufloor");
    if (ab == 0) mode = 0;
    else if (ab == 1 && mode == 0) mode = 1;

    // frames that missed their deadline (a present interval over the period by 12 %; a stall of 250 ms or more, a load
    // or a pause, does not count). With LARECOMP_GPUFLOOR_SMART=1 (default), mode auto always tracks missed frames first
    // and gates floor 1 on GPU-wait pressure (>= 10% enter, < 5% exit for 2 windows) and the thermal ceiling
    // (hard-disable at thermal >= 4 or batt >= 43.0 C; thermal 3 allows gentle recovery while batt < 42.5 C).
    static uint64_t last_ns, clk_poll_ns;
    static int cur_mode = -1;
    static int smart_on = -1, max_temp_mc = -1;
    static long env_beat_ms = -1;
    static GpuFloorSmart smart;
    static GpuFloorAuto auto_st;
    static GpuFloorClamp clamp_st;
    if (smart_on < 0) {
        const char *se = getenv("LARECOMP_GPUFLOOR_SMART");
        const char *be = getenv("LARECOMP_GPU_FLOOR_BEAT_MS");
        env_beat_ms = (be && *be) ? atol(be) : 0L;
        smart_on = !se || !*se || atoi(se) != 0;
        max_temp_mc = gpufloor_parse_max_temp_mc(getenv("LARECOMP_GPUFLOOR_MAX_TEMP"), GPUFLOOR_DEFAULT_MAX_TEMP_MC);
        if (smart_on) {
            int t3_mc = max_temp_mc > 0 && max_temp_mc < GPUFLOOR_THERM3_MAX_BATT_MC
                            ? max_temp_mc
                            : GPUFLOOR_THERM3_MAX_BATT_MC;
            if (max_temp_mc > 0)
                LOG("[gpufloor] smart cutoff: enter gpuwait>=%u%% exit<%u%%, hard thermal>=%d or batt>=%.1f C (thermal %d allowed <%.1f C w/ 1.0 C hyst, warm burst <=%uf/%uf + %uf breath, clock clamp <=%d MHz)\n",
                    (unsigned)GPUFLOOR_GW_ENTER_PCT, (unsigned)GPUFLOOR_GW_EXIT_PCT,
                    (int)GPUFLOOR_THERM_STATUS_HOT, max_temp_mc / 1000.0,
                    (int)GPUFLOOR_THERM_STATUS_SOFT, t3_mc / 1000.0,
                    (unsigned)GPUFLOOR_CLAMP_HOLD_FRAMES, (unsigned)GPUFLOOR_CLAMP_MAX_CONT_FRAMES,
                    (unsigned)GPUFLOOR_CLAMP_BREATH_FRAMES, (int)GPUFLOOR_CLAMP_STUCK_MHZ);
            else
                LOG("[gpufloor] smart cutoff: enter gpuwait>=%u%% exit<%u%%, thermal ceiling disabled\n",
                    (unsigned)GPUFLOOR_GW_ENTER_PCT, (unsigned)GPUFLOOR_GW_EXIT_PCT);
        }
    }
    uint64_t now = plat_now_ns();
    extern uint64_t vk_cum_wait_ns(void);
    int temp_mc = plat_batt_temp_mc();
    int tstat = plat_thermal_status();
    int hroom = plat_thermal_headroom_milli();
    atomic_store_explicit(&beat_period_ms, gpufloor_beat_period_ms(env_beat_ms, temp_mc, tstat), memory_order_relaxed);
    bool smart_changed = gpufloor_smart_update_p18(&smart, now, vk_cum_wait_ns(), temp_mc, tstat, hroom, max_temp_mc);
    bool want_prev = atomic_load_explicit(&beat_wanted, memory_order_relaxed) != 0;
    uint64_t cur_beats = __atomic_load_n(&beat_count, __ATOMIC_RELAXED);
    if (smart_on && mode == 2 && (want_prev || clamp_st.clock_clamped) &&
        (!clk_poll_ns || now >= clk_poll_ns + GPUFLOOR_GW_WINDOW_NS)) {
        clk_poll_ns = now;
        int cur_mhz = gpu_clock_mhz();
        int max_mhz = gpu_max_clock_mhz();
        if (gpufloor_clamp_update(&clamp_st, now, want_prev, cur_beats, cur_mhz, max_mhz, temp_mc, tstat) && log_on()) {
            LOG("[gpufloor] OS thermal clock clamp %s (cur %d MHz, max %d MHz, batt %.1f C, thermal %d, beats %llu)\n",
                clamp_st.clock_clamped ? "detected (gated=os_clamp) -> 20s os_clamp backoff" : "cleared",
                cur_mhz, max_mhz, temp_mc >= 0 ? temp_mc / 1000.0 : -1.0, tstat, (unsigned long long)cur_beats);
        }
    } else if (!smart_on || mode != 2) {
        clamp_st.clock_clamped = false;
        clamp_st.clamp_start_ns = 0;
        clamp_st.clamp_start_beats = 0;
        clamp_st.clamp_samples = 0;
    }
    atomic_store_explicit(&g_gpufloor_os_clamped, smart_on && mode == 2 && clamp_st.clock_clamped, memory_order_relaxed);
    bool auto_allow = !smart_on || gpufloor_smart_allow_auto(&smart);
    bool sust_gw_allow = smart_on && gpufloor_smart_allow_sustained_gw(&smart, temp_mc, tstat);
    bool severe_gw_allow = smart_on && gpufloor_smart_allow_severe_gw(&smart, temp_mc, tstat);
    bool warm_zone = smart_on && gpufloor_is_warm_zone(temp_mc, tstat);
    if (smart_on && mode == 2 && smart_changed && log_on()) {
        LOG("[gpufloor] smart gate: %s (gpuwait %u%%, batt %.1f C / hard %.1f C, thermal %d / hard %d, headroom %.2f)\n",
            smart.temp_hot ? "thermal ceiling" : smart.gpu_bound ? "GPU-bound" : "CPU-bound",
            smart.gpuwait_pct, temp_mc >= 0 ? temp_mc / 1000.0 : -1.0, max_temp_mc / 1000.0,
            tstat, (int)GPUFLOOR_THERM_STATUS_HOT, hroom >= 0 ? hroom / 1000.0 : -1.0);
    }
    bool auto_want = false;
    if (mode == 2) {
        uint64_t dt = last_ns && now >= last_ns ? now - last_ns : 0;
        auto_want = gpufloor_auto_step_p18(&auto_st, smart_on ? &clamp_st : NULL, frame, dt, framepace_period_ns(),
                                           auto_allow, sust_gw_allow, severe_gw_allow, warm_zone);
    } else {
        gpufloor_auto_reset_active(&auto_st);
        gpufloor_clamp_reset_burst(&clamp_st);
    }
    last_ns = now;
    bool mode1_ok = mode == 1 && gpufloor_mode1_allow(smart_on, temp_mc, tstat, max_temp_mc, &clamp_st.mode1_hard_hot);
    bool want = mode1_ok || (mode == 2 && auto_want);

    if (mode != cur_mode || want != want_prev) {
        if (log_on() || mode != cur_mode)
            LOG("[gpufloor] mode %s, floor %s%s (frame %llu, gpuwait %u%%, batt %.1f C, thermal %d, headroom %.2f)\n",
                mode == 0 ? "off" : mode == 1 ? "on" : "auto",
                want ? "on" : "off",
                mode == 1 && !want ? " (hard thermal clamp)"
                : mode == 2 && want ? (clamp_st.rescue_burst ? " (warm severe-gw rescue burst)"
                                       : warm_zone ? " (warm bounded burst)" : " (GPU-bound, frames missing deadline)")
                : mode == 2 && smart_on && clamp_st.clock_clamped ? " (gated=os_clamp 20s backoff)"
                : mode == 2 && smart_on && clamp_st.breath_until_frame && frame < clamp_st.breath_until_frame ? " (warm cool-off breath)"
                : mode == 2 && smart_on && smart.temp_hot ? " (thermal ceiling)"
                : mode == 2 && smart_on && !smart.gpu_bound ? " (CPU-bound)" : "",
                (unsigned long long)frame, smart.gpuwait_pct,
                temp_mc >= 0 ? temp_mc / 1000.0 : -1.0, tstat, hroom >= 0 ? hroom / 1000.0 : -1.0);
        cur_mode = mode;
    }
    atomic_store_explicit(&beat_wanted, want, memory_order_relaxed);

    // Turnip's own contexts: the constraint, sent again every 30 frames
    static int cur = -1;
    static uint64_t sent;
    int s = want ? pct : 0;
    bool again = s > 0 && (frame >= sent + 30 || frame < sent);
    if (kg_n && (s != cur || again)) {
        sent = frame;
        int bad = 0;
        for (int k = 0; k < kg_n; k++) {
            int r = s <= 0 ? kg_set(kg[k].fd, kg[k].id, 0, 0)
                           : kg_set(kg[k].fd, kg[k].id, 1, s >= 100 || kg_host ? 1u : (unsigned)(s < 2 ? 2 : s));
            if (r) bad = r;
        }
        if (bad && cur != s) LOG("[gpufloor] constraint %d %% on Turnip's contexts: %d\n", s, bad);
    }
    cur = s;

    // the clock: every 10 s while the floor is on (every 2 s with LARECOMP_LOG_GPU_FLOOR=1)
    static uint64_t last_log;
    uint64_t every = log_on() ? 2000000000ull : 10000000000ull;
    if ((want || log_on() || mode != 0) && now - last_log >= every) {
        last_log = now;
        if (!want && mode == 2 && smart.gpuwait_pct >= GPUFLOOR_GW_ENTER_PCT) {
            const char *why = smart_on && clamp_st.clock_clamped ? "os_clamp"
                            : smart_on && clamp_st.breath_until_frame && frame < clamp_st.breath_until_frame ? "warm_breath"
                            : smart_on && smart.temp_hot ? "temp_hot"
                            : smart_on && !smart.gpu_bound ? "cpu_bound"
                            : "no_miss";
            LOG("[gpufloor] clock %d MHz, floor %d (mode auto, gated=%s win_miss=%u/%u, batt %.1f C, thermal %d, headroom %.2f), %llu frames missed in all, %llu beats, gpuwait %u%%%s\n",
                gpu_clock_mhz(), want, why, auto_st.win_miss, (unsigned)GPUFLOOR_AUTO_MISS_TRIG,
                temp_mc >= 0 ? temp_mc / 1000.0 : -1.0, tstat, hroom >= 0 ? hroom / 1000.0 : -1.0,
                (unsigned long long)auto_st.misses_total, (unsigned long long)cur_beats, smart.gpuwait_pct,
                beat_state < 0 ? ", beat off" : "");
        } else {
            LOG("[gpufloor] clock %d MHz, floor %d (mode %s), %llu frames missed in all, %llu beats, gpuwait %u%%%s\n",
                gpu_clock_mhz(), want, mode == 0 ? "off" : mode == 1 ? "on" : "auto", (unsigned long long)auto_st.misses_total,
                (unsigned long long)cur_beats, smart.gpuwait_pct, beat_state < 0 ? ", beat off" : "");
        }
    }
}
#endif
