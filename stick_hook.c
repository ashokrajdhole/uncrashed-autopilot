
/* stick_hook.c - written by uncrashed_link.py, edit it there. */
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/hid/IOHIDLib.h>

#define MAGIC        0x544C5055u
#define VERSION      1u
#define CHANNELS     8
#define POCKET_VID   0x1209        /* EdgeTX radio in USB joystick mode */
#define POCKET_PID   0x4F54
#define FIRST_USAGE  0x30          /* X = CH1 ... Dial = CH8 */
#define STALE_NS     250000000ull  /* Python silent this long: real sticks */

#define PATH_INTEGER 1u            /* how the game reads the Pocket */
#define PATH_SCALED  2u
#define PATH_REPORT  4u

typedef struct {
    _Atomic uint32_t magic, version;
    _Atomic uint32_t cmd_seq, cmd_mask;     /* Python -> game */
    _Atomic int32_t  cmd[CHANNELS];
    _Atomic uint32_t hook_pid, hook_reads;  /* game -> Python */
    _Atomic int32_t  real[CHANNELS];
    _Atomic uint32_t paths;
} link_t;

static link_t *shared;
static _Atomic uint32_t last_seq;
static _Atomic uint64_t last_change;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void note(const char *fmt, ...) {
    const char *path = getenv("UPLT_LOG");
    FILE *f = path ? fopen(path, "a") : NULL;
    if (!f) return;
    fprintf(f, "[%d] ", (int)getpid());
    va_list a;
    va_start(a, fmt);
    vfprintf(f, fmt, a);
    va_end(a);
    fputc('\n', f);
    fclose(f);
}

__attribute__((constructor)) static void hook_start(void) {
    const char *path = getenv("UPLT_LINK");
    int fd = path ? open(path, O_RDWR) : -1;
    if (fd < 0) { note("no link file, sticks are left alone"); return; }
    void *p = mmap(NULL, sizeof(link_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { note("could not map the link file"); return; }
    link_t *l = p;
    if (l->magic != MAGIC || l->version != VERSION) { note("link file version mismatch"); return; }
    last_seq = l->cmd_seq;      /* ignore anything sent before we started */
    shared = l;
    note("hook loaded");
}

static int number_property(IOHIDDeviceRef dev, CFStringRef key) {
    int n = 0;
    CFTypeRef v = IOHIDDeviceGetProperty(dev, key);
    if (v && CFGetTypeID(v) == CFNumberGetTypeID())
        CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &n);
    return n;
}

static int is_pocket(IOHIDDeviceRef dev) {
    static _Atomic uintptr_t known[32];     /* device pointer, lowest bit set = Pocket */
    if (!dev) return 0;
    uintptr_t id = (uintptr_t)dev;
    int slot = 0;
    for (; slot < 32 && known[slot]; slot++)
        if ((known[slot] & ~(uintptr_t)1) == id) return (int)(known[slot] & 1);
    int vid = number_property(dev, CFSTR(kIOHIDVendorIDKey));
    int pid = number_property(dev, CFSTR(kIOHIDProductIDKey));
    int match = vid == POCKET_VID && pid == POCKET_PID;
    if (slot < 32) {
        known[slot] = id | (uintptr_t)match;
        note("game is using HID device %04x:%04x%s", vid, pid, match ? " (the Pocket)" : "");
    }
    return match;
}

static int python_is_live(void) {
    uint32_t seq = shared->cmd_seq;
    if (seq != last_seq) {
        last_seq = seq;
        last_change = now_ns();
    }
    uint64_t t = last_change;
    return t && now_ns() - t < STALE_NS;
}

/* Returns the channel's value for the game: Python's if live, else the real one. */
static CFIndex choose(IOHIDValueRef value, CFIndex real, uint32_t path) {
    if (!shared || !value) return real;
    IOHIDElementRef el = IOHIDValueGetElement(value);
    if (!el || IOHIDElementGetUsagePage(el) != 0x01) return real;
    int ch = (int)IOHIDElementGetUsage(el) - FIRST_USAGE;
    if (ch < 0 || ch >= CHANNELS || !is_pocket(IOHIDElementGetDevice(el))) return real;

    if (shared->real[ch] < 0) note("game reads CH%d", ch + 1);
    shared->real[ch] = (int32_t)real;
    shared->paths |= path;
    shared->hook_pid = (uint32_t)getpid();
    shared->hook_reads++;

    if (!python_is_live() || !(shared->cmd_mask & (1u << ch))) return real;
    CFIndex v = shared->cmd[ch];
    CFIndex lo = IOHIDElementGetLogicalMin(el), hi = IOHIDElementGetLogicalMax(el);
    return v < lo ? lo : v > hi ? hi : v;
}

static CFIndex hook_GetIntegerValue(IOHIDValueRef value) {
    return choose(value, IOHIDValueGetIntegerValue(value), PATH_INTEGER);
}

static double_t hook_GetScaledValue(IOHIDValueRef value, IOHIDValueScaleType type) {
    double_t scaled = IOHIDValueGetScaledValue(value, type);
    CFIndex real = IOHIDValueGetIntegerValue(value);
    CFIndex v = choose(value, real, PATH_SCALED);
    if (v == real) return scaled;
    IOHIDElementRef el = IOHIDValueGetElement(value);
    double lo = (double)IOHIDElementGetLogicalMin(el), hi = (double)IOHIDElementGetLogicalMax(el);
    double plo = (double)IOHIDElementGetPhysicalMin(el), phi = (double)IOHIDElementGetPhysicalMax(el);
    if (hi <= lo) return scaled;
    if (phi <= plo) { plo = lo; phi = hi; }
    return plo + ((double)v - lo) * (phi - plo) / (hi - lo);
}

/* Not changed, only noted, so we know if the game reads raw USB data instead. */
static void hook_RegisterInputReportCallback(IOHIDDeviceRef dev, uint8_t *report, CFIndex len,
                                             IOHIDReportCallback cb, void *ctx) {
    if (shared && cb && is_pocket(dev)) {
        shared->paths |= PATH_REPORT;
        note("game asked for raw reports from the Pocket");
    }
    IOHIDDeviceRegisterInputReportCallback(dev, report, len, cb, ctx);
}

#define INTERPOSE(mine, theirs) \
    __attribute__((used)) static const struct { const void *a, *b; } pair_##theirs \
    __attribute__((section("__DATA,__interpose"))) = { (const void *)&mine, (const void *)&theirs };

#ifndef UPLT_TEST
INTERPOSE(hook_GetIntegerValue, IOHIDValueGetIntegerValue)
INTERPOSE(hook_GetScaledValue, IOHIDValueGetScaledValue)
INTERPOSE(hook_RegisterInputReportCallback, IOHIDDeviceRegisterInputReportCallback)
#endif
