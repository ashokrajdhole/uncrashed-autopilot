#!/usr/bin/env python3
"""
uncrashed_link.py - lets Python move the RadioMaster Pocket's sticks inside
Uncrashed on a Mac.

    python3 uncrashed_link.py            stick test: starts the game, moves CH1
    python3 uncrashed_link.py play       only start the game with the stick link
    python3 uncrashed_link.py sticks     show live stick values while you fly
    python3 uncrashed_link.py record     save your sticks to a file while you fly
    python3 uncrashed_link.py replay     fly your last recording back
    python3 uncrashed_link.py --channel 4        test a different channel
    python3 uncrashed_link.py --app "/path/to/Uncrashed.app"

How it works
    A small library is loaded together with the game. Whenever the game asks
    macOS for one of the Pocket's channels, the library answers with Python's
    number if Python is sending one, and with the real stick if it is not.
    If Python stops for a quarter of a second, the real sticks are back.
    No game files are changed. Everything is kept in ~/uncrashed-autopilot.

Use it offline and unranked only.
"""

import argparse
import csv
import ctypes
import math
import mmap
import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home() / "uncrashed-autopilot"
LINK_FILE = HOME / "link.bin"
LOG_FILE = HOME / "hook.log"
C_FILE = HOME / "stick_hook.c"
LIB_FILE = HOME / "stick_hook.dylib"
FLIGHTS = HOME / "flights"
STEAM_APPS = Path.home() / "Library/Application Support/Steam/steamapps/common"
STEAM_APP_ID = "1682970"

MAGIC = 0x544C5055
VERSION = 1
CENTER = 1024          # EdgeTX sends each channel as 0..2047
NOT_READ = -1          # the game has not asked for this channel yet

HOOK_SOURCE = r"""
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
"""


class _Shared(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32), ("version", ctypes.c_uint32),
        ("cmd_seq", ctypes.c_uint32), ("cmd_mask", ctypes.c_uint32),
        ("cmd", ctypes.c_int32 * 8),
        ("hook_pid", ctypes.c_uint32), ("hook_reads", ctypes.c_uint32),
        ("real", ctypes.c_int32 * 8),
        ("paths", ctypes.c_uint32),
    ]


class Link:
    """The Python side. Channels are 1..8, values are -1.0..1.0 (0 = centre)."""

    def __init__(self, path=LINK_FILE, reset=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.ftruncate(fd, 4096)
            self._map = mmap.mmap(fd, 4096)
        finally:
            os.close(fd)
        self.s = _Shared.from_buffer(self._map)
        if reset or self.s.magic != MAGIC or self.s.version != VERSION:
            self.s.cmd_mask = 0
            self.s.hook_pid = self.s.hook_reads = self.s.paths = 0
            for i in range(8):
                self.s.cmd[i] = CENTER
                self.s.real[i] = NOT_READ
            self.s.version = VERSION
            self.s.magic = MAGIC

    def send(self, channels):
        """Send e.g. {1: 0.5}. Call at least 10 times a second to stay in control.
        Channels you leave out keep following the real sticks."""
        mask = 0
        for ch, value in channels.items():
            if not 1 <= ch <= 8:
                raise ValueError(f"channel must be 1..8, got {ch}")
            value = max(-1.0, min(1.0, float(value)))
            self.s.cmd[ch - 1] = round(CENTER + 1023 * value)
            mask |= 1 << (ch - 1)
        self.s.cmd_mask = mask
        self.s.cmd_seq = (self.s.cmd_seq + 1) & 0xFFFFFFFF

    def release(self):
        """Give every channel back to the real sticks straight away."""
        self.send({})

    def sticks(self):
        """Real stick positions as {channel: -1.0..1.0} for channels the game reads."""
        return {i + 1: (v - CENTER) / 1023 for i, v in enumerate(self.s.real) if v != NOT_READ}


def stop(message):
    sys.exit(f"\n{message}")


def find_game(app):
    if app:
        apps = [Path(app).expanduser()]
    else:
        apps = sorted(STEAM_APPS.glob("*/*.app")) + sorted(STEAM_APPS.glob("*/*/*.app"))
    for a in apps:
        info = a / "Contents/Info.plist"
        if not info.is_file():
            continue
        with info.open("rb") as f:
            p = plistlib.load(f)
        label = f"{a.name} {p.get('CFBundleIdentifier', '')} {p.get('CFBundleName', '')}"
        exe = a / "Contents/MacOS" / p.get("CFBundleExecutable", "")
        if "uncrashed" in label.lower() and exe.is_file():
            return exe
    stop('Could not find Uncrashed. Run again with --app "/path/to/Uncrashed.app"')


def build():
    HOME.mkdir(parents=True, exist_ok=True)
    if LIB_FILE.exists() and C_FILE.exists() and C_FILE.read_text() == HOOK_SOURCE:
        return
    if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
        stop("Apple's compiler is missing. Run this once, then try again:\n    xcode-select --install")
    LIB_FILE.unlink(missing_ok=True)
    C_FILE.write_text(HOOK_SOURCE)
    print("Building the hook...")
    r = subprocess.run(
        ["xcrun", "clang", "-dynamiclib", "-O2", "-Wall", "-arch", "arm64", "-arch", "x86_64",
         "-mmacosx-version-min=11.0", "-framework", "IOKit", "-framework", "CoreFoundation",
         "-o", str(LIB_FILE), str(C_FILE)], capture_output=True, text=True)
    if r.returncode != 0:
        C_FILE.unlink()
        stop("The build failed. Send me this:\n" + r.stderr)
    subprocess.run(["codesign", "-f", "-s", "-", str(LIB_FILE)], capture_output=True, check=True)


def running(pattern, exact=False):
    return subprocess.run(["pgrep", "-x" if exact else "-f", pattern],
                          capture_output=True).returncode == 0


def launch(exe):
    if running(str(exe)):
        stop("Uncrashed is already open. Quit it completely, then run this again.")
    if not running("steam_osx", exact=True):
        stop("Open Steam and sign in first, then run this again.")
    LOG_FILE.unlink(missing_ok=True)
    env = dict(os.environ, DYLD_INSERT_LIBRARIES=str(LIB_FILE), UPLT_LINK=str(LINK_FILE),
               UPLT_LOG=str(LOG_FILE), SteamAppId=STEAM_APP_ID, SteamGameId=STEAM_APP_ID)
    print("Starting Uncrashed...")
    return subprocess.Popen([str(exe)], cwd=exe.parent, env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def say(text):
    print(text)
    try:
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def report(link, exe, game, rate=None):
    log = LOG_FILE.read_text().strip() if LOG_FILE.exists() else "(empty: the hook never loaded)"
    names = {1: "integer", 2: "scaled", 4: "raw reports"}
    print("\n----- copy from here -----")
    print("game still open :", game.poll() is None, "| other copy running:",
          game.poll() is not None and running(str(exe)))
    print("Pocket reads    :", link.s.hook_reads, f"({rate:.0f} per second)" if rate else "")
    print("channels read   :", sorted(link.sticks()) or "none")
    print("read method     :", [n for b, n in names.items() if link.s.paths & b] or "none")
    print("log:\n" + "\n".join(log.splitlines()[-25:]))
    print("----- to here -----")


def play(args):
    """Start the game with the stick link and nothing else."""
    exe = find_game(args.app)
    build()
    Link(reset=True)
    launch(exe)


def stick_test(args):
    exe = find_game(args.app)
    print("Game:", exe)
    build()
    link = Link(reset=True)
    game = launch(exe)

    print("Waiting for the game to read the Pocket (up to 3 minutes)...")
    deadline = time.monotonic() + 180
    while args.channel not in link.sticks() and time.monotonic() < deadline:
        if game.poll() is not None:
            break
        time.sleep(0.2)
    if args.channel not in link.sticks():
        print(f"\nThe game did not read CH{args.channel} through the hook.")
        report(link, exe, game)
        return

    print("\nThe game is reading the Pocket through the hook.")
    print("1. In Uncrashed, open the controller settings where you can see the stick bars.")
    print("2. Come back here and press Enter, then switch back to the game.")
    input("Press Enter when ready: ")
    for n in range(8, 0, -1):
        print(f"  starting in {n}...", end="\r", flush=True)
        time.sleep(1)

    say(f"Python is moving channel {args.channel}. Keep your hands off the sticks.")
    start, reads = time.monotonic(), link.s.hook_reads
    try:
        while (t := time.monotonic() - start) < args.seconds and game.poll() is None:
            link.send({args.channel: 0.5 * math.sin(2 * math.pi * t / 4)})
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        link.release()
    rate = (link.s.hook_reads - reads) / max(time.monotonic() - start, 0.001)
    say("Done. The real sticks are back.")
    report(link, exe, game, rate)


def show_sticks(_args):
    link = Link()
    print("Live sticks, Ctrl+C to stop. The game must have been started by this script.")
    try:
        while True:
            text = "  ".join(f"CH{c} {v:+.2f}" for c, v in link.sticks().items())
            print((text or "nothing yet").ljust(100), end="\r", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def linked_pid():
    """Process number of an open game that has our stick link loaded, or None."""
    try:
        pid = int(LOG_FILE.read_text().split("]")[0].lstrip("["))
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def open_linked():
    """Makes sure that Uncrashed is open with the stick link. Returns the seconds to allow for loading."""
    is_open = lambda: running("Uncrashed-Mac-Shipping") or running("Uncrashed.app/Contents/MacOS")
    if is_open():
        for _ in range(12):
            if linked_pid():
                print("Uncrashed is already open, using it.")
                return 5
            time.sleep(0.5)
        print("\nUncrashed is open, but it was started without the stick link (from Steam, for example).\n"
              "Please quit it completely (Cmd+Q in the game). I start it again by myself then.")
        say("Please quit Uncrashed. I will start it again.")
        began = time.monotonic()
        while is_open():
            if time.monotonic() - began > 900:
                stop("Uncrashed is still open. Quit it, then run this again.")
            time.sleep(1)
        time.sleep(3)
    exe = find_game(None)
    build()
    Link(reset=True)
    launch(exe)
    return 180


def wait_for_game(link, patience=0):
    """Returns once the game that is already open is reading the Pocket through the hook.
    patience: seconds to allow a game that is still starting."""
    began, spoke, told = time.monotonic(), 0.0, False
    while True:
        before = link.s.hook_reads
        time.sleep(0.5)
        if link.s.hook_reads != before:
            return
        waited = time.monotonic() - began
        if linked_pid():
            # The game is fine. Give it time to load, then the missing part is the Pocket.
            if waited > 20 and waited - spoke > 40 or not told and waited > 20:
                spoke = waited
                if not told:
                    told = True
                    print("The game is open and linked, but it does not see the Pocket.\n"
                          "Turn the Pocket on, plug it into its TOP USB-C port and choose USB Joystick (HID).")
                say("Uncrashed cannot see your Pocket. Turn it on, plug it in, and choose U S B joystick.")
            if waited > 900:
                stop("The Pocket did not appear within 15 minutes.")
        elif waited > patience:
            stop("Uncrashed is not open with the stick link. Quit it if it is open, then start it with:\n"
                 "    python3 ~/uncrashed-autopilot/uncrashed_link.py play")


def record(args):
    """Save the real stick positions 200 times a second. Uses the game that is already open."""
    link = Link()
    wait_for_game(link)
    FLIGHTS.mkdir(exist_ok=True)
    out = FLIGHTS / time.strftime("flight_%Y%m%d_%H%M%S.csv")
    start = time.monotonic()
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "unix", "reads"] + [f"ch{i}" for i in range(1, 9)])
        say("Recording. Go and fly.")
        print(f"Recording for {args.seconds:.0f} seconds. Press Ctrl+C here to stop early.")
        n = 0
        try:
            while (t := time.monotonic() - start) < args.seconds:
                w.writerow([f"{t:.4f}", f"{time.time():.3f}", link.s.hook_reads, *link.s.real])
                n += 1
                if n % 200 == 0:
                    f.flush()
                time.sleep(max(0.0, n / 200 - (time.monotonic() - start)))
        except KeyboardInterrupt:
            pass
    say("Recording finished.")
    print("Saved:", out)


def load_flight(path):
    """Returns (times, rows of 8 raw channel values), cut to start 1 s before the first input."""
    with open(path, newline="") as f:
        rows = [(float(r["t"]), [int(r[f"ch{i}"]) for i in range(1, 9)]) for r in csv.DictReader(f)]
    rows = [r for r in rows if NOT_READ not in r[1]]
    if not rows:
        stop(f"There is no stick data in {path}")
    first = rows[0][1]
    moved = next((t for t, v in rows if any(abs(a - b) > 100 for a, b in zip(v, first))), None)
    if moved is None:
        stop(f"The sticks never move in {path}")
    rows = [(t - moved + 1, v) for t, v in rows if t >= moved - 1]
    return [t for t, _ in rows], [v for _, v in rows]


def replay(args):
    """Send a recorded flight back to the game. Moving roll, pitch or yaw takes over."""
    flights = sorted(FLIGHTS.glob("flight_*.csv"))
    if not args.file and not flights:
        stop("No recordings yet. Make one first with: python3 uncrashed_link.py record")
    path = Path(args.file).expanduser() if args.file else flights[-1]
    times, rows = load_flight(path)
    end = min(times[-1], args.seconds)
    link = Link()
    wait_for_game(link)
    print(f"Replaying {path.name} ({end:.0f} seconds)")
    print("1. Put the drone back on the same reset point, with the switches as they were.")
    print("2. Press Enter here, then switch back to the game.")
    print("To take over at any time, move the roll, pitch or yaw stick.")
    input("Press Enter when ready: ")
    for n in range(8, 0, -1):
        print(f"  starting in {n}...", end="\r", flush=True)
        time.sleep(1)
    say("Python is flying.")
    ended = "Replay finished."
    rest = list(link.s.real)
    start, i = time.monotonic(), 0
    try:
        while (t := time.monotonic() - start) <= end:
            while i + 1 < len(times) and times[i + 1] <= t:
                i += 1
            link.send({c + 1: (v - CENTER) / 1023 for c, v in enumerate(rows[i])})
            if any(abs(link.s.real[c] - rest[c]) > 300 for c in (0, 1, 3)):
                ended = "You have control."
                break
            time.sleep(0.002)
    except KeyboardInterrupt:
        ended = "Stopped."
    finally:
        link.release()
    say(ended)


def main():
    p = argparse.ArgumentParser(description="Move the Pocket's sticks in Uncrashed from Python.")
    p.add_argument("command", nargs="?", choices=["test", "play", "sticks", "record", "replay"], default="test")
    p.add_argument("file", nargs="?", help="recording to replay (default: the newest)")
    p.add_argument("--app", help="path to Uncrashed.app if it is not found by itself")
    p.add_argument("--channel", type=int, default=1, choices=range(1, 9), help="channel to move (default 1, usually roll)")
    p.add_argument("--seconds", type=float, help="how long to move the stick (default 20) or record (default 150),\n"
                   "or how much of a recording to replay (default all)")
    args = p.parse_args()
    if args.seconds is None:
        args.seconds = {"record": 150, "replay": math.inf}.get(args.command, 20)
    if sys.platform != "darwin":
        stop("This script is for macOS.")
    {"test": stick_test, "play": play, "sticks": show_sticks, "record": record, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
