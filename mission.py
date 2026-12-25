#!/usr/bin/env python3
"""
mission.py - records your own laps and learns from them.

    python mission.py record           start the game, check the screen capture, then save
                                       sticks, position and pictures while you race
    python mission.py laps             find the laps in the newest recording, measure the drone

A recording is a folder in flights/ with
    sticks.csv    the Pocket's channels, 200 times a second
    panel.csv     the Ctrl+Shift+I numbers from every picture
    frames/       small pictures of the camera view, 15 a second
"""

import argparse
import csv
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

import keep
import uncrashed_link as ul

PANEL = "angle_x angle_y angle_z rot_x rot_y rot_z pos_x pos_y pos_z".split()


# ---------------------------------------------------------------- recording

def record(args):
    import cv2
    from screen import Panel, Screen
    patience = ul.open_linked()
    link = ul.Link()
    ul.wait_for_game(link, patience)
    name = "".join(c for c in (args.name or "").strip().replace(" ", "-") if c.isalnum() or c in "-_")
    folder = ul.FLIGHTS / (time.strftime("mission_%Y%m%d_%H%M%S") + (f"_{name}" if name else ""))
    (folder / "frames").mkdir(parents=True)
    (folder / "sharp").mkdir()                     # a few pictures in full size
    stop, began = threading.Event(), time.monotonic()
    clock = lambda: time.monotonic() - began
    moved = [-99.0]                                # when the throttle was last up

    def sticks():
        with (folder / "sticks.csv").open("w", newline="") as f:
            w, n = csv.writer(f), 0
            w.writerow(["t"] + [f"ch{i}" for i in range(1, 9)])
            while not stop.is_set():
                now = list(link.s.real)
                w.writerow([f"{clock():.4f}", *now])
                if now[2] > 120:
                    moved[0] = clock()
                n += 1
                if n % 200 == 0:
                    f.flush()
                time.sleep(max(0.0, n / 200 - clock()))

    pictures, sharp = queue.Queue(60), [-9.0]

    def save_pictures():
        while (item := pictures.get()) is not None:
            t, frame = item
            if t - sharp[0] > 2.5:
                sharp[0] = t
                cv2.imwrite(str(folder / "sharp" / f"{round(t * 1000):07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
            small = cv2.resize(frame, (round(frame.shape[1] / 2), round(frame.shape[0] / 2)),
                               interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / "frames" / f"{round(t * 1000):07d}.jpg"), small,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

    workers = [threading.Thread(target=sticks), threading.Thread(target=save_pictures)]
    for w in workers:
        w.start()
    print("The sticks are being recorded. Now checking the screen capture...")
    seen = readable = saved = missed = 0
    screen, told, reminded = None, False, 0.0
    panel, shown, hidden_since, next_picture = Panel(), False, None, 0.0
    out = (folder / "panel.csv").open("w", newline="")
    write = csv.writer(out).writerow
    write(["t", *PANEL])
    try:
        while clock() < args.minutes * 60:
            if screen is None:                     # also comes back here if the game swaps its window
                try:
                    screen = Screen.open(args.patience)
                except RuntimeError as e:
                    if not told:
                        told = True
                        print(f"\nSCREEN CAPTURE DOES NOT WORK YET. I keep trying. The reason:\n{e}\n")
                        print("The sticks are recorded anyway. For the picture, use the Mac's own recorder:")
                        print("press Cmd+Shift+5, choose Record Entire Screen, press Record, then race.")
                        ul.say("I cannot see the game. Please use the Mac's own screen recording.")
                    time.sleep(3)
                    continue
                last, alive = screen.count, clock()
                if not saved:
                    frame = screen.next(last - 1, 2)[1]
                    if frame is not None:
                        cv2.imwrite(str(ul.HOME / "see.jpg"), frame)
                    print("SCREEN CAPTURE WORKS. Go to your race and switch on the Ctrl+Shift+I panel.")
                    ul.say("I can see the game. Go to your race.")
            try:
                last, frame, t = screen.next(last, 0.5)
            except RuntimeError as e:
                print(f"Lost the picture ({e}), opening it again.")
                frame, alive = None, -99.0
            if frame is None:
                if clock() - alive > 10:
                    screen.close()
                    screen = None
                continue
            t -= began
            alive = t
            numbers = screen.read(panel, frame)
            flying = t - moved[0] < 5
            if numbers is not None:
                hidden_since = None
                if not shown:
                    shown = True
                    print("The panel is readable, recording the race.")
                    ul.say("Recording. Go and race.")
                seen, readable, missed = seen + 1 + missed, readable + 1, 0
                write([f"{t:.4f}", *numbers])
            else:
                missed += shown                    # counts only if the panel comes back
                hidden_since = t if hidden_since is None else hidden_since
                if shown and t - hidden_since > args.end:
                    break                          # back in the menus: the race is over
                if flying and not shown and t - reminded > 25:
                    reminded = t
                    ul.say("I cannot see the number panel. Press Control, Shift, I.")
            if (numbers is not None or flying) and t >= next_picture and not pictures.full():
                pictures.put((t, frame))
                saved += 1
                next_picture = t + 1 / 15
    except KeyboardInterrupt:
        pass
    finally:
        if screen:
            screen.close()
        stop.set()
        pictures.put(None)
        for w in workers:
            w.join()
        out.close()
        print("\nSaved:", folder)
        keep.later(folder.name)
        print(f"Position readable in {100 * readable / max(seen, 1):.0f}% of pictures, "
              f"{readable} positions, {saved} pictures saved.")
        ul.say("Recording finished." if readable else "Finished, but only the sticks were recorded.")


# ---------------------------------------------------------------- reading a recording

def load(folder):
    """Even 50 Hz time series: time, position, speed, acceleration, angles, sticks."""
    from scipy.signal import savgol_filter
    from screen import Track
    with open(folder / "panel.csv", newline="") as f:
        rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
    track, t, pos, ang = Track(), [], [], []
    for r in rows:
        if track.update(r[1:], r[0]) is not None:
            t.append(r[0])
            pos.append(track.exact)
            ang.append([track.state.roll, track.state.pitch, track.state.heading])
    t, pos, ang = np.array(t), np.array(pos), np.array(ang)
    even = np.arange(t[0], t[-1], 0.02)
    ang[:, 2] = np.degrees(np.unwrap(np.radians(ang[:, 2])))
    each = lambda a: np.stack([np.interp(even, t, a[:, i]) for i in range(a.shape[1])], 1)
    p = each(pos)
    smooth = lambda d: savgol_filter(p, 13, 3, deriv=d, delta=0.02, axis=0)
    with open(folder / "sticks.csv", newline="") as f:
        s = np.array([[float(v) for v in r] for r in list(csv.reader(f))[1:]])
    s = s[(s[:, 1:5] >= 0).all(1)]
    sticks = np.stack([np.interp(even, s[:, 0], (s[:, c] - ul.CENTER) / 1023) for c in (1, 2, 3, 4)], 1)
    return dict(t=even, pos=smooth(0), vel=smooth(1), acc=smooth(2), ang=each(ang), sticks=sticks)


def find_laps(d, shortest=6.0):
    """Finds the place that is flown past most often in the same direction, and when."""
    t, p, v = d["t"], d["pos"], d["vel"]
    speed = np.hypot(v[:, 0], v[:, 1])
    best = []
    for a in np.flatnonzero(speed > 2)[::25]:
        near = np.linalg.norm(p - p[a], axis=1)
        same = (v[:, :2] @ v[a, :2]) / np.maximum(speed * speed[a], 1e-6) > 0.6
        ok = (near < 3.5) & same
        times, i = [], 0
        while i < len(t):
            if ok[i]:
                j = i
                while j < len(t) and ok[j]:
                    j += 1
                k = i + int(np.argmin(near[i:j]))
                if not times or t[k] - times[-1] > shortest:
                    times.append(float(t[k]))
                i = j
            else:
                i += 1
        if len(times) > len(best):
            best = times
    return best


# ---------------------------------------------------------------- measuring the drone

def calm_parts(d):
    """True where the drone was really flying: not standing, not crashing, not being put back."""
    from scipy.ndimage import binary_dilation
    speed, push = np.linalg.norm(d["vel"], axis=1), np.linalg.norm(d["acc"], axis=1)
    turn = np.abs(np.gradient(d["ang"][:, :2], 0.02, axis=0)).max(1)
    wild = (push > 60) | (speed > 35) | (turn > 900) | (np.abs(d["ang"][:, :2]).max(1) > 75)
    stand = (speed < 0.3) & (d["sticks"][:, 2] < -0.5)           # on the ground, which pushes too
    return (speed > 1) & ~binary_dilation(wild, iterations=40) & ~binary_dilation(stand, iterations=75)


def measure(d):
    """Fits the simulator of train.py to a recording. Returns the drone's numbers."""
    from scipy.optimize import least_squares
    from scipy.signal import lfilter, savgol_filter
    t, use, sticks, ang = d["t"], calm_parts(d), d["sticks"], d["ang"]
    if use.sum() < 1500:
        ul.stop("There is less than 30 seconds of clean flight in this recording, too little to measure the drone.")

    def shifted(x, delay):
        return np.interp(t - delay, t, x)

    # tilt: the angle follows a bent curve of the stick, late, like a damped spring
    def tilt(q, stick, angle):
        full, w, delay, z, expo = q
        s = shifted(stick, delay)
        goal, h = full * (s + expo * (s ** 3 - s)) - angle[0], 0.02
        k = w * w * h * h
        return angle[0] + lfilter([0, k], [1, -2 + 2 * z * w * h, 1 - 2 * z * w * h + k], goal)
    fits = []
    for col in (0, 1):
        s, a = sticks[:, col], ang[:, col]
        fits.append(min((least_squares(lambda q: (tilt(q, s, a) - a)[use], (45, w, .1, .8, .3), loss="soft_l1", f_scale=3,
                                       bounds=((15, 3, 0, .3, -.5), (90, 25, .35, 1.5, 1)), x_scale=(50, 10, .1, 1, .5), diff_step=1e-3)
                         for w in (8, 14)), key=lambda r: r.cost).x)
        off = np.median(np.abs(tilt(fits[-1], s, a) - a)[use])
        print(f"  {('roll', 'pitch')[col]}: up to {fits[-1][0]:.0f} degrees, usually predicted to {off:.1f} degrees")
    (fr, w1, d1, z1, e1), (fp, w2, d2, z2, e2) = fits
    delay = (d1 + d2) / 2

    # yaw: turn rate as a curve of the stick
    rate = savgol_filter(ang[:, 2], 9, 2, deriv=1, delta=0.02)
    s = shifted(sticks[:, 3], delay - .03)
    m = use & (np.abs(s) > 0.03)
    yaw = np.linalg.lstsq(np.stack([s[m], s[m] ** 3, s[m] ** 5], 1), rate[m], rcond=None)[0] if m.sum() > 200 else (190, 180, 150)

    # push and air drag, from pieces of 1.6 s: position must follow from the push along the drone's axis
    r, p, h = np.radians(ang).T
    side = np.cos(p) * np.sin(r)                                 # the game turns by heading, then roll, then pitch
    axis = np.stack([np.sin(p) * np.sin(h) + side * np.cos(h), np.sin(p) * np.cos(h) - side * np.sin(h),
                     np.cos(p) * np.cos(r)], 1)
    knots = np.linspace(-1, 1, 11)
    x = shifted(sticks[:, 2], delay + .035)
    hat = np.maximum(0, 1 - np.abs(x[:, None] - knots) / 0.2)
    along = (d["vel"] * axis).sum(1, keepdims=True) * axis
    parts = np.stack([*(hat[:, k, None] * axis for k in range(11)), -along, -(d["vel"] - along)], 2)
    n, tm = 80, np.arange(80) * 0.02
    line = np.stack([np.ones(n), tm], 1)
    free = np.eye(n) - line @ np.linalg.pinv(line)               # start place and speed of a piece do not matter
    total = lambda a: np.concatenate([0 * a[:1], np.cumsum((a[1:] + a[:-1]) * 0.01, axis=0)])
    pieces, i = [], 0
    while i + n < len(t):
        if use[i:i + n].all():
            y = d["pos"][i:i + n] + np.array([0, 0, 1]) * .5 * 9.81 * tm[:, None] ** 2
            pieces.append((np.einsum("ab,bcd->acd", free, total(total(parts[i:i + n]))).reshape(-1, 13), (free @ y).reshape(-1)))
            i += n // 2
        else:
            i += 5
    smooth = np.zeros((13, 13))
    for k in range(1, 10):
        e = np.zeros(13)
        e[k - 1:k + 2] = 1, -2, 1
        smooth += .02 * np.outer(e, e)
    weight = np.ones(len(pieces))
    for _ in range(8):
        q = np.linalg.solve(sum(a * X.T @ X for a, (X, _) in zip(weight, pieces)) + smooth, sum(a * X.T @ y for a, (X, y) in zip(weight, pieces)))
        error = np.array([np.sqrt(((X @ q - y) ** 2).mean()) for X, y in pieces])
        weight = 1 / np.maximum(error, .03)
    enough = [k for k in range(11) if (hat[use, k] > .5).sum() > 100]
    q[0] = min(q[0], q[1])
    push = np.maximum.accumulate(q[enough])                      # more throttle is never less push
    print(f"  position 1.6 s ahead: usually predicted to {100 * np.median(error):.0f} cm")
    return dict(full_roll=fr, full_pitch=fp, expo_roll=e1, expo_pitch=e2, tilt_speed=(w1 + w2) / 2, tilt_damping=(z1 + z2) / 2,
                delay=delay, push_throttle=[round(float(knots[k]), 1) for k in enough], push=[round(float(v), 2) for v in push],
                drag_along=float(q[11]), drag_across=float(q[12]), yaw=[round(float(v)) for v in yaw])


def laps(args):
    folder = Path(args.folder) if args.folder else max(ul.FLIGHTS.glob("mission_*"), default=None)
    if folder is None or not (folder / "panel.csv").exists():
        ul.stop("There is no recording with positions yet. Make one with: python mission.py record")
    d = load(folder)
    times = find_laps(d)
    lap = np.diff(times)
    speed = np.linalg.norm(d["vel"], axis=1)
    print(f"{folder.name}: {d['t'][-1] - d['t'][0]:.0f} s of flight, top speed {speed.max() * 3.6:.0f} km/h")
    if len(lap):
        print("Laps:", "  ".join(f"{x:.2f} s" for x in lap), f"  best {lap.min():.2f} s")
    else:
        print("No complete lap found: the path never comes back to the same place in the same direction.")
    drone = measure(d)
    print("Drone: tilts to {full_pitch:.0f} degrees, reacts after {delay:.2f} s".format(**drone))
    (folder / "drone.json").write_text(json.dumps(drone, indent=1))
    print("Saved drone.json in", folder)
    return d, times, drone


def main():
    p = argparse.ArgumentParser(description="Record laps and learn from them.")
    p.add_argument("command", choices=["record", "laps"])
    p.add_argument("folder", nargs="?", help="recording to look at (default: the newest)")
    p.add_argument("--name", help="record: a name for this race, for example the map")
    p.add_argument("--minutes", type=float, default=30, help="stop after this long (default 30)")
    p.add_argument("--patience", type=float, default=90, help="seconds before it tells you it cannot see the game")
    p.add_argument("--end", type=float, default=20, help="the race is over when the panel is gone this long (s)")
    args = p.parse_args()
    from autopilot import Copy
    log = open(ul.HOME / "last_run.txt", "w")
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "mission", *sys.argv[1:], file=log, flush=True)
    sys.stdout, sys.stderr = Copy(sys.stdout, log), Copy(sys.stderr, log)
    {"record": record, "laps": laps}[args.command](args)


if __name__ == "__main__":
    main()
