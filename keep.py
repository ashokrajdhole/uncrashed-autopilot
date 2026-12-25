"""Keeps everything the flights leave behind in one folder: ~/Skills/auto_drone

    flights/<name>/      one folder per flight: numbers, pictures, film, result, and map.png (the way that was flown)
    maps/                the maps the drone made while flying, as data (.json) and as a picture (.png)
    all_flights.csv      one line per flight: when, how many checkpoints, how long, how it ended

Runs by itself after every flight, in the background. By hand:  env/bin/python autopilot.py save
Another folder: put  "keep_in": "/some/folder"  into settings.json."""
import csv
import fcntl
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
GREEN, GREY, INK, PAPER = (90, 215, 90), (120, 120, 120), (235, 235, 235), (32, 28, 26)      # colours: blue, green, red


def place():
    """The folder everything is kept in."""
    try:
        chosen = json.loads((HERE / "settings.json").read_text()).get("keep_in")
    except (OSError, ValueError):
        chosen = None
    return pathlib.Path(chosen).expanduser() if chosen else pathlib.Path.home() / "Skills" / "auto_drone"


def missing():
    """Flights that are not in the folder yet."""
    there = {f.name for f in (place() / "flights").iterdir()} if (place() / "flights").exists() else set()
    return [f.name for f in sorted((HERE / "flights").iterdir()) if f.name not in there] if (HERE / "flights").exists() else []


def later(*folders):
    """Saves in a program of its own, so that the flight is not disturbed. Only if settings.json says "auto_save": true;
    otherwise nothing is copied until you run: autopilot.py save"""
    try:
        wanted = json.loads((HERE / "settings.json").read_text()).get("auto_save")
    except (OSError, ValueError):
        wanted = False
    if not folders or not wanted:
        return
    try:
        subprocess.Popen([sys.executable, str(HERE / "keep.py"), "--quiet", *map(str, folders)], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        print(f"I could not start saving to {place()}: {e}")


# ---------------------------------------------------------------- copying

def copy(source, target):
    """On a Mac disk a clone: a full copy that needs no extra space until one of the two is changed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    half = target.with_name(target.name + ".part")
    if half.exists():
        shutil.rmtree(half)
    done = sys.platform == "darwin" and subprocess.run(["cp", "-c", "-R", str(source), str(half)], capture_output=True).returncode == 0
    if not done:
        if half.exists():
            shutil.rmtree(half)
        size = sum(f.stat().st_size for f in source.rglob("*") if f.is_file())
        if shutil.disk_usage(target.parent).free < size + 3e9:
            raise OSError(f"not enough room on the disk for {source.name}")
        shutil.copytree(source, half)
    if (half / "look").exists():                       # helper files from working on the program, no flight data
        shutil.rmtree(half / "look")
    if target.exists():
        old = target.with_name(target.name + ".old")
        target.rename(old)
        half.rename(target)
        shutil.rmtree(old)
    else:
        half.rename(target)


def state(folder):
    files = [f.stat() for f in folder.rglob("*") if f.is_file() and f.relative_to(folder).parts[0] != "look"]
    return [len(files), sum(s.st_size for s in files)]


# ---------------------------------------------------------------- reading

def table(folder):
    """The numbers of a flight: file name and rows."""
    for name in ("flight.csv", "race.csv"):
        f = folder / name
        if f.exists():
            with f.open() as file:
                rows = list(csv.DictReader(file))
            return [r for r in rows if None not in r.values()]
    return []


def result(folder):
    try:
        return json.loads((folder / "result.json").read_text())
    except (OSError, ValueError):
        return {}


def summary(folder, rows, r):
    m = re.match(r"([a-z]+)_(\d{8})_(\d{6})_?(.*)", folder.name)
    kind, day, clock, name = m.groups() if m else (folder.name, "", "", "")
    how = {"explore": "drone, by sight", "race": "drone, learned laps", "watch": "you", "mission": "you", "flight": "drone, simple flight"}.get(kind, kind)
    done = r.get("gates")
    if not isinstance(done, int):
        done = max((int(float(x["counted"])) for x in rows if x.get("counted")), default="")
    points = [(float(x["east"]), float(x["north"]), float(x["up"])) for x in rows]
    way = sum(math.dist(a, b) for a, b in zip(points, points[1:]) if math.dist(a, b) < 5)
    seconds = float(rows[-1]["t"]) - float(rows[0]["t"]) if rows else 0
    return {"flight": folder.name, "date": f"{day[:4]}-{day[4:6]}-{day[6:]}" if day else "", "time": f"{clock[:2]}:{clock[2:4]}" if clock else "", "who flew": how,
            "race": name, "checkpoints": done, "finished": {True: "yes", False: "no"}.get(r.get("complete"), ""), "seconds": round(seconds, 1) if rows else "",
            "metres": round(way) if rows else "", "how it ended": r.get("message", "")}


# ---------------------------------------------------------------- map pictures

def picture(file, title, way=(), gates=(), line=(), done=None, speed=None):
    """The course from above. gates: east, north, up, heading in degrees, half size."""
    import cv2
    import numpy as np
    way, line = np.array(way, float).reshape(-1, 3), np.array(line, float).reshape(-1, 2) if len(line) else np.zeros((0, 2))
    spots = np.array([g[:2] for g in gates], float).reshape(-1, 2)
    everything = np.vstack([way[:, :2], spots, line])
    if len(everything) < 2:
        return False
    low, high = everything.min(0) - 6, everything.max(0) + 6
    wide = 1500
    k = min(wide / (high[0] - low[0]), 1150 / (high[1] - low[1]))
    high_px = int((high[1] - low[1]) * k) + 110
    im = np.full((max(high_px, 320), wide, 3), PAPER, np.uint8)
    shift = np.array([(wide - (high[0] - low[0]) * k) / 2, 90.])
    at = lambda p: np.round((np.c_[(np.atleast_2d(p)[:, 0] - low[0]) * k, (high[1] - np.atleast_2d(p)[:, 1]) * k] + shift) * 16).astype(np.int32)
    dot = lambda p, r, c: cv2.circle(im, tuple(map(int, p)), int(r * 16), c, -1, cv2.LINE_AA, 4)
    for p in at(line) if len(line) else ():
        dot(p, 1.2, (110, 150, 90))
    if len(way) > 1:
        px, v = at(way), np.zeros(len(way)) if speed is None else np.asarray(speed, float)
        shade = np.uint8(np.clip(v / max(np.percentile(v, 98), 1e-6), 0, 1) * 200 + 30)
        colour = cv2.applyColorMap(shade.reshape(-1, 1), cv2.COLORMAP_PLASMA)[:, 0].astype(int).tolist()
        for a, b, p, q, c in zip(px, px[1:], way, way[1:], colour):
            if np.linalg.norm(p - q) < 5:              # a longer step is a gap in the recording
                cv2.line(im, tuple(map(int, a)), tuple(map(int, b)), c if speed is not None else (200, 170, 90), 2, cv2.LINE_AA, 4)
        dot(px[0], 6, INK)
        cv2.putText(im, "start", (px[0][0] // 16 + 10, px[0][1] // 16 + 20), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
    for i, g in enumerate(gates):
        h, half = math.radians(g[3]), max(g[4] if len(g) > 4 else 1.5, 9 / k)
        across = np.array([math.cos(h), -math.sin(h)]) * half
        a, b = at(np.array(g[:2]) - across)[0], at(np.array(g[:2]) + across)[0]
        c = GREEN if done is None or i < done else GREY
        cv2.line(im, tuple(map(int, a)), tuple(map(int, b)), c, 4, cv2.LINE_AA, 4)
        n = at(np.array(g[:2]) + np.array([math.sin(h), math.cos(h)]) * 15 / k)[0] // 16
        cv2.putText(im, str(i + 1), (int(n[0]) - 7, int(n[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
    cv2.putText(im, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, .75, INK, 1, cv2.LINE_AA)
    note = f"{len(gates)} checkpoints" if len(gates) else "way flown"
    if speed is not None and len(way) > 1:
        note += f"   colour: speed, dark = slow, yellow = {np.percentile(np.asarray(speed), 98):.0f} m/s"
    cv2.putText(im, note + "   north is up", (24, 66), cv2.FONT_HERSHEY_SIMPLEX, .5, (170, 170, 170), 1, cv2.LINE_AA)
    bar = min((s for s in (5, 10, 20, 50, 100, 200) if s * k > 70), default=200)
    y = im.shape[0] - 24
    cv2.line(im, (24, y), (24 + int(bar * k), y), INK, 2)
    cv2.putText(im, f"{bar} m", (34 + int(bar * k), y + 5), cv2.FONT_HERSHEY_SIMPLEX, .5, INK, 1, cv2.LINE_AA)
    return cv2.imwrite(str(file), im)


def flight_map(folder, rows, r):
    if len(rows) < 30:
        return
    way = [[float(x[k]) for k in ("east", "north", "up")] for x in rows]
    speed = [math.sqrt(sum(float(x[k]) ** 2 for k in ("v_east", "v_north", "v_up"))) for x in rows]
    speed = [sum(speed[max(0, i - 12):i + 13]) / len(speed[max(0, i - 12):i + 13]) for i in range(len(speed))]
    picture(folder / "map.png", folder.name, way, r.get("map") or [], speed=speed)


# ---------------------------------------------------------------- all of it

def save(only=(), say=print):
    home = place()
    if not home.parent.exists():
        say(f"There is no folder {home.parent}, so nothing was saved there.")
        return
    (home / "flights").mkdir(parents=True, exist_ok=True)
    (home / "maps").mkdir(exist_ok=True)
    with (home / ".saving").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)               # one at a time
        book = home / ".saved.json"
        try:
            known = json.loads(book.read_text())
        except (OSError, ValueError):
            known = {}
        new, all_lines = 0, []
        some = [HERE / "flights" / n for n in only] or sorted((HERE / "flights").iterdir())
        for f in some:
            if f.is_file() and f.suffix == ".csv" and not (home / "flights" / f.name).exists():
                shutil.copy2(f, home / "flights" / f.name)
            if not f.is_dir():
                continue
            newest = max((x.stat().st_mtime for x in f.glob("*")), default=0)
            if not any((f / x).exists() for x in ("result.json", "track.json")) and time.time() - newest < 20 and f.name not in only:
                continue                               # is being recorded right now
            size = state(f)
            if known.get(f.name, {}).get("size") != size or not (home / "flights" / f.name).exists():
                say(f"saving {f.name} ({size[1] / 1e6:.0f} MB)")
                try:
                    copy(f, home / "flights" / f.name)
                except OSError as e:
                    say(f"  not saved: {e}")
                    continue
                rows, r = table(f), result(f)
                known[f.name] = dict(size=size, line=summary(f, rows, r))
                try:
                    flight_map(home / "flights" / f.name, rows, r)
                except Exception as e:                 # a missing picture is no reason to lose the rest
                    say(f"  no map picture: {e}")
                new += 1
        for f in sorted((HERE / "maps").glob("*.json")) if (HERE / "maps").exists() else ():
            m = json.loads(f.read_text())
            shutil.copy2(f, home / "maps" / f.name)
            picture(home / "maps" / (f.stem + ".png"), f.stem, m.get("trail") or [], m["gates"], [p[:2] for p in m.get("line") or []])
        for f in (HERE / "flights").glob("mission_*/track.json"):      # the course from your very first race
            shutil.copy2(f, home / "maps" / f"{f.parent.name}.json")
        book.write_text(json.dumps(known))
        all_lines = [known[n]["line"] for n in sorted(known, key=lambda n: (known[n]["line"]["date"], n.split("_")[2:3], n))]
        if all_lines:
            with (home / "all_flights.csv").open("w", newline="") as file:
                w = csv.DictWriter(file, list(all_lines[0]))
                w.writeheader()
                w.writerows(all_lines)
    say(f"{new} new flights saved, {len(known)} in all: {home}")


if __name__ == "__main__":
    words = sys.argv[1:]
    quiet = "--quiet" in words
    if quiet:
        os.nice(10)
    try:
        save([w for w in words if w != "--quiet"], (lambda *a: None) if quiet else print)
    except Exception as e:
        if not quiet:
            raise
        (HERE / "save_problem.txt").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {type(e).__name__}: {e}\n")
