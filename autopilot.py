#!/usr/bin/env python3
"""
autopilot.py - flies the drone in Uncrashed by itself (Angle mode).

    python autopilot.py check                     start the game, wait for the panel, hover, land
    python autopilot.py see                       check that Python can read the screen
    python autopilot.py hover                     take off, hover at 3 m, land
    python autopilot.py fly "15,0 15,10 0,0"      fly to points, then land
    python autopilot.py fly "30,0" --avoid        the same, going around obstacles
    python autopilot.py watch                     you fly; it shows live what it sees and makes a map of the race
    python autopilot.py explore                   the AI flies any race: by sight, or fast on a learned map
    python autopilot.py train park --minutes 60   reinforcement learning: trains the racing network for a map
    python autopilot.py save                      copies all flights and maps to ~/Skills/auto_drone
    python autopilot.py learn                     trains the eyes on your recorded flights (game closed)

Points are "forward,right" or "forward,right,height" in metres, measured from where
the drone starts and the way it faces. To take over at any time, move the roll,
pitch or yaw stick. Use it offline and unranked only.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_RIGHT = os.path.join(_HERE, "env", "bin", "python")
if __name__ == "__main__" and os.path.exists(_RIGHT) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(_HERE, "env")):
    os.execv(_RIGHT, [_RIGHT, os.path.abspath(__file__), *sys.argv[1:]])       # started with another Python: change to the one that has everything

import argparse
import csv
import faulthandler
import json
import math
import shlex
import sys
import threading
import time

import numpy as np

import keep
import uncrashed_link as ul
from screen import WIDTH, Panel, Screen, Track, wrap

G = 9.81
SETTINGS = ul.HOME / "settings.json"
ROLL, PITCH, THROTTLE, YAW = 1, 2, 3, 4            # Pocket channels


class Abort(Exception):
    pass


class Brain:
    """Decides the stick positions. tick() is called once for every new picture."""

    # Tuning. If it wobbles, lower the first number of a pair; if it is lazy, raise it.
    POS_GAIN = 0.9                 # metres off -> metres per second
    VEL_GAIN, VEL_TRIM = 1.8, 0.35  # speed error -> push, and slow correction for wind and drag
    UP_GAIN = 1.0                  # height error -> climb speed
    CLIMB_GAIN, CLIMB_TRIM = 0.16, 0.12  # climb speed error -> throttle, and slow correction
    YAW_GAIN = 0.008               # degrees off -> yaw stick
    MAX_TILT = 18.0                # degrees

    def __init__(self, settings, speed=2.5, avoider=None):
        self.set = settings
        for name, value in settings.get("tune", {}).items():         # try other gains without editing
            if name.isupper() and isinstance(getattr(Brain, name, None), float):
                setattr(self, name, float(value))
        self.speed, self.avoider = speed, avoider
        self.trim = np.zeros(2)    # slow correction, east and north
        self.hover = settings.get("hover", -0.5)
        self.sticks = {ROLL: 0.0, PITCH: 0.0, THROTTLE: -1.0, YAW: 0.0}
        self.s = self.last_t = None
        self.target = np.zeros(3)
        self.note = ""

    # ----- turning wishes into stick positions

    def tilt(self, s):
        """(nose up, right side down) in degrees, using the signs learned in the air."""
        return (-s.pitch * self.set.get("pitch_sign", 1), s.roll * self.set.get("roll_sign", 1))

    def steer(self, velocity, height, heading):
        """Fly with this east/north speed at this height, facing this way."""
        s, dt = self.s, self.dt
        err = np.asarray(velocity) - s.vel[:2]
        self.trim = np.clip(self.trim + self.VEL_TRIM * err * dt, -2.5, 2.5)
        push = self.VEL_GAIN * err + self.trim                       # wanted acceleration
        limit = G * math.tan(math.radians(self.MAX_TILT))
        push *= min(1.0, limit / max(np.hypot(*push), 1e-6))
        h = math.radians(s.heading)
        forward = push[0] * math.sin(h) + push[1] * math.cos(h)
        right = push[0] * math.cos(h) - push[1] * math.sin(h)
        full = self.set.get("full_tilt", 55.0)                       # tilt at full stick
        self.sticks[PITCH] = math.degrees(math.atan2(forward, G)) / full
        self.sticks[ROLL] = math.degrees(math.atan2(right, G)) / full
        self.sticks[YAW] = float(np.clip(self.YAW_GAIN * wrap(heading - s.heading), -0.3, 0.3))
        self.climb(float(np.clip(self.UP_GAIN * (height - s.pos[2]), -0.8, 1.5)))

    def climb(self, rate):
        err = rate - self.s.vel[2]
        power = 1 + self.hover     # a strong drone hovers at low throttle and needs smaller moves
        self.hover = float(np.clip(self.hover + self.CLIMB_TRIM * power * err * self.dt, -0.95, 0.6))
        lean = math.cos(math.radians(min(math.hypot(self.s.roll, self.s.pitch), 45)))
        stick = power / lean - 1 + self.CLIMB_GAIN * power * err
        self.sticks[THROTTLE] = float(np.clip(stick, -0.97, self.hover + 0.45))

    def hold(self, point, heading):
        """Stay at a point."""
        off = point[:2] - self.s.pos[:2]
        v = self.POS_GAIN * off
        v *= min(1.0, self.speed / max(np.hypot(*v), 1e-6))
        self.target = np.array(point, float)
        self.steer(v, point[2], heading)

    # ----- pieces of a flight; each "yield" waits for the next picture

    def takeoff(self, height):
        """Raise the throttle slowly until the drone lifts, which also finds hover throttle."""
        start, face = self.s.pos.copy(), self.s.heading
        self.note = "take off"
        self.sticks[THROTTLE] = -1.0
        while self.s.pos[2] < start[2] + 0.12 and self.s.vel[2] < 0.5:
            self.sticks[THROTTLE] += 0.20 * self.dt
            if self.sticks[THROTTLE] > 0.5:
                raise Abort("The throttle is up but the drone does not lift. Is it armed and free to move?")
            yield
        self.hover = self.sticks[THROTTLE] - 0.05
        point = np.array([start[0], start[1], start[2] + height])
        if not self.set.get("directions_ok"):
            yield from self.learn(point, face)
        yield from self.stay(point, face, settle=True)

    def learn(self, point, face):
        """First flight only: nudge each stick and check the drone goes where it should."""
        for _ in self.for_seconds(6):                  # climb with level sticks
            self.sticks.update({ROLL: 0.0, PITCH: 0.0, YAW: 0.0})
            self.climb(float(np.clip(point[2] - self.s.pos[2], -0.8, 1.2)))
            if abs(point[2] - self.s.pos[2]) < 0.4:
                break
            yield
        for stick, name, sign_name, angle, side in ((PITCH, "forward", "pitch_sign", "pitch", 0),
                                                    (ROLL, "right", "roll_sign", "roll", 90)):
            self.note = f"checking {name}"
            v0, tilts = self.s.vel[:2].copy(), []
            for left in self.for_seconds(0.9):
                self.sticks.update({ROLL: 0.0, PITCH: 0.0, YAW: 0.0, stick: 0.22})
                self.climb(float(np.clip(point[2] - self.s.pos[2], -0.8, 0.8)))
                if left < 0.4:
                    tilts.append(getattr(self.s, angle))
                yield
            moved = self.s.vel[:2] - v0
            a = math.radians(self.s.heading + side)
            along = moved[0] * math.sin(a) + moved[1] * math.cos(a)
            print(f"  {name}: sped up {along:.1f} m/s that way, {np.hypot(*moved):.1f} m/s in total, "
                  f"tilt {np.mean(tilts):+.0f} degrees")
            if along < 0.7 * np.hypot(*moved) or along < 0.4:
                raise Abort(f"The {name} stick did not move the drone {name}. Send me the lines above.")
            self.set[sign_name] = 1 if np.mean(tilts) > 0 else -1
            if abs(np.mean(tilts)) > 4:
                self.set["full_tilt"] = float(np.clip(abs(np.mean(tilts)) / 0.22, 25, 90))
            for _ in self.for_seconds(0.9):            # opposite nudge to stop again
                self.sticks.update({ROLL: 0.0, PITCH: 0.0, YAW: 0.0, stick: -0.22})
                self.climb(float(np.clip(point[2] - self.s.pos[2], -0.8, 0.8)))
                yield
        self.set["directions_ok"] = True

    def for_seconds(self, seconds):
        end = self.s.t + seconds
        while self.s.t < end:
            yield end - self.s.t

    def stay(self, point, face, seconds=0.0, settle=False):
        self.note = "hover"
        began = calm = self.s.t
        while True:
            self.hold(point, face)
            yield
            if np.linalg.norm(point - self.s.pos) > 0.5 or np.linalg.norm(self.s.vel) > 0.5:
                calm = self.s.t
            if settle and (self.s.t - calm > 1.0 or self.s.t - began > 15):
                return
            if not settle and self.s.t - began > seconds:
                return

    def go(self, goal):
        """Fly to a point, facing the way we fly so the camera sees what is coming."""
        self.note = "go"
        face = self.s.heading
        way, planned, best, best_t = None, -1.0, 1e9, self.s.t
        if self.avoider:
            self.avoider.looked_at = None              # wait for a fresh look before moving
        while True:
            s = self.s
            off = goal[:2] - s.pos[:2]
            dist = float(np.hypot(*off))
            if dist < 0.6 and abs(goal[2] - s.pos[2]) < 0.5 and np.linalg.norm(s.vel) < 0.6:
                return
            if dist < best - 0.5:
                best, best_t = dist, s.t
            if s.t - best_t > 45:
                raise Abort("I cannot get any closer to the point, so I am stopping here.")
            aim, limit = goal[:2], self.speed
            if self.avoider and dist > 0.8:
                if s.t - planned > 0.2:
                    way, planned = self.avoider.way(s.pos, goal), s.t
                seen = self.avoider.looked_at
                if way is None or seen is None or s.t - seen > 1.5:
                    limit = 0.0                        # blind or boxed in: wait here
                else:
                    aim = way[0]
                    limit = min(limit, max(0.35, 0.6 * (way[1] - 1.2)))
            to = aim - s.pos[:2]
            near = float(np.hypot(*to))
            if near > 1.0:
                face = math.degrees(math.atan2(to[0], to[1]))
            turn = abs(wrap(face - s.heading))
            if self.avoider and turn > 25:
                limit = 0.0                            # look before you go
            last = dist if near >= dist - 0.3 else near + 2      # only slow down for the goal
            v = to / max(near, 1e-6) * min(limit, self.POS_GAIN * last)
            self.target = np.array([aim[0], aim[1], goal[2]])
            self.steer(v, goal[2], face)
            yield

    def land(self):
        self.note = "land"
        spot, face = self.s.pos.copy(), self.s.heading
        height, still = self.s.pos[2], self.s.t
        while self.s.t - still < 1.0:
            height = max(height - 0.6 * self.dt, self.s.pos[2] - 0.8)
            self.hold(np.array([spot[0], spot[1], height]), face)
            if self.s.vel[2] < -0.15:
                still = self.s.t
            yield
        self.sticks.update({ROLL: 0.0, PITCH: 0.0, YAW: 0.0, THROTTLE: -1.0})
        for _ in self.for_seconds(0.5):
            yield

    # ----- called for every picture

    def tick(self, state, plan):
        """Returns True while the flight goes on."""
        self.dt = 0.0 if self.s is None else min(state.t - self.s.t, 0.1)
        self.s = state
        if max(abs(state.roll), abs(state.pitch)) > 75:
            raise Abort("The drone has tipped over.")
        try:
            next(plan)
            return True
        except StopIteration:
            return False


# ---------------------------------------------------------------- flights

class Copy:
    """Also writes everything that is printed to last_run.txt, so a run can be checked later."""

    def __init__(self, screen, file):
        self.screen, self.file = screen, file

    def write(self, text):
        self.file.write(text.replace("\r", "\n"))
        self.file.flush()
        return self.screen.write(text)

    def flush(self):
        self.screen.flush()


def points(text, height):
    out = []
    for p in text.split():
        n = [float(v) for v in p.split(",")]
        if len(n) not in (2, 3):
            ul.stop(f'"{p}" should be "forward,right" or "forward,right,height"')
        out.append((n[0], n[1], n[2] if len(n) == 3 else height))
    return out


def flight(brain, route, height, seconds):
    """The whole flight as one plan."""
    start, face = brain.s.pos.copy(), brain.s.heading
    h = math.radians(face)
    yield from brain.takeoff(height)
    if not route:
        yield from brain.stay(start + (0, 0, height), face, seconds)
    for forward, right, up in route:
        goal = start + (forward * math.sin(h) + right * math.cos(h),
                        forward * math.cos(h) - right * math.sin(h), up)
        print(f"Going to {forward:g} m forward, {right:g} m right, {up:g} m high")
        yield from brain.go(goal)
        yield from brain.stay(goal, brain.s.heading, 1.0)
    yield from brain.land()


def countdown(seconds):
    """Time to go back to the game and press Resume."""
    for n in range(seconds, 0, -1):
        print(f"  starting in {n}...   ", end="\r", flush=True)
        time.sleep(1)
    print(" " * 30, end="\r")


def fly(args, settings, screen=None):
    """With a screen given (from check) everything is ready and it starts by itself."""
    link = ul.Link()
    ul.wait_for_game(link)
    avoider = None
    if args.avoid:
        from avoid import Avoider, Depth
        avoider = Avoider(settings["fov"], settings["tilt"], Depth(ul.HOME))
    asked = screen is None
    panel, track = Panel(), Track()
    route = points(args.route, args.height) if args.command == "fly" else []
    brain = Brain(settings, args.speed, avoider)
    if asked:
        print("Put the drone on open ground, armed, throttle down, Ctrl+Shift+I panel showing.")
        print("To take over, move the roll, pitch or yaw stick.")
        input("Press Enter, then switch to the game: ")
        countdown(args.wait)
        screen = Screen.open()

    ul.FLIGHTS.mkdir(exist_ok=True)
    out = ul.FLIGHTS / time.strftime("auto_%Y%m%d_%H%M%S.csv")
    last, plan, message, stop = screen.count, None, "Landed.", threading.Event()
    rest = list(link.s.real)
    began = time.monotonic()
    with out.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow("t east north up v_east v_north v_up heading roll pitch to_east to_north to_up "
                     "s_roll s_pitch s_throttle s_yaw hover doing".split())
        try:
            while True:
                last, frame, t = screen.next(last)
                state = track.update(screen.read(panel, frame), t) if frame is not None else None
                if any(abs(link.s.real[c - 1] - rest[c - 1]) > 300 for c in (ROLL, PITCH, YAW)):
                    raise Abort("You have control.")
                if state is None:
                    now, seen = time.monotonic(), track.state.t if track.state else began
                    if now - seen > (0.7 if plan else 5):
                        raise Abort("I cannot read the position panel (Ctrl+Shift+I), so I let go.")
                    if plan:                           # level out until the next good picture
                        brain.sticks.update({ROLL: 0.0, PITCH: 0.0, YAW: 0.0})
                        link.send(brain.sticks)
                    continue
                if plan is None:
                    if avoider and abs(frame.shape[1] - WIDTH) > 20:
                        raise Abort("Avoiding obstacles needs the game in full screen on the 16:9 monitor.")
                    if t - began < 0.5:                # let the speed estimate settle
                        continue
                    plan = flight(brain, route, args.height, args.seconds)
                    brain.s = state
                    if avoider:
                        threading.Thread(target=avoider.run, args=(screen, track, brain.tilt, stop),
                                         daemon=True).start()
                    ul.say("Autopilot on.")
                going = brain.tick(state, plan)
                link.send(brain.sticks)
                s = state
                log.writerow([f"{v:.3f}" for v in (s.t - began, *s.pos, *s.vel, s.heading, s.roll, s.pitch,
                              *brain.target, *(brain.sticks[c] for c in (1, 2, 3, 4)), brain.hover)] + [brain.note])
                if not going:
                    break
        except Abort as e:
            message = str(e)
        except KeyboardInterrupt:
            message = "Stopped."
        finally:
            stop.set()
            link.release()
            if asked:
                screen.close()
    settings["hover"] = brain.hover if brain.note != "take off" else settings.get("hover", -0.5)
    SETTINGS.write_text(json.dumps(settings, indent=1))
    ul.say(message)
    print("Flight log:", out)
    return message


def open_game():
    """Starts Uncrashed with the stick link, or uses the one that is open."""
    patience = ul.open_linked()
    ul.wait_for_game(ul.Link(), patience)


# ---------------------------------------------------------------- racing with the trained network

def online():
    import socket
    try:
        socket.create_connection(("1.1.1.1", 443), 1.5).close()
        return True
    except OSError:
        return False


def check(args, settings):
    """A test session: nobody has to touch Terminal in between. Every time the Ctrl+Shift+I
    panel is switched on in a flight, it flies once. What it flies is the one line in next.txt
    (hover, or fly with its options); without that file it hovers."""
    open_game()
    print("The game is reading the Pocket through the link.")
    while True:
        screen = wait_for_panel(True)
        job, file = args, ul.HOME / "next.txt"
        if file.exists():
            try:
                job = options(shlex.split(file.read_text()))
                if job.command not in ("hover", "fly"):
                    raise SystemExit
            except (SystemExit, ValueError):
                print("next.txt is not a hover or fly command, so I only hover.")
                job = args
        print("Flying:", job.command, job.route, "with obstacle avoidance" if job.avoid else "")
        message = fly(job, settings, screen)
        screen.close()
        if message in ("You have control.", "Stopped."):
            return
        wait_for_panel(False).close()


def wait_for_panel(shown):
    """Waits until the panel has been on (or off) for 5 seconds. Returns the open Screen."""
    import cv2
    print("Waiting for the panel to be switched", "on..." if shown else "off...")
    began, saved, screen = time.monotonic(), 0.0, None
    while time.monotonic() - began < 1800:
        try:
            if screen is None:
                screen, panel, since = Screen.open(600), Panel(), None
                last, seen = screen.count, time.monotonic()
            last, frame, t = screen.next(last, 1.0)
        except RuntimeError as e:
            if screen is None:
                raise
            print(f"Lost the picture ({e}), opening it again.")
            frame, seen = None, 0
        if frame is None:
            if time.monotonic() - seen > 10:       # the game made a new window
                screen.close()
                screen = None
            continue
        seen = t
        if t - saved > 5:                          # so the picture can be looked at from outside
            cv2.imwrite(str(ul.HOME / "see.jpg"), frame)
            saved = t
        if (screen.read(panel, frame) is not None) != shown:
            since = None
        elif since is None:
            since = t
        elif t - since > 5:
            if shown:
                print("The panel is readable,", "game in a window." if screen.windowed else "game full screen.")
            return screen
    ul.stop("Nothing happened for 30 minutes, so I stopped.")


def see(args, settings):
    """Shows what the script reads, and with --avoid saves what it thinks is an obstacle."""
    panel, track = Panel(), Track()
    print("Go to the game, press Resume and show the Ctrl+Shift+I panel.")
    countdown(args.wait)
    screen = Screen.open()
    began, first, good, state = time.monotonic(), screen.count, 0, None
    last = first
    ul.say("Reading now.")
    print(f"Reading for {args.seconds:.0f} seconds. Compare these numbers with the game.")
    frame = None
    while time.monotonic() - began < args.seconds:
        last, new, t = screen.next(last)
        if new is None:
            continue
        frame = new
        numbers = screen.read(panel, frame)
        good += numbers is not None
        state = track.update(numbers, t) or state
        if numbers and last % 15 == 0:
            print("Angle %.1f %.1f %.1f   Pos %+04.0f %+04.0f %+04.0f   match %.2f   moved east %+.2f north "
                  "%+.2f up %+.2f m " % (*numbers[:3], *numbers[6:], panel.match, *state.pos), end="\r", flush=True)
    spent, total = time.monotonic() - began, screen.count - first
    print(f"\n\nPictures: {total / spent:.0f} per second, readable: {good} of {total}")
    screen.close()
    if frame is None:
        ul.stop("No pictures arrived. Is the game open and not minimised?")
    import cv2
    cv2.imwrite(str(ul.HOME / "see.jpg"), frame)
    if good:
        print("The game is", "in a window" if screen.windowed else "full screen", f"({frame.shape[1]}x{frame.shape[0]})")
    if not good:
        print("The panel was not found. Leave the pause menu and press Ctrl+Shift+I so it shows bottom left.")
    if args.avoid:
        from avoid import Depth
        near = Depth(ul.HOME)(frame)
        near = (255 * np.clip(near / max(np.percentile(near, 99), 1e-6), 0, 1)).astype(np.uint8)
        cv2.imwrite(str(ul.HOME / "see_depth.jpg"), cv2.applyColorMap(near, cv2.COLORMAP_TURBO))
    print("Saved the last picture in", ul.HOME)
    ul.say("Finished. The numbers are readable." if good else "Finished. I could not find the number panel.")


def options(words=None):
    p = argparse.ArgumentParser(description="Autopilot for Uncrashed.")
    p.add_argument("command", choices=["check", "see", "hover", "fly", "watch", "explore", "train", "learn", "save"])
    p.add_argument("route", nargs="?", default="", help='points such as "15,0 15,10 0,0"')
    p.add_argument("--avoid", action="store_true", help="go around obstacles")
    p.add_argument("--height", type=float, default=3.0, help="height in metres (default 3)")
    p.add_argument("--speed", type=float, default=2.0, help="top speed in m/s (default 2)")
    p.add_argument("--seconds", type=float, default=15, help="how long to hover or read (default 15)")
    p.add_argument("--wait", type=int, default=10, help="seconds to get back to the game (default 10)")
    p.add_argument("--fov", type=float, help="camera field of view in the game, degrees")
    p.add_argument("--tilt", type=float, help="camera angle in the game, degrees")
    p.add_argument("--relearn", action="store_true", help="check the stick directions again")
    p.add_argument("--pace", type=float, help="explore: speed in m/s for this session (without it, it uses what it has learned)")
    p.add_argument("--no-racer", action="store_true", help="explore: fly without the racing network, also if there is one for this map")
    p.add_argument("--no-learning", action="store_true", help="explore: always fly the normal pace, do not use what was learned")
    p.add_argument("--name", default="", help="watch, explore: a name for the recording, such as the map")
    args = p.parse_args(words)
    if args.command == "fly" and not args.route:
        p.error('fly needs points, for example: fly "15,0 0,0"')
    if args.avoid and args.height < 2:
        p.error("--avoid needs a height of at least 2 m")
    return args


def main():
    if sys.argv[1:2] == ["train"]:                     # reinforcement learning for one map
        import train
        return train.main(sys.argv[2:])
    if sys.argv[1:2] == ["learn"]:                     # the eyes learn from the recorded flights
        sys.path.insert(0, str(ul.HOME / "school"))
        import learn
        return learn.learn(sys.argv[2:])
    args = options()
    if args.command == "save":
        return keep.save()
    record = open(ul.HOME / "last_run.txt", "w")
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *sys.argv[1:], file=record, flush=True)
    faulthandler.enable(record)
    sys.stdout, sys.stderr = Copy(sys.stdout, record), Copy(sys.stderr, record)
    settings = {"fov": 120.0, "tilt": 0.0}
    if SETTINGS.exists():
        settings.update(json.loads(SETTINGS.read_text()))
    settings.update({k: v for k, v in (("fov", args.fov), ("tilt", args.tilt)) if v is not None})
    if args.relearn:
        settings.pop("directions_ok", None)
    try:
        if args.command in ("watch", "explore"):
            keep.later(*keep.missing())                # whatever is not in the folder yet, such as older flights
        if args.command in ("watch", "explore"):
            import live
            return {"watch": live.watch, "explore": live.explore}[args.command](args, settings)
        {"check": check, "see": see}.get(args.command, fly)(args, settings)
    except RuntimeError as e:
        ul.stop(str(e))


if __name__ == "__main__":
    main()
