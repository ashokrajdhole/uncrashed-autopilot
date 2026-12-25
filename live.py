"""
live.py - the exploring pilot in the real game.

    python autopilot.py explore            flies a race it has never seen, and shows what it sees
    python autopilot.py watch --name xyz   you fly, it only shows and records what it sees
"""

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
import way
from course import learn_courses, same_start
from explore import World
from gates import Gate, camera
from pilot import LetGo, Pilot
from screen import GameClock, Panel, Screen, Track, wrap
from sight import Eyes, hurry
from splits import Counter
from view import LiveView

ROLL, PITCH, THROTTLE, YAW = 1, 2, 3, 4
MAPS = ul.HOME / "maps"


def picture_pose(track, before):
    """Where the camera was and how it was turned when the picture was drawn: the panel's angles are
    0.027 s older than the picture, its position 0.01 s."""
    s = track.state
    turn = np.zeros(3)
    if before is not None and .004 < s.t - before.t < .12:
        turn = np.array([s.pitch - before.pitch, s.roll - before.roll, wrap(s.heading - before.heading)]) / (s.t - before.t)
    a = np.array([s.pitch, s.roll, s.heading]) + np.clip(turn, -400, 400) * .027
    return s.pos + s.vel * .01, camera(*np.radians(a))


class Watcher(threading.Thread):
    """Looks at the newest picture again and again, in its own thread: eyes -> world -> live page."""
    PAUSE = .065                                           # seconds from one look to the next

    def __init__(self, eyes, view):
        super().__init__(daemon=True)
        self.eyes, self.view = eyes, view
        self.cond, self.lock = threading.Condition(), threading.Lock()
        self.job, self.stop, self.error = None, False, None
        self.failures = 0
        self.world, self.pilot, self.now, self.over = None, None, None, False
        self.took, self.looks = 0., 0
        self.times, self.spent, self.rate, self.before = 0, [0., 0.], 10., 0.

    def give(self, t, game, frame, top, pose, heading, speed):
        """t: time on the clock, game: time in the game's physics."""
        with self.cond:
            self.job = (t, game, frame, top, pose, heading, speed)
            self.cond.notify()

    def run(self):
        hurry()
        while not self.stop:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None or self.stop, 1)
                job, self.job = self.job, None
            if job is None or job[2] is None:
                continue
            rest = self.PAUSE - (time.monotonic() - self.before)
            if rest > .004 and self.world is not None:     # more looks than this do not help, but they take time from the game
                time.sleep(rest)
                with self.cond:
                    job, self.job = self.job or job, None
            try:
                self.look(*job)
                self.failures = 0
            except Exception as e:                     # must not end the flight in silence, but one bad picture is no reason to stop
                import traceback
                traceback.print_exc()
                self.failures += 1
                if self.failures > 2:
                    self.error = e

    def look(self, t, game, frame, top, pose, heading, speed):
        began = time.monotonic()
        sight = self.eyes(frame, top)
        seen = time.monotonic()
        x, R = pose if pose is not None else (None, None)
        world, pilot = self.world, self.pilot
        if world is not None and pose is not None:
            with self.lock:
                world.see(sight, x, R, game, pilot.crossed[0] if pilot is not None and pilot.crossed else None)
            if pilot is not None:
                pilot.plan(game)
        self.times += 1
        self.spent = [.95 * a + .05 * b for a, b in zip(self.spent, (seen - began, time.monotonic() - seen))]
        self.rate = .95 * self.rate + .05 / max(began - self.before, .01)
        self.before, self.view.looks = began, self.rate
        self.view.give(t, sight["picture"], sight, x, R, heading, speed, world, pilot, self.now, self.over)
        self.took, self.looks = .9 * self.took + .1 * (time.monotonic() - began), self.looks + 1
        self.sight = sight


class Log:
    """Pictures, numbers and results of one flight in a folder."""

    def __init__(self, name, sticks=False):
        import cv2
        self.folder = ul.FLIGHTS / (time.strftime(f"{name[0]}_%Y%m%d_%H%M%S") + (f"_{name[1]}" if name[1] else ""))
        while self.folder.exists():                    # two tries within one second
            time.sleep(.3)
            self.folder = ul.FLIGHTS / (time.strftime(f"{name[0]}_%Y%m%d_%H%M%S") + (f"_{name[1]}" if name[1] else ""))
        (self.folder / "frames").mkdir(parents=True)
        (self.folder / "sharp").mkdir()
        self.file = (self.folder / "flight.csv").open("w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow("t east north up v_east v_north v_up heading roll pitch s_roll s_pitch s_throttle s_yaw "
                          "angle_x angle_y angle_z digits_x digits_y digits_z counted green doing".split())
        self.pictures, self.last, self.big = queue.Queue(40), -9., -9.

        def save():
            hurry("utility")
            while (item := self.pictures.get()) is not None:
                t, frame = item
                if t - self.big > 2.5:
                    self.big = t
                    cv2.imwrite(str(self.folder / "sharp" / f"{round(1000 * t):07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
                small = cv2.resize(frame, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(self.folder / "frames" / f"{round(1000 * t):07d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.saver = threading.Thread(target=save)
        self.saver.start()

    def picture(self, t, frame):
        if t - self.last > .09 and not self.pictures.full():
            self.pictures.put((t, frame))
            self.last = t

    def row(self, t, s, sticks, numbers, counted, green, doing):
        self.csv.writerow([f"{v:.4f}" for v in (t, *s.pos, *s.vel, s.heading, s.roll, s.pitch, *sticks)]
                          + [*numbers[:3], *numbers[6:9], counted, int(green), doing])

    def close(self):
        self.pictures.put(None)
        self.saver.join()
        self.file.close()


# ---------------------------------------------------------------- maps

def map_file(numbers):
    """The map that belongs to this start place, if there is one."""
    for f in sorted(MAPS.glob("*.json")) if MAPS.exists() else []:
        m = json.loads(f.read_text())
        if same_start(numbers, m["start_digits"], m["start_heading"]):
            return f, m
    return None, None


def been_there(world, pilot):
    """Every place where a drone has been in this race, one for each 40 cm. Those are free."""
    p = np.array([x[:3] for x in pilot.trail]).reshape(-1, 3)
    p = np.concatenate([world.free, p]) if world.free is not None else p
    return np.round(p[np.sort(np.unique(np.floor(p / .4), axis=0, return_index=True)[1])], 2).tolist() if len(p) else []


def save_map(file, numbers, world, known, complete, pilot, legs=None, before=None):
    gates = [[*np.round(g.spot, 3).tolist(), round(math.degrees(g.g[3]) % 360, 2), round(g.half, 3)] for g in world.done]
    for i, old in enumerate(known[:len(gates)]):           # one bad flight must not spoil the map
        if math.dist(gates[i][:3], old[:3]) > 3 and not (i < len(pilot.known) and pilot.known[i].denied):
            gates[i] = old
    sure = [not (g.rough or (i < len(pilot.known) and gates[i] is known[i] and pilot.known[i].rough)) for i, g in enumerate(world.done)]
    sure += [not g.rough for g in pilot.known[len(gates):]]
    gates += [k for k in known[len(gates):]]
    p, q = world.line.points(np.array([-590., -590.]), np.array([590., 590.]))
    m = dict(version=2, legs={str(k): v for k, v in (legs or {}).items()}, start_digits=list(numbers[6:9]), start_heading=numbers[2], gates=gates, sure=sure, certain=[bool(g.certain) for g in pilot.known], complete=complete, bumps=[list(map(float, b)) for b in world.bumps],
             line=np.round(np.c_[p, q], 2).tolist(), trail=[[round(float(v), 2) for v in x[:3]] for x in pilot.trail], free=been_there(world, pilot), times=[round(float(t), 2) for t in pilot.times])
    m.update({k: v for k, v in (before or {}).items() if k.startswith("yours") or k in ("race_pace", "title")})      # the line that you flew
    MAPS.mkdir(exist_ok=True)
    file = file or MAPS / time.strftime("map_%Y%m%d_%H%M%S.json")
    file.write_text(json.dumps(m))
    return file


def remembered(m):
    """World and gates from a saved map."""
    world = World()
    if m is None:
        return world, []
    if m.get("version", 1) > 1:                        # the first version flew badly when the game was slow and hit things that were not in the way
        world.bumps = [tuple(b) for b in m["bumps"]]
    free = (m.get("free") or []) + (m.get("trail") or [])
    world.free = np.array(free)[:, :3] if free else None
    if m["line"]:
        a = np.array(m["line"])
        world.line.add(a[:, :2], 1 / np.maximum(a[:, 2], .05))
    sure, certain = m.get("sure") or [], m.get("certain") or []
    known = [Gate.known(g, *((.15, False) if i >= len(sure) or sure[i] else (.4, True))) for i, g in enumerate(m["gates"])]
    for g, c in zip(known, certain):
        g.certain = bool(c)
    if m.get("yours"):                                 # you flew here before: your line is the way, and it is free
        points, at = way.from_flight(np.array(m["yours"]), [g.spot for g in known])
        world.ways = way.Way(points, at, [(g.spot, g.face, g.half) for g in known])
        world.free = np.concatenate([world.ways.x, points] + ([world.free] if world.free is not None else []))
    return world, known


# ---------------------------------------------------------------- flying

def explore(args, settings):
    from autopilot import open_game
    from train import Racer
    drone = json.loads(sorted(ul.FLIGHTS.glob("mission_*/drone.json"))[-1].read_text())
    open_game()
    sys.setswitchinterval(5e-4)                            # the threads take turns quickly: nobody waits long for the others
    hurry()
    eyes = Eyes(ul.HOME / "eyes.onnx", tell=print)
    learn_courses(ul.FLIGHTS, MAPS, print)                             # races that you flew yourself since the last time
    link, panel = ul.Link(), Panel()
    screen = Screen.open(600)
    view = LiveView()
    watcher = Watcher(eyes, view)
    watcher.start()
    print(f"\nLive picture: {view.url} (it has just been opened in your browser)")
    print("Open any race, show the panel (Ctrl+Shift+I), centre the sticks, throttle down. Then press Restart.")
    print("I take over as soon as the drone hangs at the start. Move roll, pitch or yaw to take it back.")
    ul.say("Ready. Press restart in any race.")
    before = {}
    try:
        while one_race(args, link, panel, screen, watcher, view, drone, Racer, before):
            pass
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        link.release()
        watcher.stop = True
        view.close()
        screen.close()


def near_by(a, b, cm):
    """Do two panel readings show the same place?"""
    return all(abs((p - q + 500) % 1000 - 500) < cm for p, q in zip(a[6:9], b[6:9]))


def wait_for_start(screen, panel, watcher, link, before_run):
    """The drone hangs level and dead still at the start, and there is a green gate or a green line in sight.
    Says after a while what is still missing."""
    last, still, since = screen.count, None, None
    watcher.world = watcher.pilot = None
    began, told, seen = time.monotonic(), None, dict(picture=-99., panel=-99., level=-99., still=-99.)
    watcher.now = "Waiting for you to press Restart in a race"
    while True:
        last, frame, t = screen.next(last, 1.0)
        now = time.monotonic()
        lack = ("I get no pictures of the game. Is its window minimised?" if now - seen["picture"] > 3 else
                "I do not see the number panel. Press Ctrl+Shift+I in the race until it shows at the bottom left." if now - seen["panel"] > 3 else
                "Please pull the throttle stick all the way down." if link.s.real[2] > 250 else
                "The race has not started yet. Press Restart, so that the drone hangs level at the start." if now - max(seen["level"], seen["still"]) > 3 or now - seen["still"] > 4 else
                "The drone hangs at the start, but I see no green checkpoint and no green line from here.")
        if now - began > 6 and lack != told:
            told, began = lack, now - 3                    # the next message at the earliest in 3 seconds
            print("Waiting: " + lack)
            watcher.now = "Waiting: " + lack
        if frame is None:
            continue
        seen["picture"] = now
        numbers = screen.read(panel, frame)
        watcher.give(t, t, frame, screen.top, None, 0., 0.)
        if numbers is not None:
            seen["panel"] = now
        if numbers is None or abs(numbers[0] - 180) > 1 or abs(numbers[1] - 180) > 1 or link.s.real[2] > 250:
            still = None
            continue
        seen["level"] = now
        key = (numbers[2], *numbers[6:9])
        if key != still:
            still, since = key, t
        end = before_run.get("end")
        if end is not None and near_by(numbers, end, 120) and not near_by(numbers, before_run["start"], 5):
            continue                                   # it only lies where the last flight ended
        if t - since > .5:
            seen["still"] = now
        s = getattr(watcher, "sight", None)
        if t - since > .5 and s is not None and (s["green"] is not None or (s["line"] > .5).sum() > 60):
            return last, numbers, t


def length_of(start, m):
    """How many checkpoints this race has, if that is known from an earlier flight."""
    if m and m["complete"]:
        return len(m["gates"])
    for f in ul.FLIGHTS.glob("mission_*/track.json"):
        t = json.loads(f.read_text())
        if same_start(start, t["start_digits"], t["start_heading"]):
            return len(t["gates"])
    most = None
    for f in sorted(ul.FLIGHTS.glob("watch_*/result.json")):       # a race that you flew to the end
        try:
            r = json.loads(f.read_text())
            if r.get("message") != "The race was over." or r.get("gates", 0) < 3:
                continue
            exact = f.parent / "course.json"           # counted again in the pictures: never one too many
            exact = json.loads(exact.read_text()) if exact.exists() else None
            if exact and not exact["complete"]:
                continue
            with (f.parent / "flight.csv").open() as file:
                row = next(csv.DictReader(file))
            digits, heading = [float(row[k]) for k in ("digits_x", "digits_y", "digits_z")], float(row["angle_z"])
        except (OSError, ValueError, KeyError, StopIteration, TypeError):
            continue
        if same_start(start, digits, heading):
            most = min(most or 999, len(exact["gates"]) if exact else r["gates"] + 1)    # at the last checkpoint the game shows the results instead of a split time
    return most


RACE = (7., 9., 15.)                                       # speed limit of the racing network: lowest, first flight, highest


def racer_for(file, m, Racer, drone, args):
    """The hands of the pilot: with the racing network (train.py) if this map has one. Returns (hands, its speed limit or None)."""
    net = file.with_suffix(".racer.npz") if file else None
    if net is None or not net.exists() or args.no_racer:
        return Racer(None, drone=drone), None
    pace = args.pace or m.get("race_pace") or RACE[1]
    hands = Racer(net, pace)
    spots = [g[:3] for g in m["gates"]][:len(hands.c["at"])]
    if len(spots) < len(hands.c["at"]) - 1 or any(math.dist(a, b) > 3.5 for a, b in zip(spots, hands.c["spot"])):
        print("The racing network was trained for an older version of this map, so the normal pilot flies. Train it again with: autopilot.py train")
        return Racer(None, drone=drone), None
    return hands, pace


def one_race(args, link, panel, screen, watcher, view, drone, Racer, before_run):
    from autopilot import online
    last, start, first = wait_for_start(screen, panel, watcher, link, before_run)
    file, m = map_file(start)
    total = length_of(start, m)
    whole = not online()
    if not whole and total is None:                    # nobody knows yet where it ends, and no computer-made time may reach the leaderboard
        print("\nI do not know this race yet. Fly it to the end once yourself: I record it, and from then on I fly it.")
        ul.say("I do not know this race yet. Please fly it once. Then I can do it.")
        going = record(args, link, panel, screen, watcher, view, once=True)
        before_run.update(start=start, end=None)
        return going
    before_run.update(start=start, end=None)
    world, known = remembered(m)
    remember = list(m["gates"]) if m else []
    hands, racing = racer_for(file, m, Racer, drone, args)
    pilot = Pilot(hands, args.pace if args.pace and not racing else 5.0, world, known)
    pilot.legs = {int(k): float(v) for k, v in (m or {}).get("legs", {}).items()} if not args.no_learning else {}
    if world.ways is not None and not pilot.legs and not args.no_learning:
        pilot.legs = {k: 1.3 for k in range(len(known) + 1)}      # on your line it can start faster
    log = Log(("explore", args.name))
    view.record(log.folder / "seen.mp4")
    if m:
        print(f"I know this start: {len(known)} checkpoints from earlier tries" + (", the whole course." if m["complete"] else ".") + (" I follow the line that you flew." if world.ways is not None else ""))
    if racing:
        print(f"The racing network flies this race, at most {racing:.0f} m/s ({3.6 * racing:.0f} km/h). The normal pilot helps when it gets off its line.")
    print("Flying." if not known else "Flying again.")
    watcher.error, watcher.failures = None, 0
    watcher.now, watcher.over, watcher.world, watcher.pilot = None, False, world, pilot
    track, counter, clock, rest = Track(), Counter(), GameClock(), list(link.s.real)
    began, sticks, counted = None, None, (0, -9.)
    message, numbers, frame, t, back, looks0, complete = None, start, None, first, 0, watcher.looks, False
    seen, missed_box, near = first, False, False
    try:
        while True:
            box = frame is not None and counter.look(frame, screen.top, t) and began is not None
            previous = track.state
            fresh = numbers is not None and frame is not None and clock.tick(numbers, t, previous)
            repeated = numbers is not None and not fresh and began is not None
            if repeated:                               # the same picture again: nothing new to decide
                seen = t
                link.send({c: float(v) for c, v in zip((ROLL, PITCH, THROTTLE, YAW), sticks)})
            s = track.update(numbers, clock.now) if fresh or (numbers is not None and began is None) else None
            if len(pilot.times) != counted[0]:
                counted = (len(pilot.times), t)
            if any(abs(link.s.real[c - 1] - rest[c - 1]) > 300 for c in (ROLL, PITCH, YAW)):
                raise LetGo("You have control.")
            near = (len(pilot.times) == total - 2 and pilot.crossed is not None and len(known) >= total and track.state is not None
                    and np.linalg.norm(track.state.pos - known[total - 1].spot) < 9)      # so fast that the game has not confirmed the one before yet
            if not whole and (len(pilot.times) >= total - 1 or near):
                message = "I let go before the last checkpoint, because this Mac is online."
                break
            if repeated:
                missed_box = missed_box or box
            elif s is None:
                if began is not None and t - seen > .35 and pilot.crossed is not None:
                    with watcher.lock:                 # the results took the panel's place: that was the last gate
                        if clock.now - pilot.counted_at > 1.0:
                            pilot.count(clock.now, "the results are shown")
                    complete, message = True, "Finished the whole course."
                    break
                if began is not None and t - seen > .6 and seen - counted[1] < 1.2:
                    complete, message = True, "Finished the whole course."
                    break
                if t - seen > 1.0:
                    raise LetGo("I lost the position panel, so I let go.")
            else:
                seen, before_run["end"] = t, numbers
                pose = picture_pose(track, previous)
                if frame is not None:                  # the very first round has numbers but no picture yet
                    watcher.give(t, clock.now, frame, screen.top, pose, s.heading, float(np.linalg.norm(s.vel)))
                if began is None:
                    if np.linalg.norm(s.pos) > .05:
                        began = t
                        print("Take-off.")
                    elif t - first > 18:
                        raise LetGo("The race does not start, so I let go.")
                    turn = (t - first) % 2.4           # throttle down to arm, then slowly up, everything else centred
                    hands.sticks(clock.now, s.pos, s.vel, s.heading, s.roll, s.pitch, (0, 0, -.35, 0))
                    sticks = np.array([0, 0, -1. if turn < .7 else min(-.25 + .4 * (turn - .7), .15), 0.])
                else:
                    same = t - began > 1.5 and all(abs(a - b) < 1.5 for a, b in zip(numbers[6:9], start[6:9])) and max(abs(numbers[0] - 180), abs(numbers[1] - 180), abs(wrap(numbers[2] - start[2]))) < .15
                    back = back + 1 if same else 0
                    if back >= 3:
                        raise LetGo("Restarted.")
                    with watcher.lock:
                        sticks = pilot.step(clock.now, s.pos, s.vel, s.heading, s.roll, s.pitch, box or missed_box, wall=t)
                    missed_box = False
                link.send({c: float(v) for c, v in zip((ROLL, PITCH, THROTTLE, YAW), sticks)})
                log.row(t - first, s, sticks, numbers, len(pilot.times), clock.now - world.green_at < .2, pilot.mode if began else "start")
            if frame is not None:
                log.picture(t - first, frame)
            if watcher.error:
                raise LetGo(f"My eyes failed ({watcher.error}), so I let go.")
            last, frame, t = screen.next(last, .3)
            if frame is None and t - seen > .8:
                raise LetGo("I get no more pictures, so I let go.")
            numbers = screen.read(panel, frame) if frame is not None else None
    except (LetGo, RuntimeError) as e:
        message = str(e)
    except KeyboardInterrupt:
        message = "Stopped."
    finally:
        link.release()
        watcher.now, watcher.over = message, True
        time.sleep(.3)
        view.record(None)
        log.close()
    n, looks = len(pilot.times), watcher.looks - looks0
    crashed = None if complete or n >= (total or 99) - 1 else pilot.faults.get(n) or ("stopped" if pilot.fast and pilot.fast[-1][1] < .8 and t - first > 6 else None)
    legs = pilot.learned(crashed)
    if n or world.bumps:
        if racing and pilot.raced and not args.pace and message != "Stopped.":
            clean = not pilot.faults and not crashed and n >= len(hands.c["at"]) - 1 - near
            pace = min(racing + 1, RACE[2]) if clean else max(racing - 1, RACE[0]) if pilot.faults or crashed else racing
            if pace != racing:
                print(f"The racing network flies with at most {pace:.0f} m/s next time ({'that was clean' if clean else 'something went wrong this time'}).")
            m = {**m, "race_pace": pace}
        file = save_map(file, start, world, remember, complete or bool(m and m["complete"]), pilot, legs, m)
    (log.folder / "result.json").write_text(json.dumps(dict(message=message, gates=n, complete=complete, times=[round(float(x), 2) for x in pilot.times], known=len(known),
        eyes=dict(pictures=looks, seconds=round(watcher.took, 4), where=watcher.eyes.where, network=round(watcher.spent[0], 4), thinking=round(watcher.spent[1], 4), page_error=str(view.error or ""), game_picture=round(clock.gap, 4), game_time=round(clock.now, 1), wall_time=round(t - first, 1)), events=[[round(a, 2), b] for a, b in pilot.events], start=start,
        map=[[*np.round(g.spot, 2).tolist(), round(math.degrees(g.g[3]), 1), round(g.half, 2)] for g in world.done])))
    if clock.gap > .036:
        print(f"The game needed {1000 * clock.gap:.0f} ms for a picture, so its physics ran in slow motion. Lower graphics settings in the game help.")
    print(f"{message} {n} checkpoints done. I looked at {looks / max(t - first, 1):.0f} pictures a second ({1000 * watcher.took:.0f} ms each). Saved {log.folder.name}")
    keep.later(log.folder.name)
    ul.say(message)
    if message == "Stopped.":
        return False
    up = [k + 1 for k, v in legs.items() if v > pilot.legs.get(k, 1.) + .005]
    down = [k + 1 for k, v in legs.items() if v < pilot.legs.get(k, 1.) - .005]
    name = lambda q: ", ".join(map(str, q))
    if not args.no_learning and (up or down):
        print("Learned for the next try: " + "; ".join(([f"faster to checkpoint {name(up)}"] if up else []) + ([f"slower to checkpoint {name(down)}"] if down else [])))
    print("Press Restart for another try (I remember the checkpoints), or Ctrl+C here to stop.")
    return True


def end_of_watch(log, view, gates, world, message):
    """Closes the recording of a race that you flew."""
    view.record(None)
    log.close()
    done = [[*np.round(g.spot, 2).tolist(), round(math.degrees(g.g[3]), 1), round(g.half, 2)] for g in world.done if g.g is not None] if world is not None else []
    line = []
    if world is not None:
        p, q = world.line.points(np.array([-590., -590.]), np.array([590., 590.]))
        line = np.round(np.c_[p, q], 2).tolist()
    (log.folder / "result.json").write_text(json.dumps(dict(message=message, gates=gates, map=done, line=line)))

    def after():                                           # while you go on flying
        learn_courses(ul.FLIGHTS, MAPS, print)
        keep.later(log.folder.name)
    work = threading.Thread(target=after, daemon=False)
    work.start()
    return work


def watch(args, settings):
    """You fly. The page shows what the network sees, and everything is recorded to learn from."""
    from autopilot import open_game
    open_game()
    sys.setswitchinterval(5e-4)                            # the threads take turns quickly: nobody waits long for the others
    eyes = Eyes(ul.HOME / "eyes.onnx", tell=print)
    hurry()
    link, panel, screen = ul.Link(), Panel(), Screen.open(600)
    view = LiveView()
    watcher = Watcher(eyes, view)
    watcher.now = "Watching"
    watcher.start()
    print(f"\nLive picture: {view.url}\nFly any race with the panel on (Ctrl+Shift+I). Every race is saved by itself. Ctrl+C here ends it.")
    ul.say("I am watching. Go and fly.")
    try:
        record(args, link, panel, screen, watcher, view)
    finally:
        watcher.stop = True
        view.close()
        screen.close()


def record(args, link, panel, screen, watcher, view, once=False):
    """Records the races that you fly. once: only the next one. Returns False if it was ended with Ctrl+C."""
    last, log, track, seen, counter = screen.count, None, None, -99., Counter()
    centre = lambda c: (link.s.real[c - 1] - 1023.5) / 1023.5
    watcher.now, watcher.pilot = "You fly, I record this race", None
    try:
        while True:
            last, frame, t = screen.next(last, 1.0)
            if frame is None:
                continue
            numbers = screen.read(panel, frame)
            if numbers is None:
                watcher.give(t, t, frame, screen.top, None, 0., 0.)
                if log is not None and t - seen > 4:
                    print(f"Saved {log.folder.name} ({gates} checkpoints)")
                    work = end_of_watch(log, view, gates, watcher.world, "The race was over.")
                    watcher.world = watcher.pilot = None
                    log = None
                    if once:
                        watcher.now = "Making a map of your race"
                        print("Making a map of your race. This takes a few seconds ...")
                        work.join()
                        print("Press Restart, and I fly it.")
                        ul.say("Thank you. Press restart, and I fly it.")
                        return True
                continue
            seen = t
            if log is None:
                log, track, first, gates, shown = Log(("watch", args.name)), Track(), t, 0, None
                view.record(log.folder / "seen.mp4")
                watcher.world = World()
            previous = track.state
            s = track.update(numbers, t)
            if s is None:
                if track.lost_for(t) > .4:             # Restart or a new race: begin a new file
                    seen = -99.
                    end_of_watch(log, view, gates, watcher.world, "Restarted.")
                    log = None
                    if once:                           # maybe another race this time
                        watcher.world = None
                        return True
                continue
            if counter.look(frame, screen.top, t):
                gates += 1
                watcher.now = f"Watching: the game counted checkpoint {gates}"
            watcher.give(t, t, frame, screen.top, picture_pose(track, previous), s.heading, float(np.linalg.norm(s.vel)))
            w = watcher.world
            if w is not None and w.target is not None and w.target.sure < 1.0 and w.target.last and t - w.target.last > .5 and np.linalg.norm(s.pos - w.target.spot) < 3 and (s.pos - w.target.spot) @ w.target.face > 0:
                with watcher.lock:
                    w.finish(w.target)
            log.picture(t - first, frame)
            log.row(t - first, s, [centre(c) for c in (1, 2, 3, 4)], numbers, gates, t - (w.green_at if w else -9) < .2, "you")
    except KeyboardInterrupt:
        print("Stopped.")
        return False
    finally:
        if log is not None:
            end_of_watch(log, view, gates, watcher.world, "Stopped.")
