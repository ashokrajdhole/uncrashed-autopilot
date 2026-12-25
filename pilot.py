"""
pilot.py - decides where to fly in a race that nobody has flown before (see explore.py).

    go      fly the route to the green gate and through it
    look    the next green gate is not in sight: follow the guide line, or turn round slowly
    back    the gate was not counted, or the drone got stuck: back along the way it came
"""

import math

import numpy as np

from gates import Gate
from hands import AHEAD, situation
from train import PUSH, YAW_RATE
from explore import Route, World, even, find_way, same_gate, smooth


class LetGo(Exception):
    pass


def wrap(a):
    return (a + 180) % 360 - 180


class Pilot:
    WAIT = 1.2                     # seconds in which the game must count a gate
    TRIES = 6
    LATE = .15                     # seconds until a command reaches the drone
    TILT = .13                     # and until it has leaned over
    HANDS = None                                       # a learned copy of your hands (hands.py), None: the normal control
    CALM = .35                     # seconds in which a small change of the sticks is carried out
    PULL = 1.9                     # how hard it goes back to the line: m/s for every metre beside it
    MOST = 2.2                     # but never faster than this
    LEAN = .6                      # how fast it learns a steady push, such as wind
    GAS, BRAKE = 2.5, 5.           # how fast the speed limit may rise and fall, m/s2
    FASTEST = 11.0                 # m/s that a leg may reach by learning
    # on a line that somebody flew here before: bends, braking and speeding up in m/s2, how hard back to the line, how far it looks ahead (s)
    KNOWN = dict(side=5.5, brake=4.5, gas=4.0, most=3.5, pull=2.5, tilt=.24)
    STOP = 3.5                     # braking in front of something solid, m/s2
    COAST = .5                     # seconds that it glides on after a gate

    def __init__(self, hands, pace=6.0, world=None, known=(), say=print):
        self.hands, self.pace, self.say = hands, pace, say
        self.w = world or World()
        self.known = list(known)                       # gates remembered from an earlier try, in order
        self.mode, self.why = "look", ""
        self.route = None
        self.trail = []                                # (east, north, up, time) every 25 cm
        self.crossed = None                            # (gate, time, off the middle, place in the trail)
        self.last = self.t0 = None
        self.times, self.tries, self.slow = [], 0, None
        self.turned, self.face, self.look_from, self.climbs = 0., None, None, 0
        self.want = np.zeros(3)
        self.boxes = 0
        self.owed, self.counted_at, self.place = None, -99., 0
        self.lean, self.leant, self.dt = np.zeros(3), None, 0.
        self.stucks, self.bend = 0, np.zeros(3)
        self.sent, self.ahead = [], None               # commands of the last half second: (time, wanted roll and pitch, thrust)
        self.lean_now, self.lean_rate = np.zeros(2), np.zeros(2)
        self.events = []
        self.next_plan = -9.
        self.hands_learned, self.copied = self.HANDS, 0      # the network that learned how you move the sticks (hands.py)
        self.hand = None                               # the last command
        self.pacing = None                             # the speed limit right now
        self.off, self.tried = {}, {}                  # how far off the middle, and the speed, on every leg of this flight
        self.legs = {}                                 # learned speed of every leg (way to a checkpoint), 1 = normal pace
        self.fast = []                                 # speeds of the last moments
        self.racer_on, self.raced = False, set()       # does the racing network fly right now? the legs that it flew
        self.faults = {}                               # what went wrong on which leg of this flight
        self.held, self.slowed = None, 0               # since when something solid holds it back
        if self.known:
            self.w.target = self.known[0]

    # ------------------------------------------------ what happened

    def leg_pace(self):
        """Speed for the way to the next checkpoint: what worked in earlier flights, a bit more every time."""
        return min(self.pace * self.legs.get(len(self.times), 1.0), max(self.pace, self.FASTEST))

    def fault(self, what):
        n = len(self.times)
        self.faults[n] = what

    def learned(self, crashed):
        """The speeds for the next flight. A clean leg gets faster, a fault makes this leg and the one before it slower."""
        new = dict(self.legs)
        for n in range(len(self.times) + bool(crashed)):
            if n in self.raced:                            # the racing network has its own speed
                continue
            bad = self.faults.get(n) or (crashed if n == len(self.times) else None)
            was = self.legs.get(n, 1.0)
            if bad:
                new[n] = max(.6, .75 * min(was, self.tried.get(n, was)))
                if n and n - 1 not in self.faults:
                    new[n - 1] = max(.6, min(new.get(n - 1, 1.0), .92 * self.legs.get(n - 1, 1.0)))
            elif self.off.get(n, 1.) < .45:
                new[n] = min(self.FASTEST / self.pace, 1.12 * was)
        return {n: round(float(v), 3) for n, v in new.items()}

    def event(self, t, text):
        now = self.wall - self.wall0
        self.events.append((now, text))
        self.say(f"  {now:6.2f} s  {text}")

    def count(self, t, how):
        gate, when, off, _ = self.crossed or (self.w.target, t, None, 0)
        if gate is None or gate.g is None or np.linalg.norm(gate.spot - self.pos) > 4.5:      # it was somewhere else than I thought: here
            v = self.vel / max(np.linalg.norm(self.vel), 1e-6)
            gate = Gate.known([*(self.pos - .2 * self.vel), math.degrees(math.atan2(v[0], v[1])), 1.5], trust=.6)
            if abs(v[2]) > .8:
                gate.g[4] = gate.anchor[0][4] = math.copysign(math.pi / 2, -v[2])
            off = None
        self.off[len(self.times)] = 1. if off is None else off
        self.tried[len(self.times)] = self.legs.get(len(self.times), 1.0)
        self.times.append(self.wall - self.wall0 - (t - when))
        n = len(self.times)
        self.event(t, f"checkpoint {n} done ({how}{'' if off is None else f', {off:.2f} m from its middle'})")
        gate.passed = self.trail[-1][:3] if self.trail else None
        nxt = self.w.next if self.w.moved is not None else self.w.new if self.w.new is not None and self.w.new.g is not None else None
        if nxt is not None and same_gate(nxt, gate, self.pos):
            nxt = None
        if nxt is None and n < len(self.known):
            nxt = self.known[n]
        self.w.finish(gate, nxt, t)
        self.counted_at, self.place = t, (self.crossed[3] if self.crossed else len(self.trail) - 1)
        self.crossed, self.tries, self.route, self.stucks = None, 0, None, 0
        self.mode, self.turned, self.look_from, self.climbs = "look" if nxt is None else "go", 0., None, 0
        self.face = None

    def missed(self, t, why):
        self.tries += 1
        self.fault("missed")
        self.event(t, f"checkpoint {len(self.times) + 1} is not done yet ({why}), going back for it")
        if self.tries >= self.TRIES:
            raise LetGo(f"I could not get checkpoint {len(self.times) + 1} in {self.tries} tries, so I let go.")
        g, place = self.w.target, self.crossed[3] if self.crossed else len(self.trail) - 1
        if g.flat and self.crossed and self.crossed[2] < .7 * g.half:   # then it has to be flown through the other way
            g.other_way = not g.other_way
            self.event(t, "trying it from the other side")
        way = np.array([p[:3] for p in self.trail])
        room = (way - g.spot) @ g.face
        i = min(place, len(way) - 1)
        need = 4.0 + 1.5 * self.tries
        while i > 0 and (room[i] > -need or np.linalg.norm(way[i] - way[-1]) < 1.5):
            i -= 1
            if place - i > 120:
                break
        self.retreat(t, i)
        self.crossed = None

    def retreat(self, t, i):
        self.mode, self.goal_i = "back", i
        self.backway = np.array([p[:3] for p in self.trail[i:]])[::-1]
        self.back_k, self.back_since = 0, t

    # ------------------------------------------------ every picture

    def step(self, t, pos, vel, heading, roll, pitch, box=False, wall=None):
        """Four sticks, -1 to 1. box: the game has just shown a split time. t: time in the game's physics,
        wall: time on the clock, for the report."""
        self.wall = t if wall is None else wall
        if self.t0 is None:
            self.wall0 = self.wall
        pos, vel, w = np.asarray(pos, float), np.asarray(vel, float), self.w
        if self.t0 is None:
            self.t0, self.last, self.face = t, pos, heading
        dt = max(t - getattr(self, "t", t), 1e-3)
        self.dt = min(dt, .1)
        self.t, self.pos, self.vel, self.heading = t, pos, vel, heading
        fast = float(np.linalg.norm(vel))
        self.fast = [f for f in self.fast if f[0] > t - .3] + [(t, fast)]
        if self.t0 is not None and t - self.t0 > 2 and max(f[1] for f in self.fast) > 2.2 and fast < .3 * max(f[1] for f in self.fast):
            self.fault("hit something")                    # nobody can brake as hard as that
        now = np.array([roll, pitch], float)
        if dt > .004:
            self.lean_rate = np.clip(.5 * self.lean_rate + .5 * (now - self.lean_now) / dt, -300, 300)
        self.lean_now = now
        if self.mode != "back" and (not self.trail or np.linalg.norm(pos - self.trail[-1][:3]) > .25):
            self.trail.append((*pos, t))
        if w.undone:                                       # the last gate is still green, so the game did not count it
            w.undone = False
            if w.done and self.times and w.target is None:
                self.times.pop()
                w.target = w.done.pop()
                self.crossed = (w.target, t, 0., self.place)
                self.missed(t, "it is still green")
        n = len(self.times)
        if w.target is None and self.crossed is None and self.mode != "back" and n < len(self.known) and not self.known[n].denied:
            w.target = self.known[n]                       # nothing green in sight, but I know where it must be
        if w.target is not None and self.crossed is None and self.mode == "go":
            self.crossing(t, pos)
        if box and self.owed and t - self.owed < .9:       # belongs to the gate that the colour has already confirmed
            self.owed = None
        elif box and (self.crossed or t - self.counted_at > 1.6):
            # only one checkpoint can be next, so this one is done, wherever I thought it was.
            # But right after another one it is the same box again, unless I really flew through a gate.
            self.boxes += 1
            self.count(t, "the game showed the split time")
        elif self.crossed and w.moved is not None and w.moved > self.crossed[1] - .15 and t - self.crossed[1] > (
                1.6 if self.boxes else .35) and self.crossed[2] < .95 * self.crossed[0].half:      # where split times are shown, wait for them
            self.count(t, "the green colour moved on")
            self.owed = t
        elif self.crossed and t - self.crossed[1] > self.WAIT:
            g = self.crossed[0]
            if self.crossed[2] > g.half * .95:
                self.missed(t, f"flew past, {self.crossed[2]:.1f} m from its middle")
            elif g.last is not None and g.last > self.crossed[1] + .5:
                self.missed(t, "it is still green")
            elif t - self.crossed[1] > 9:
                self.missed(t, "no sign from the game")
        self.last = pos
        tipped = max(abs(roll), abs(pitch)) > 80
        self.tip = (getattr(self, "tip", None) or t) if tipped else None
        if self.tip and t - self.tip > 2.0:
            raise LetGo("The drone is lying upside down, so I let go.")
        out = self.racing(t, pos, vel, heading, roll, pitch)
        if out is not None:
            return out
        self.bend = np.zeros(3)
        speed, face = self.go(t) if self.mode == "go" and w.target is not None and not self.crossed else self.back(t) if self.mode == "back" else self.look(t, dt)
        speed = self.guard(t, np.asarray(speed, float))
        self.stuck(t, speed)
        self.want = speed
        h = self.hands
        command = h.toward(speed, face, heading, self.bend, self.soon()[1])
        mine = self.like_you(t, face) if self.hands_learned is not None else None
        if mine is not None:
            command = mine
        if self.hand is not None and self.CALM > 0:       # a calm hand: small trembles are swallowed, big movements go through at once
            d = command - self.hand
            command = self.hand + d * np.minimum(1., self.dt / self.CALM * (1 + (np.abs(d) / .25) ** 2))
        self.hand = command
        out = h.sticks(t, pos, vel, heading, roll, pitch, command)
        self.note(t)
        return out

    def note(self, t):
        """Remembers what was really sent: at most 25 to 30 new commands a second."""
        h = self.hands
        a = h.past[0, 0]
        if not self.sent or t > self.sent[-1][0]:
            self.sent = [s for s in self.sent if s[0] > t - .6] + [
                (t, np.array([a[0] * h.drone["full_roll"], a[1] * h.drone["full_pitch"]]), PUSH[0] + (PUSH[1] - PUSH[0]) * (a[2] + 1) / 2)]

    ON, OFF = .9, 1.5                                      # metres from the line: here the racing network takes over, here it hands back

    def racing(self, t, pos, vel, heading, roll, pitch):
        """The sticks from the racing network (train.py), if there is one for this map and the drone is on its line.
        Everywhere else, and after a miss, the normal pilot flies."""
        h = self.hands
        if h.net is None or self.tries or self.mode != "go" or max(abs(roll), abs(pitch)) > 75:
            self.racer_on = False
            return None
        n, at = len(self.times) + (self.crossed is not None), h.c["at"]
        if n >= len(at):
            self.racer_on = False
            return None
        i = np.arange(max(int(at[n - 1]) - 20, 0) if n else 0, min(int(at[n]) + 8, len(h.c["line"])))
        d = np.linalg.norm(h.c["line"][i] - pos, axis=1)
        if d.min() > (self.OFF if self.racer_on else self.ON):
            self.racer_on = False
            return None
        if not self.racer_on:
            h.k, self.racer_on = int(i[d.argmin()]), True
        h.g, h.last, self.route, self.held, self.slow = n, None, None, None, None
        self.raced.add(len(self.times))
        out = h.sticks(t, pos, vel, heading, roll, pitch)
        self.hand, self.pacing, self.want = h.past[0, 0].copy(), float(np.linalg.norm(vel)), vel
        self.note(t)
        return out

    def soon(self):
        """Place and speed at the moment when a command given now begins to work. The commands of the last moments are
        still on their way, and the drone needs time to lean over: both are worked out ahead, with the numbers measured in real flights."""
        if self.ahead is not None and self.ahead[0] == self.t:
            return self.ahead[1]
        d, w, z, h = self.hands.drone, 11.2, .8, .02
        x, v = self.pos.copy(), self.vel.copy()
        a, r = np.array(self.lean_now), np.array(self.lean_rate)      # roll and pitch in degrees, and how fast they change
        yaw, k = math.radians(self.heading), 0
        spare = self.hands.bh[0]
        sent = self.sent
        tilt = self.KNOWN["tilt"] if self.route is not None and self.route.known and self.mode == "go" else self.TILT
        for i in range(round((self.LATE + tilt) / h)):
            at = min(self.t + i * h, self.t + self.LATE) - self.LATE  # the command that the game works with at that moment
            while k + 1 < len(sent) and sent[k + 1][0] <= at:
                k += 1
            aim, push = (sent[k][1], sent[k][2]) if sent else (np.zeros(2), 9.81)
            r += (w * w * (aim - a) - 2 * z * w * r) * h
            a += r * h
            ro, pi = math.radians(a[0]), math.radians(a[1])
            f, q = math.sin(pi), math.cos(pi) * math.sin(ro)
            axis = np.array([f * math.sin(yaw) + q * math.cos(yaw), f * math.cos(yaw) - q * math.sin(yaw), math.cos(pi) * math.cos(ro)])
            along = (v @ axis) * axis
            v += (push * axis - d["drag_along"] * along - d["drag_across"] * (v - along) - (0, 0, 9.81) + spare) * h
            x += v * h
        self.ahead = (self.t, (x, v))
        return x, v

    def like_you(self, t, face):
        """The command that you would give here, or None if this is no situation that you ever flew: then the normal control does it."""
        r, h = self.route, self.hands
        if self.mode != "go" or r is None or r.gate is not self.w.target or r.gate.flat or self.held or self.pacing is None or len(self.sent) < 2:
            return None
        k = r.k
        if np.linalg.norm(r.line[k] - self.pos) > .9 or max(abs(self.lean_now)) > 50:
            return None
        fast, here, s, places = float(self.vel @ r.way[k]), k * .25, 0., []
        limits = [r.limit(min(k + 4 * i, len(r.line) - 1), self.leg_pace()) for i in range(14)]
        now, dt = 0., .1
        for ahead in AHEAD:                                # where will it be, if it follows the way at the planned speed?
            while now < ahead - 1e-6:
                most = min(limits[min(int(s), 13)], self.pacing + self.GAS * now)
                fast += float(np.clip(most - fast, -5. * dt, 3. * dt))
                s += max(fast, .5) * dt
                now += dt
            i = (here + s) / .25
            j = min(int(i), len(r.line) - 2)
            places.append(r.line[j] + (r.line[j + 1] - r.line[j]) * min(i - j, 4.))
        last = np.array([[*self.sent[-1][1], self.sent[-1][2]]])
        nose = np.array([np.clip(wrap(face - self.heading), -60, 60) * .8])
        x = situation(self.vel[None], self.lean_now[:1], self.lean_now[1:], self.lean_rate[None], np.array([self.heading]), (np.array(places) - self.pos)[None], nose, last)
        roll, pitch, push, turn = self.hands_learned(x)[0]
        self.copied += 1
        d = h.drone
        return np.array([np.clip(roll, -42, 42) / d["full_roll"], np.clip(pitch, -42, 42) / d["full_pitch"],
                         np.clip(2 * (push - PUSH[0]) / (PUSH[1] - PUSH[0]) - 1, -1, 1), np.clip(turn / YAW_RATE, -.5, .5)])

    def guard(self, t, speed):
        """Never faster towards something solid than it can still stop."""
        things, v = self.w.things, float(np.linalg.norm(speed))
        if things is None or v < .3:
            return speed
        g = self.w.target
        if g is not None and g.g is not None and np.linalg.norm(self.pos - g.spot) < 1.5:
            return speed                                   # in the opening of a gate
        x = self.soon()[0]
        side = np.eye(3) * .5
        slope = things.price(x + side) - things.price(x - side)
        push = -slope * .12
        push *= min(1., 1.3 / max(float(np.linalg.norm(push)), 1e-6))
        speed = speed + push - min(0., push @ speed / v) * speed / v      # sideways away from what is close, but it does not brake for it
        v = float(np.linalg.norm(speed))
        free = things.free(x, speed / v, 6.0)
        most = math.sqrt(2 * self.STOP * max(free - .6, 0)) + .25
        if most >= v or free >= 5.9:
            self.held = None
            return speed
        self.held = self.held or t
        if t - self.held > 4:                              # it has waited long enough: maybe the eyes are wrong, so go on slowly
            if t - self.held > 7:
                self.held = None
            most = max(most, 1.2)
        self.slowed += 1
        return speed * min(1., most / v)

    def crossing(self, t, pos):
        g = self.w.target
        if g.sure > 1.5:
            return
        x0, x1 = (self.last - g.spot) @ g.face, (pos - g.spot) @ g.face
        if x0 < 0 <= x1 and x1 - x0 < 3:
            at = self.last + (pos - self.last) * (-x0 / (x1 - x0)) - g.spot
            off = float(max(abs(at @ g.right), abs(at @ g.up)))
            if off < g.half + 2.5:
                self.crossed = (g, t, off, len(self.trail) - 1)

    def stuck(self, t, speed):
        still = np.linalg.norm(self.vel) < .35 and np.linalg.norm(speed) > .9 and self.t - self.t0 > 1.5
        self.slow = (self.slow or t) if still else None
        if self.slow and t - self.slow > 1.3:
            self.slow = None
            self.stucks += 1
            self.fault("stuck")
            self.event(t, "something is in the way, going back and over it")
            if self.stucks > 7:
                raise LetGo("I am stuck here, so I let go.")
            self.w.bumps.append((self.pos[0], self.pos[1], self.pos[2] + 1.0 + .7 * self.stucks))
            self.retreat(t, max(0, len(self.trail) - 1 - 10 - 4 * self.stucks))

    # ------------------------------------------------ the three ways to fly

    def go(self, t):
        g, pos = self.w.target, self.pos
        self.look_from = None
        r = self.route
        far = float(np.linalg.norm(g.spot - pos))
        if r is None or r.gate is not g:                # straight there, until the way is worked out
            r = self.route = Route(self.w, pos, self.vel, quick=True)
            self.planned = -9.
        k = r.follow(pos)
        pace = self.leg_pace()
        if g.sure > .35:                                # not sure yet where it is: do not rush at it
            pace = min(pace, max(1.8, (far - 2.0) / (1.0 + g.sure)))
        unsure = g.good < 3 and g.sure > .3 and far < 25
        if unsure:                                      # only a part of it was seen: look at it first
            pace = min(pace, 1.5)
        if g.flat and far < 9:
            pace = min(pace, 4.5 if r.known else 3.0)
        soon, v = self.soon()                           # where it will be when this command arrives
        i = np.arange(k, min(k + (28 if r.known else 16), len(r.line)))
        j = int(i[np.argmin(np.linalg.norm(r.line[i] - soon, axis=1))])
        sure = self.KNOWN if r.known else dict(side=5.0, brake=4.5, gas=self.GAS)
        limit = r.limit(j if r.known else k, pace, sure["side"], sure["brake"])      # as fast as the way allows where the command will work
        off = soon - r.line[j]
        off -= (off @ r.way[j]) * r.way[j]
        self.lean = np.clip(self.lean + self.LEAN * off * self.dt * (np.linalg.norm(off) < .8), -.5, .5) if self.leant is r.gate else np.zeros(3)
        self.leant = r.gate
        if self.pacing is not None:
            limit = min(max(limit, self.pacing - (sure["brake"] + .5) * self.dt), self.pacing + sure["gas"] * self.dt)
        self.pacing = limit
        back = sure.get("pull", self.PULL) * off
        back *= min(1., sure.get("most", self.MOST) / max(np.linalg.norm(back), 1e-6))
        speed = r.way[j] * limit - back - self.lean
        self.bend = r.curve[min(j + 1, len(r.line) - 1)] * float(v @ r.way[j]) ** 2
        look = r.line[min(k + max(26, int(2.4 * limit)), len(r.line) - 1)] - pos   # look where the way leads, but keep the gate in the picture
        face = math.degrees(math.atan2(look[0], look[1]))
        room = (g.spot - pos) @ g.face
        d = g.spot - pos
        if g.flat:                                      # nothing to see straight below: keep facing its far edge
            if np.linalg.norm(d[:2]) < 3:
                face = math.degrees(g.g[3])
        elif room > 1.2 and self.w.green_at > t - 1.0:
            to_gate = math.degrees(math.atan2(d[0], d[1]))
            face = to_gate + float(np.clip(wrap(face - to_gate), -30, 30)) * (not unsure)
        elif room <= 1.2:
            face = math.degrees(g.g[3])
        return speed, face

    def plan(self, t):
        """Works out the way to the gate again when something has changed. Called after every look."""
        g, r = self.w.target, self.route
        if self.mode != "go" or g is None or self.crossed or self.t0 is None:
            return
        pos, far = self.pos, float(np.linalg.norm(g.spot - self.pos))
        if r is not None and r.known and r.gate is g and np.linalg.norm(r.spot - g.spot) < .1 + .012 * far and np.linalg.norm(r.line[r.k] - pos) < 1.:
            return                                     # a line that was flown before needs no new plan
        if r is None or r.gate is not g or t > self.next_plan and (
                self.planned < 0 or np.linalg.norm(r.spot - g.spot) > .06 + .012 * far or abs(r.head - g.g[3]) > .05 or
                np.linalg.norm(r.line[min(r.k, len(r.line) - 1)] - pos) > .8 or t - self.planned > .6 and far > 7):
            new = Route(self.w, pos, self.vel)
            new.follow(self.pos)
            if self.w.target is g:
                self.route = new
            self.planned, self.next_plan = t, t + (.12 if far < 7 else .3)

    def look(self, t, dt):
        """No green gate known, or the last one is not confirmed yet."""
        w, pos = self.w, self.pos
        if w.target is not None and not self.crossed:
            self.mode = "go"
            return self.go(t)
        out = (self.crossed[0] if self.crossed else w.done[-1] if w.done else None)
        if self.look_from is None:
            ahead = out.face if out is not None else np.array([math.sin(math.radians(self.heading)), math.cos(math.radians(self.heading)), 0])
            fast = float(np.linalg.norm(self.vel[:2]))
            if out is not None and not out.flat and fast > 1.5 and self.vel @ out.face > .5 * fast:
                ahead = self.vel * [1, 1, 0] / fast        # glide on the way it is going
            base = out.spot if out is not None else pos
            self.look_from = dict(at=t, spot=base + ahead * (2.8 if out is not None else 0.), ahead=ahead, way=None, turn=0., heading=self.heading, side=1.)
        L = self.look_from
        if out is not None and not out.flat and t - L["at"] < self.COAST and L["way"] is None and self.vel @ L["ahead"] > 1:
            L["spot"] = pos + L["ahead"] * 1.5             # just through a gate: glide on, the next one shows up in a moment
            self.pacing = float(self.vel @ L["ahead"])
            return L["ahead"] * min(self.pacing, self.pace), L["heading"]
        if not self.crossed and t - L["at"] > .25 and t - L.get("planned", -9) > .5:      # is there a guide line to follow?
            L["planned"] = t
            L["way"] = self.along_line(L["ahead"])
        if L["way"] is not None and not self.crossed:
            way = L["way"]
            k = int(np.argmin(np.linalg.norm(way[:, :2] - pos[:2], axis=1)))
            left = (len(way) - 1 - k) * .25
            aim = way[min(k + 7, len(way) - 1)]
            to = aim - pos
            face = way[min(k + 20, len(way) - 1)] - pos
            L["spot"] = pos.copy()
            if left > 1.5:
                L["heading"], L["turn"] = math.degrees(math.atan2(face[0], face[1])), 0.
                return to / max(np.linalg.norm(to), 1e-6) * min(3.0, self.pace, .6 * left + .3), L["heading"]
        speed = (L["spot"] - pos) * 1.3
        n = np.linalg.norm(speed)
        speed *= min(1, 2.5 / max(n, 1e-6))
        if t - L["at"] > (.5 if not self.crossed else .9):
            v, u = None, None
            if L["turn"] == 0 and self.w.pink:              # first towards the side where other gates are
                a = wrap(self.w.pink[0] - self.heading)
                L["side"] = 1. if a > 0 else -1.
            step = 75 * dt * L["side"]
            if abs(wrap(L["heading"] - self.heading)) < 40:
                L["heading"] += step
                L["turn"] += abs(step)
        if L["turn"] > 400:
            self.climbs += 1
            L["turn"] = 1.
            L["spot"] = L["spot"] + (0, 0, 1.8)
            self.event(t, "no green checkpoint in sight, looking from higher up")
            if self.climbs > 3:
                raise LetGo("I cannot find the next green checkpoint, so I let go.")
        return speed, L["heading"]

    def along_line(self, ahead, reach=16.0):
        """The part of the guide line that leads on from here."""
        pos, m = self.pos, self.w.line
        p, q = m.points(pos[:2] - reach, pos[:2] + reach)
        if len(p) < 8:
            return None
        d = np.linalg.norm(p - pos[:2], axis=1)
        front = (p - pos[:2]) @ ahead[:2]
        ok = (front > .35 * d) & (d < reach) & ~m.behind(p, pos)
        if self.w.done and self.w.done[-1].g is not None and not self.w.done[-1].flat:      # and nothing of the line that led to the last checkpoint
            g = self.w.done[-1]
            e = p - g.spot[:2]
            ok &= (e @ g.face[:2] > -.3) | (np.linalg.norm(e, axis=1) > 14)
        if ok.sum() < 6 or d[ok].min() > 4:
            return None
        goal = p[ok][np.argmax(d[ok])]
        way, on = find_way(m, pos + ahead * .5, goal, 5.)
        if on.mean() < .6:
            return None
        flat = smooth(even(np.vstack([pos[:2], way]), .25), .8)
        z = self.w.ground(np.c_[flat, np.zeros(len(flat))]) + 1.7
        for e, n, up in self.w.bumps:
            z = np.maximum(z, up - .25 * np.maximum(np.linalg.norm(flat - (e, n), axis=1) - 2.5, 0))
        far = np.arange(len(flat)) * .25
        s = np.exp(-far / 2.5)
        z = z * (1 - s) + pos[2] * s
        if self.w.rise is not None:                        # stairs or a hill: stay above the line of sight to its top
            z = np.maximum(z, pos[2] + far * math.tan(self.w.rise) + np.minimum(.25 * far, 1.2))
        return np.c_[flat, z]

    def back(self, t):
        way, pos = self.backway, self.pos
        i = np.arange(self.back_k, min(self.back_k + 12, len(way)))
        self.back_k = int(i[np.argmin(np.linalg.norm(way[i] - pos, axis=1))])
        aim = way[min(self.back_k + 4, len(way) - 1)]
        rest = np.linalg.norm(way[-1] - pos)
        g = self.w.target
        d = (g.spot - pos) if g is not None else None
        face = self.heading if d is None else math.degrees(g.g[3]) if np.linalg.norm(d[:2]) < 3.5 else math.degrees(math.atan2(d[0], d[1]))
        if d is not None and (pos - g.spot) @ g.face > 0:
            face = math.degrees(g.g[3])                  # still behind it: face the way it is flown through
        if rest < .6 or t - self.back_since > 20:
            self.mode, self.route, self.look_from = "go" if g is not None else "look", None, None
            del self.trail[self.goal_i + 1:]
        to = aim - pos
        return to / max(np.linalg.norm(to), 1e-6) * min(2.6, .4 + 1.0 * rest), face
