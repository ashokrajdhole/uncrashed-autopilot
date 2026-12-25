"""
avoid.py - obstacle avoidance from the camera picture alone.

1. Depth     a neural network (Depth Anything V2 Small) says how near each pixel is.
2. Points    the known height above ground turns "how near" into metres.
3. ObstacleMap  things at the drone's own height go into a map seen from above.
4. A*        finds the shortest safe path through that map to the goal.

None of this uses anything from inside the simulator, so it carries over to a
real drone with a camera.
"""

import hashlib
import heapq
import math
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/"
             "v2.0.0/depth_anything_v2_vits_dynamic.onnx")
MODEL_SHA = "46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f"
W, H = 518, 294                    # picture size for the network

REACH = 12.0                       # ignore anything further than this (m)
BAND = 0.8                         # obstacle = within this height of the drone (m)
CELL = 0.5                         # size of one map square (m)
HALF = 100                         # the map covers HALF squares each way: 50 m
RADIUS = 0.9                       # keep at least this far from obstacles (m)

# on-screen items that are not part of the world (x0, y0, x1, y1 at 1456x819)
HUD = [(0, 632, 150, 819), (45, 480, 163, 596), (585, 676, 871, 810), (1312, 682, 1428, 786)]


class Depth:
    """Picture in, nearness out (big = near, 0 = sky). The scale is arbitrary."""

    def __init__(self, folder):
        import onnxruntime as ort
        path = Path(folder) / "depth_model.onnx"
        if not path.exists():
            print("Downloading the depth model (99 MB, only once)...")
            part = path.with_suffix(".part")
            subprocess.run(["curl", "-fL", "--progress-bar", "-o", str(part), MODEL_URL], check=True)
            if hashlib.sha256(part.read_bytes()).hexdigest() != MODEL_SHA:
                part.unlink()
                raise RuntimeError("The model download is damaged. Try again.")
            part.rename(path)
        blank = np.zeros((819, 1456, 3), np.uint8)
        best = None
        for name in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
            if name not in ort.get_available_providers():
                continue
            try:
                opt = ort.SessionOptions()
                opt.log_severity_level = 3
                for dim, n in (("batch_size", 1), ("height", H), ("width", W)):
                    opt.add_free_dimension_override_by_name(dim, n)
                self.net = ort.InferenceSession(str(path), opt, providers=[name])
                self(blank)
                t = time.monotonic()
                self(blank)
                self(blank)
                took = (time.monotonic() - t) / 2
            except Exception as e:      # Core ML cannot run every network
                print(f"  {name}: not usable ({type(e).__name__})")
                continue
            if best is None or took < best[0]:
                best = (took, name, self.net)
        self.seconds, name, self.net = best
        print(f"Depth model: {self.seconds * 1000:.0f} ms per picture ({name[:-17]})")

    def __call__(self, frame):
        x = cv2.cvtColor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (x.astype(np.float32) / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        return np.squeeze(self.net.run(None, {self.net.get_inputs()[0].name: x})[0])


class Points:
    """Turns nearness into points in metres: ahead, right and up from the drone."""
    STEP = 3                       # use every 3rd pixel, plenty for a map

    def __init__(self, fov, tilt):
        """fov: camera's horizontal field of view, tilt: camera's upward tilt, in degrees."""
        f = W / 2 / math.tan(math.radians(fov) / 2)
        u, v = np.meshgrid(np.arange(0, W, self.STEP), np.arange(0, H, self.STEP))
        self.x, self.y = (u - W / 2) / f, (v - H / 2) / f
        self.tilt = math.radians(tilt)
        keep = np.ones((H, W), bool)
        for x0, y0, x1, y1 in HUD:
            keep[int(y0 * H / 819):int(y1 * H / 819) + 1, int(x0 * W / 1456):int(x1 * W / 1456) + 1] = False
        self.keep = keep[::self.STEP, ::self.STEP]
        self.scale = None

    def __call__(self, near, nose_up, roll_right, height):
        near = near[::self.STEP, ::self.STEP]
        r, e = math.radians(roll_right), self.tilt + math.radians(nose_up)
        right = self.x * math.cos(r) - self.y * math.sin(r)
        down = self.x * math.sin(r) + self.y * math.cos(r)
        ahead = math.cos(e) + down * math.sin(e)
        up = math.sin(e) - down * math.cos(e)
        # Scale: the ground is `height` below us, so its true distance is known.
        # Obstacles only make a pixel nearer than the ground, so take a low percentile.
        g = self.keep & (up < -0.2)
        if g.sum() < 200:
            return None
        scale = float(np.percentile(near[g] * height / -up[g], 30))
        if scale <= 0:
            return None
        self.scale = scale if self.scale is None else self.scale * (scale / self.scale) ** 0.5
        z = self.scale / np.maximum(near, 1e-3 * self.scale)
        ok = self.keep & (ahead > 0.05)
        return ahead[ok] * z[ok], right[ok] * z[ok], up[ok] * z[ok]


class ObstacleMap:
    """What is at the drone's height, seen from above. Row = north, column = east."""

    def __init__(self):
        self.score = np.zeros((2 * HALF + 1, 2 * HALF + 1), np.float32)

    def clear(self):
        self.score[:] = 0

    @staticmethod
    def cell(east, north):
        return (np.round(np.asarray(north) / CELL).astype(int) + HALF,
                np.round(np.asarray(east) / CELL).astype(int) + HALF)

    def _add(self, east, north, amount):
        r, c = self.cell(east, north)
        ok = (r >= 0) & (c >= 0) & (r <= 2 * HALF) & (c <= 2 * HALF)
        hit = np.zeros_like(self.score, bool)
        hit[r[ok], c[ok]] = True
        self.score[hit] += amount

    def add(self, points, pos, heading):
        """Marks obstacles, and wipes squares the camera can see straight through."""
        ahead, right, up = points
        dist, az = np.hypot(ahead, right), np.degrees(np.arctan2(right, ahead))
        level = np.abs(up) < BAND
        looked = np.abs(up) < 0.35 * dist + BAND       # rays that pass near our height
        bins = np.round(az / 2.5).astype(int)
        h = math.radians(heading)
        east, north, free_e, free_n = [], [], [], []
        for b in np.unique(bins[looked]):
            a = h + math.radians(b * 2.5)
            d = np.sort(dist[(bins == b) & level & (dist > 0.4) & (dist < REACH)])
            end = REACH
            if len(d) >= 3:
                end = d[len(d) // 20 + 1]
                east.append(pos[0] + end * math.sin(a))
                north.append(pos[1] + end * math.cos(a))
            steps = np.arange(0.5, end - 0.8, 0.4)
            free_e.append(pos[0] + steps * math.sin(a))
            free_n.append(pos[1] + steps * math.cos(a))
        if free_e:
            self._add(np.concatenate(free_e), np.concatenate(free_n), -0.4)
        if east:
            self._add(np.array(east), np.array(north), 1.0)
        np.clip(self.score, -1, 4, out=self.score)

    def solid(self):
        return self.score >= 1.5                       # seen at least twice

    def clear_ahead(self, pos, bearing, reach=REACH):
        """Metres of free space from pos in this direction."""
        d = np.arange(0.5, reach, CELL / 2)
        a, solid = math.radians(bearing), self.solid()
        r, c = self.cell(pos[0] + d * math.sin(a), pos[1] + d * math.cos(a))
        ok = (r > 0) & (c > 0) & (r < 2 * HALF) & (c < 2 * HALF)
        hit = np.zeros(len(d), bool)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                hit[ok] |= solid[r[ok] + i, c[ok] + j]
        return float(d[np.argmax(hit)]) if hit.any() else reach

    def path(self, pos, goal):
        """A* from pos to goal. Returns the furthest point we can fly straight to, or None."""
        gap = cv2.distanceTransform((~self.solid()).astype(np.uint8), cv2.DIST_L2, 5) * CELL
        start = tuple(int(v) for v in self.cell(pos[0], pos[1]))
        goal_cell = tuple(int(np.clip(v, 0, 2 * HALF)) for v in self.cell(goal[0], goal[1]))
        blocked = gap < RADIUS
        r, c = np.ogrid[:2 * HALF + 1, :2 * HALF + 1]
        blocked &= (r - start[0]) ** 2 + (c - start[1]) ** 2 > 4      # let us leave a tight spot
        blocked |= gap == 0
        if blocked[goal_cell]:                         # goal inside an obstacle: get close to it
            free = np.argwhere(~blocked)
            d = np.hypot(free[:, 0] - goal_cell[0], free[:, 1] - goal_cell[1])
            goal_cell = tuple(int(v) for v in free[np.argmin(d)])
        price = 1 + 3 * np.clip((RADIUS + 1.2 - gap) / 1.2, 0, 1)     # prefer wide gaps
        far = lambda n: math.hypot(n[0] - goal_cell[0], n[1] - goal_cell[1])
        cost, came, heap = {start: 0.0}, {}, [(far(start), start)]
        done = set()
        while heap:
            _, n = heapq.heappop(heap)
            if n == goal_cell:
                break
            if n in done:
                continue
            done.add(n)
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                m = (n[0] + dr, n[1] + dc)
                if not (0 <= m[0] <= 2 * HALF and 0 <= m[1] <= 2 * HALF) or blocked[m]:
                    continue
                new = cost[n] + math.hypot(dr, dc) * float(price[m])
                if new < cost.get(m, 1e9):
                    cost[m], came[m] = new, n
                    heapq.heappush(heap, (new + far(m), m))
        else:
            return None
        cells = [goal_cell]
        while cells[-1] in came:
            cells.append(came[cells[-1]])
        cells.reverse()
        aim = cells[min(1, len(cells) - 1)]
        for n in cells[1:]:                            # cut corners where it is safe
            k = max(abs(n[0] - start[0]), abs(n[1] - start[1])) * 2 + 1
            rr = np.round(np.linspace(start[0], n[0], k)).astype(int)
            cc = np.round(np.linspace(start[1], n[1], k)).astype(int)
            if blocked[rr, cc].any() or math.hypot(n[0] - start[0], n[1] - start[1]) * CELL > 6:
                break
            aim = n
        if aim == goal_cell and np.hypot(*(np.array(goal_cell) - self.cell(goal[0], goal[1]))) < 1:
            return np.array(goal[:2], float)
        return np.array([(aim[1] - HALF) * CELL, (aim[0] - HALF) * CELL])


class Avoider:
    """Ties the four steps together. look() handles one picture."""

    def __init__(self, fov, tilt, depth=None):
        self.depth, self.points, self.map = depth, Points(fov, tilt), ObstacleMap()
        self.lock = threading.Lock()
        self.looked_at = None      # time of the last picture that went into the map
        self.height = None

    def look(self, near, state, nose_up, roll_right):
        height = state.pos[2] + 0.1
        if height < 1.2:
            return
        pts = self.points(near, nose_up, roll_right, height)
        if pts is None:
            return
        with self.lock:
            if self.height is not None and abs(height - self.height) > 1.0:
                self.map.clear()                       # new height, other obstacles
                self.height = None
            self.height = self.height or height
            self.map.add(pts, state.pos, state.heading)
            self.looked_at = state.t

    def way(self, pos, goal):
        """(point to fly to, free metres in that direction), or None if there is no way."""
        with self.lock:
            aim = self.map.path(pos, goal)
            if aim is None:
                return None
            bearing = math.degrees(math.atan2(aim[0] - pos[0], aim[1] - pos[1]))
            return aim, self.map.clear_ahead(pos, bearing)

    def run(self, screen, track, tilt_of, stop):
        """Background thread: always work on the newest picture."""
        last = 0
        while not stop.is_set():
            last, frame, t = screen.next(last, 0.5)
            state = track.at(t) if frame is not None else None
            if state is not None:
                self.look(self.depth(frame), state, *tilt_of(state))
