"""
screen.py - the eyes: grabs pictures of the Uncrashed window and reads the
position panel (Ctrl+Shift+I) in the bottom-left corner.

What the panel shows, worked out from real screenshots:
    Angle X, Y   pitch and roll in degrees, 180 = level (checked against real stick moves)
    Angle Z      compass heading in degrees
    Pos X, Y, Z  centimetres to the east, south and up - last three digits only
Because only three digits are shown, a position jumps from +999 back to +000.
Track (below) follows those jumps and gives a normal position in metres.
"""

import base64
import math
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH, HEIGHT = 1456, 819          # size of a full-screen 16:9 picture; other shapes keep the height
TITLE_BAR = 28                     # height of a Mac window's title bar
BUNDLE_ID = "Luminite.Uncrashed"

# ---------------------------------------------------------------- reading digits

_GLYPHS = (
    "c-rk-U1%It6rPz)HoI-IU8Suc+6J{%5KKx6Rz$Pf;De$G{-98BBWh7l6Tyn$Pij%SFJ%LwAbr>(iuk+5p9k&3MnNBH=%)HyH"
    "&*<q)Nb?N>}K~m_s-lqbM8GSRnS)3IS<Lq$L{RRx%YnOJLlZ7tn<{?>>WS&k_lhWxGi>S@CxSH0)*|dkF$LMZ<jDz1b9K=Y#"
    ";>3IM8_aBmQqPgs=2JnAd)}%RQfS|0ns^LimV#KE@CD_qqeTB!7?p{>}jBA4~Ittb4Fu!H#>@R6i8lP>XxEB#u_OM^g%qyJt"
    "0VlyZ-z72c-s4)<tQ;R)rJ<?y+46rUyhGo$cU_pFZivqcRz_y5UY7V>dK#>=Y8X)pw5Xwf|#mJ?$*z_b3>`2=90C6MwTpj}O"
    "X;KA6NR;&yj*S#VB!|V_7cPu>rv%&oDw)6`Ln}-W5FY!T$w^lv)dwu=3RXF^$xv=efbGvV{B8x0!n^4r*vw*=Dl^KR_Gs6O3"
    "t3`(4*Hy7F;_Si0OB?&=@cLsY{<a7*I({r;VYn@W66S{pkMRF89$91|yY~I@gD<BI_yxhAO9L8wzfY`7Ffm9f-7*XCBCc}+n"
    "Zwvb2=C=U{f)9NfH+V~TTU73E|D&b`m&Lw!QC{aP-Gc}cc>KsmDGBrF3Ug%b}4lU_2JbA4jkC8K0kmsRnv`OLEA(=&h_Le1R"
    "nyj7s|>}{4&fON|Ei%n{eFB*OWMIn6Pl>Q4{YqRIC@vtHx{)b`3*)W>+-r?AxUbO7rlPSj0&Wd#0kM*u(Sou!(cI-84PfM!0"
    "~F6MKETXAeP-DO-Y$KMQzdks0gmz7NK~c*=ld9&^{Ub#0gYNmYZ3;|?|3eljS-vu2nM*Ae_*^7y}`Nq5ITw+oP&5|T=ikb>G"
    "}J;8=NpHdW40`;G^TrRguF(pE*BwjKz^5ytHK`h4+Q1<Ywr)Tr?43??XBO%;p<Mjd0cZ_{(;drf+xXuEBBW|#_RF{#USU|EW"
    "=7WL4i*D;doh`6cz;Ubl`uaN6NY4U#9z#B#Rq?$aT)#_&;}W=^l$>t~=!k^BR9Z?}C=^L<^N8o^&~5jJ=Ko<mA|vZ1w7$NCu"
    "9t<>U-U8YGU?Aum#uyzx1&4ay~sjb;I5mk2%aM7Dv#qaLT$7Y_y~^Mglbty;8_B%;&_r!MXro(Vz^6Hzalu7f)69O%N<Lt2<"
    "}qD41#lL6v5YV{fXcOuH;R;MKGL+cZfJ-;(0-E2JU!tXW;D~?-}@zSD)8$o}Wx3IBy<(<0|AwIlpb+-igs+SnU@GJWt>w1fC"
    "^u>UYC~gU$c{J04kNK4td>mezEYw2Y?1Fua$*vjjdw;CTXfvysL<zNKLmpoTqH6)g@3U5@Eg8?QZxh&DqkETk?Yg2G7)*Zq@"
    "M9b(5{vy5)~aq+Of5p8q!ogR>-KI|rj>qla^YFZ6uag%jrRnJp4ekiWH(iHj^DBX_f^M1l1DZ;T-Z90ipb^apmxOv<w>iVak"
    "Fj4n250yqn&fjU6p6r)pqe(bD7yR)L`)9q^|F!d)KfOAq*Z*DAt5-<=>s7lD{jc(Fm|q9|-$gykii>X?Lz2*2a=Y(}m@l%hU"
    "EYJS-?LRrKEx}itcX`pS?$kU1HTcM;W46U*(K25cWgxp3G7qjW>%nkB0Qd|TX;2j%tA}vNEukr%REu0nB?9}oAu$Ht*$2;yN"
    "s&zX7LEH8p5Fw#1Ub&I%Yae*eQ#sKX-!g<z_XTHk4ttJTBvesB=#tje-K;^SEkfqyWLim6wx7UAm4mLIONsYN%fwfX7rB5aO"
    "0PYk`fHvgCQK0GF3E-T@ugCBs1$3IIOtjkJH86WRd$Y}q4v1x{ozjS9mOD&MA!E{G|AEb9`2|7FfoOQQv#8dB-m@J#N(i18w"
    "`tSkD$cC&@&*Ngu$zChrCkiPITY5hbUzKGY`ZG!F-cxzJd_k@L4ss`~i18e8TiFR%Wp_2RYo@GE=W{gDovm)qWQK^d%?FGCD"
    "ZxcoP1jCc96p<ti;W1SNw}HRc8^=<GUZN#X!l#IXcd4}q1*gIsQTv?4rvlcdZX=wTA`+S`F-0n1V=|2J8C;+=B7%$T^tN&D_"
    "_xUZpU3h2KR4j}f8u!mH(dYe#F~j3--_CN)7$?)uh%yQJ;rKimtT-_KW#2jM_V36NwgJ6=taqd+CFd!&xfxw0Ev7Op-@?NNN"
    "Vw@&A-1PJsxr9uRr~qQHBZX19js4i&1<h>>Mr|S#tpCv6%hkP`zTGo@Tw3UQ^aMx<B+@M%WK!>CZB_Q%8NQAFyj2yk{|e+V="
    ">O%e;3`SJ#;X&S|P(G6Pw4P)>j;IBjQS0yUv+b9>Tq3R)YXH&p*=68qogi2ZWI`2IRA6y7e^qaNCB74R`L;>Fzk|93{T7nyH"
    "s_l|%5fC=9w=FcZOd@)Wlj$eip*|EOakC~h7DmagcY2NVme-3I2wwbYFRZV;q{Pnm_TNtvS(hB26i{hCo2uJ}x6u`n;p>%u}"
    "5MR3rPrZN#+SPJ~k~{ePdXU!yRceR_VFKcDb^pBpchra!VFN<$sZ79p%4@&8XvInzF80x~Bi>+65{0A*B#bako=Sqt>nVoES"
    "6>YoIlwki$19p@+3D#N<3%+%=ZQpXibxYjiCv(k1d5f>)MIUlnPNQt-XU!MtM?_3;_p!|rEz=|Eohp{QQ*y2v0U)@JJBwm$j"
    "-59l|?M-^!bhdaKbfC5d8m%jJ5^JeAD`D;hTA#k<;hh`i6sO93zV?vdGSuJ#oUbVWKp&^9<u#a-L<Pp^5B_+n;Ar<qi"
)
_CELL_W, _CELL_H, _ZOOM = 12, 16, 4
_RIGHT, _BASE = 10, 13             # where a glyph's right edge and baseline sit in its cell
_DIGIT, _DOT = 8.32, 4.21          # letter widths in pixels
_EDGE = 136.4                      # right edge of all numbers
_ROWS = [657.0, 674.25, 691.75, 715.25, 732.75, 750.25, 773.5, 791.0, 808.5]   # baselines
MIN_MATCH = 0.70                   # below this a digit counts as unreadable


def _load_glyphs():
    raw = np.frombuffer(zlib.decompress(base64.b85decode("".join(_GLYPHS))), np.uint8)
    raw = np.stack([raw >> 4, raw & 15], -1).reshape(12, _CELL_H * _ZOOM, _CELL_W * _ZOOM)
    return raw.astype(np.float32) * 17


class Panel:
    """Reads the nine numbers. find() locates the panel once, read() is then very fast."""

    def __init__(self):
        big = _load_glyphs()
        self.bank = {}             # sub-pixel shift (quarter pixels) -> 12 normalised pictures
        for sx in range(4):
            for sy in range(4):
                m = np.float32([[1, 0, sx], [0, 1, sy]])
                g = [cv2.resize(cv2.warpAffine(b, m, (b.shape[1], b.shape[0])), (_CELL_W, _CELL_H),
                                interpolation=cv2.INTER_AREA)[2:15, 1:11] for b in big]
                self.bank[sx, sy] = np.array([self._norm(x.ravel()) for x in g])
        self.dx = self.dy = 0.0
        self.size, self.turn = (1.0, 1.0), 0             # the game draws the panel a little smaller or bigger when the window has another size
        self.found = False
        self._plan()

    @staticmethod
    def _norm(v):
        v = v - v.mean()
        n = np.sqrt((v * v).sum())
        return v / n if n > 1e-6 else v

    def _plan(self):
        """Where each character is, for the current offset."""
        self.cells = []
        for row, base in enumerate(_ROWS):
            edge, chars = _EDGE + self.dx, []
            for k in range(4 if row < 3 else 3):
                chars.append((edge, k))
                edge -= _DIGIT + (_DOT if row < 3 and k == 0 else 0)
            chars.append((edge, "sign"))
            for x, kind in chars:
                fx, fy = x - _RIGHT, base + self.dy - _BASE
                ix, iy = math.floor(fx + 0.125), math.floor(fy + 0.125)
                sx, sy = int((fx - ix) * 4 + 0.5) % 4, int((fy - iy) * 4 + 0.5) % 4
                self.cells.append((row, kind, ix, iy, self.bank[sx, sy]))

    def _scores(self, gray):
        """Returns (9 numbers, worst match). A number is None if it cannot be read."""
        value, worst = [0.0] * 9, 1.0
        for row, kind, x, y, bank in self.cells:
            if x < 0 or y < 0:
                return None, 0.0
            patch = gray[y + 2:y + 15, x + 1:x + 11]
            if patch.shape != (13, 10):
                return None, 0.0
            if kind == "sign":
                patch = np.where(np.arange(10) < 9, patch, 0)
            s = bank @ self._norm(patch.astype(np.float32).ravel())
            if kind == "sign":
                worst = min(worst, float(max(s[10], s[11])))
                if s[11] > s[10]:
                    value[row] = -value[row]
            else:
                d = int(np.argmax(s[:10]))
                worst = min(worst, float(s[d]))
                value[row] += d * 10 ** kind
        for r in range(3):
            value[r] /= 10
        return value, worst

    def find(self, gray):
        best = (0.0, 0.0, 0.0)
        for dy in np.arange(-3, 3.01, 0.5):
            for dx in np.arange(-3, 3.01, 0.5):
                self.dx, self.dy = float(dx), float(dy)
                self._plan()
                best = max(best, (self._scores(gray)[1], self.dx, self.dy))
        self.match, self.dx, self.dy = best
        self._plan()
        self.found = self.match >= MIN_MATCH
        return self.found

    SIZES = (1.0, .97, .985, 1.015, .955, 1.03, .94, 1.045, .925, 1.06, .91, 1.08, .895, 1.1, .88, .86, 1.13)

    def corner(self, frame):
        """The bottom left corner of the picture in grey, with the panel in its usual size."""
        if self.size == (1.0, 1.0):
            gray = cv2.cvtColor(frame[600:HEIGHT, 0:160], cv2.COLOR_BGR2GRAY)
        else:
            w, h = 160 * self.size[0], 219 * self.size[1]
            part = cv2.cvtColor(frame[HEIGHT - math.ceil(h) - 1:HEIGHT, 0:math.ceil(w) + 1], cv2.COLOR_BGR2GRAY)
            m = np.float32([[self.size[0], 0, .5 * self.size[0] - .5], [0, self.size[1], part.shape[0] - h + .5 * self.size[1] - .5]])
            gray = cv2.warpAffine(part, m, (160, 219), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return cv2.copyMakeBorder(gray, 600, 8, 0, 0, cv2.BORDER_CONSTANT)

    def search(self, frame):
        """Tries one more size with every picture. If one nearly fits, it is worked out exactly."""
        def fit(size):
            self.size = size
            self.find(self.corner(frame))
            return self.match, size, self.dx, self.dy
        one = self.SIZES[self.turn % len(self.SIZES)]
        self.turn += 1
        best = max(fit(z) for z in {(1.0, 1.0), (one, one)})
        if .52 < best[0] < .82:                        # width and height can differ a little: the window's picture is squeezed
            for step in (.012, .006, .003):
                for _ in range(2):
                    x, y = best[1]
                    best = max(best, *(fit(z) for z in ((x + step, y), (x - step, y), (x, y + step), (x, y - step))))
        self.match, self.size, self.dx, self.dy = best
        self.found = self.match >= MIN_MATCH
        if not self.found:
            self.size, self.dx, self.dy = (1.0, 1.0), 0.0, 0.0
        self._plan()

    def read(self, frame):
        """frame is a BGR picture, 819 high. Returns 9 numbers, or None if unreadable."""
        if not self.found:
            self.search(frame)
            if not self.found:
                return None
        value, self.match = self._scores(self.corner(frame))
        return value if self.match >= MIN_MATCH else None


# ---------------------------------------------------------------- position and speed

@dataclass
class State:
    t: float            # seconds
    pos: np.ndarray     # east, north, up in metres from where the script started
    vel: np.ndarray     # the same in metres per second
    heading: float      # degrees, 0 = north, 90 = east
    roll: float         # degrees from level (sign as the game shows it)
    pitch: float


class GameClock:
    """The time inside the game. Uncrashed never moves its world on by more than 1/30 s per picture. When the Mac is busy,
    it draws fewer than 30 pictures a second, and every picture is then exactly one such step, however long it took.
    (Checked with the km/h that the game shows itself: 1/30 s per picture gives the same number.)
    A picture that was missed shows as a double or triple step."""
    STEP = 1 / 30

    def __init__(self):
        self.now, self.last, self.shown, self.wall = 0.0, None, None, None
        self.gap = 0.02                                # seconds the game needs for a picture
        self.recent = deque(maxlen=14)                 # (seconds on the wall, pictures of the game)
        self.ahead = 0.0                               # how far this clock is before the wall clock, while the game is fast

    def tick(self, numbers, t, state=None):
        """True if this is a new picture of the game and not the old one again. state: what the Track knows."""
        key = (*numbers[:3], *numbers[6:9])
        if self.last is None:
            self.last = self.wall = t
            self.shown = key
            return True
        gap = t - self.last
        if key == self.shown:
            if gap < 0.3:
                return False
            self.now += min(t - self.wall, self.STEP)  # hanging dead still at the start
            self.wall = t
            return True
        base = busy = min(gap, self.STEP)
        if len(self.recent) > 4:                       # a picture that took longer than 1/30 s still counts only 1/30 s
            count = sum(r[1] for r in self.recent)
            base, busy = sum(min(r[0], r[1] * self.STEP) for r in self.recent) / count, sum(r[0] for r in self.recent) / count
        busy = busy > .985 * self.STEP and base > .93 * self.STEP
        if busy:
            base = self.STEP
        ratio = None
        if state is not None:
            v = state.vel
            speed = float(v @ v)
            if speed > 1.0:                            # how many pictures does this movement stand for?
                move = np.array([key[3] - self.shown[3], self.shown[4] - key[4], key[5] - self.shown[5]]) / 100
                guess = v * base * max(1, round(gap / max(self.gap, .008)))
                move = move + 10 * np.round((guess - move) / 10)
                ratio = float(move @ v) / (speed * base)
        n = 1 if ratio is None else int(np.clip(round(ratio), 1, max(2, gap / .008)))
        if busy:
            step = n * self.STEP
            self.ahead = 0.0
        else:                                          # the game keeps up: the wall clock is right, but every single reading of it trembles
            step = min(gap, 3 * base) if ratio is None else base * float(np.clip(ratio, .5, max(1.5, 1.5 * gap / base)))
            step = max(step - .15 * self.ahead, .3 * step)
            self.ahead += step - min(gap, n * self.STEP)
            self.ahead = float(np.clip(self.ahead, -.1, .1))
        if gap < .5:
            self.recent.append((gap, n))
            self.gap = .9 * self.gap + .1 * gap / n
        self.now += step
        self.shown, self.last, self.wall = key, t, t
        return True


class Track:
    """Turns panel numbers into a smooth position and speed. Between two pictures it knows from the lean of the
    drone how its speed must change, so it does not have to believe every small jump of the numbers."""
    A = 0.6                                            # how strongly a new reading corrects the position
    B = (0.09, 0.09, 0.14)                             # and the speed: east, north, up (what the throttle does is not foreseen)
    DRAG = 0.62

    def __init__(self):
        self.state = None
        self.history = deque(maxlen=400)
        self.bad_since = None
        self.jumps = 0

    def push(self, s):
        """How the lean changes the speed, m/s2."""
        ro, pi, h = math.radians(s.roll), math.radians(s.pitch), math.radians(s.heading)
        f, q, up = math.sin(pi), math.cos(pi) * math.sin(ro), math.cos(pi) * math.cos(ro)
        if up < .5:
            return np.zeros(3)
        a = np.array([f * math.sin(h) + q * math.cos(h), f * math.cos(h) - q * math.sin(h), 0.]) / up * 9.81
        return a - self.DRAG * s.vel * (1, 1, 0)

    def update(self, numbers, t):
        """Returns the new State, or None if this picture gave no usable reading."""
        if numbers is None:
            self.bad_since = self.bad_since or t
            return None
        ax, ay, az, _, _, _, px, py, pz = numbers
        shown = np.array([px, -py, pz])            # east, north, up in cm, last 3 digits
        if self.state is None:
            self.raw = shown
            self.exact = np.zeros(3)
            self.state = State(t, np.zeros(3), np.zeros(3), az % 360, wrap(ay - 180), wrap(ax - 180))
        else:
            s, dt = self.state, max(t - self.state.t, 1e-3)
            pull = self.push(s) if self.moving else np.zeros(3)
            guess = s.pos + s.vel * dt + .5 * pull * dt * dt
            # of all positions that show these digits, take the one nearest the guess
            seen = (shown - self.raw) / 100
            seen = seen + 10 * np.round((guess - seen) / 10)
            err = seen - guess
            if np.abs(err).max() > 1.5 + 12 * dt:   # impossible jump: misread or respawn
                self.jumps += 1
                self.bad_since = self.bad_since or t
                return None
            self.moving = self.moving or np.linalg.norm(seen) > .05
            self.exact = seen                      # not smoothed, for later analysis
            wild = np.linalg.norm(err) > .35       # a bump, or something it cannot know: believe the numbers
            b = .3 if wild else np.array(self.B)
            self.state = State(t, guess + self.A * err, s.vel + pull * dt + b * err / max(dt, 0.012),
                               az % 360, wrap(ay - 180), wrap(ax - 180))
        self.bad_since = None
        self.history.append(self.state)
        return self.state

    moving = False

    def lost_for(self, t):
        return 0.0 if self.bad_since is None else t - self.bad_since

    def at(self, t):
        """The state closest to time t, used to match depth pictures to where they were taken."""
        return min(self.history, key=lambda s: abs(s.t - t)) if self.history else None


def wrap(a):
    return (a + 180) % 360 - 180


def title_bar(frame):
    """Height of the window's title bar at the top of this picture: 0 if there is none, None if it
    cannot be told from this picture (a plain sky, for example)."""
    w = frame.shape[1]
    side = np.concatenate([frame[:60, w // 8:3 * w // 8], frame[:60, 5 * w // 8:7 * w // 8]], 1).astype(np.int16)
    bar = np.median(side[2:8].reshape(-1, 3), 0)
    plain = (np.abs(side - bar).max(2) < 9).mean(1) > .97          # rows that have the bar's colour everywhere
    if not plain[2:10].all() or bar.max() - bar.min() > 14:
        return 0
    n = int(np.argmin(plain)) if not plain.all() else 60
    if not 12 <= n <= 45 or (np.abs(side[n + 2:n + 6] - bar).max(2) > 12).mean() < .6:
        return None
    return n + 1


# ---------------------------------------------------------------- capturing the window

class Screen:
    """Live pictures of the Uncrashed window. macOS has several ways to get them and not
    every Mac accepts every way, so they are tried in turn until pictures really arrive."""

    @classmethod
    def open(cls, patience=90):
        """Keeps trying. A game that is still starting swaps its window for another one, and
        macOS refuses pictures of a window that has gone or is on a hidden desktop."""
        began, told = time.monotonic(), None
        while True:
            try:
                screen = cls()
                print(f"Seeing the game by: {screen.how}")
                return screen
            except RuntimeError as e:
                if "code -3801" in str(e) or time.monotonic() - began > patience:
                    raise
                if str(e) != told:
                    told = str(e)
                    print(f"Not yet, trying again. {told}")
            time.sleep(3)

    def __init__(self, fps=40):
        import CoreMedia
        import objc
        import Quartz
        import ScreenCaptureKit
        self.CM, self.objc, self.Q, self.SCK = CoreMedia, objc, Quartz, ScreenCaptureKit
        self.fps = fps
        self.cond = threading.Condition()
        self.frame, self.t, self.count, self.error = None, 0.0, 0, None
        self.windowed = False                      # read() works out which it is
        self.top, self.bars = 0, []                # height of the title bar in the pictures
        self.stream, self.grabbing = None, False
        Quartz.CGMainDisplayID()                   # wakes up Core Graphics; without it macOS aborts below
        self.window, self.display = self._window()
        time.sleep(1.5)
        if self._window()[0].windowID() != self.window.windowID():
            raise RuntimeError("The game is still opening its window.")
        size = self.window.frame().size
        zoom = HEIGHT / (size.height - TITLE_BAR)
        self.size = round(size.width * zoom), round(size.height * zoom)
        problems = []
        for name, start in (("window stream", self._window_stream), ("display stream", self._display_stream),
                            ("window pictures", self._window_pictures), ("screenshots", self._screenshots)):
            began = self.count
            try:
                start()
                if self.next(began, 4)[1] is not None:
                    self.how = name
                    return
                problems.append(f"{name}: no pictures came")
            except Exception as e:
                problems.append(f"{name}: {e}")
            self.close()
            self.error = None
        raise RuntimeError("macOS gave no pictures of the game:\n  " + "\n  ".join(problems))

    # ----- the four ways

    def _config(self):
        cfg = self.SCK.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(self.size[0])
        cfg.setHeight_(self.size[1])
        cfg.setPixelFormat_(1111970369)            # 'BGRA'
        cfg.setMinimumFrameInterval_(self.CM.CMTimeMake(1, self.fps))
        cfg.setShowsCursor_(False)
        if cfg.respondsToSelector_("setIgnoreShadowsSingleWindow:"):
            cfg.setIgnoreShadowsSingleWindow_(True)
        return cfg

    def _window_filter(self):
        return self.SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(self.window)

    def _window_stream(self):
        self._stream(self._window_filter(), self._config())

    def _display_stream(self):
        """Films the whole display but keeps only the part where the game window is."""
        cfg, w, d = self._config(), self.window.frame(), self.display.frame()
        cfg.setSourceRect_(self.Q.CGRectMake(w.origin.x - d.origin.x, w.origin.y - d.origin.y,
                                             w.size.width, w.size.height))
        self._stream(self.SCK.SCContentFilter.alloc().initWithDisplay_includingWindows_(
            self.display, [self.window]), cfg)

    def _stream(self, filt, cfg):
        self.stream = self.SCK.SCStream.alloc().initWithFilter_configuration_delegate_(filt, cfg, None)
        self.output = _frame_output(self.objc).alloc().init()
        self.output.screen = self
        ok, err = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(self.output, 0, None, None)
        if not ok:
            raise RuntimeError(self._explain(err))
        self._wait(self.stream.startCaptureWithCompletionHandler_)

    def _window_pictures(self):
        number, q = self.window.windowID(), self.Q
        self._grab(lambda: q.CGWindowListCreateImage(q.CGRectNull, 8, number, 1 | 16))

    def _screenshots(self):
        filt, cfg = self._window_filter(), self._config()
        shoot = self.SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_
        self._grab(lambda: self._wait(lambda done: shoot(filt, cfg, done))[0])

    def _grab(self, take):
        """Takes single pictures in a loop, for when streaming does not work."""
        def loop():
            while self.grabbing:
                began = time.monotonic()
                try:
                    with self.objc.autorelease_pool():
                        image = take()
                        if image is not None and self.grabbing:
                            self._put(self._pixels(image), began)
                except Exception as e:
                    self._fail(e)
                    return
                time.sleep(max(0.002, 1 / self.fps - (time.monotonic() - began)))
        self.grabbing = True
        threading.Thread(target=loop, daemon=True).start()

    # ----- getting the picture out of macOS

    def _pixels(self, image):
        q = self.Q
        h, w, stride = q.CGImageGetHeight(image), q.CGImageGetWidth(image), q.CGImageGetBytesPerRow(image)
        if q.CGImageGetBitsPerPixel(image) != 32 or w < 100:
            raise RuntimeError(f"unexpected picture ({w}x{h}, {q.CGImageGetBitsPerPixel(image)} bits)")
        data = q.CGDataProviderCopyData(q.CGImageGetDataProvider(image))
        rows = np.frombuffer(data, np.uint8, h * stride).reshape(h, stride)
        return cv2.resize(rows[:, :w * 4].reshape(h, w, 4)[..., :3], self.size, interpolation=cv2.INTER_AREA)

    def _take(self, sample):
        """Copies one picture out of a stream."""
        q, image = self.Q, self.CM.CMSampleBufferGetImageBuffer(sample)
        if image is None:
            return
        q.CVPixelBufferLockBaseAddress(image, 1)
        try:
            h, w = q.CVPixelBufferGetHeight(image), q.CVPixelBufferGetWidth(image)
            stride = q.CVPixelBufferGetBytesPerRow(image)
            data = q.CVPixelBufferGetBaseAddress(image).as_buffer(h * stride)
            rows = np.frombuffer(data, np.uint8, h * stride).reshape(h, stride)
            bgr = rows[:, :w * 4].reshape(h, w, 4)[..., :3].copy()
        finally:
            q.CVPixelBufferUnlockBaseAddress(image, 1)
        self._put(bgr, time.monotonic())

    def _put(self, bgr, t):
        with self.cond:
            self.frame, self.t = bgr, t
            self.count += 1
            self.cond.notify_all()

    def _fail(self, error):
        with self.cond:
            self.error = error
            self.cond.notify_all()

    @staticmethod
    def _explain(err):
        text = f"{err.localizedDescription()} (code {err.code()})"
        if err.code() == -3801:
            text += ("\nOpen System Settings > Privacy & Security > Screen & System Audio Recording,\n"
                     "turn on Terminal, quit Terminal completely, open it again and retry.")
        return text

    def _wait(self, call):
        done, box = threading.Event(), []

        def answer(*a):            # macOS insists that this returns nothing
            box.extend(a)
            done.set()

        call(answer)
        if not done.wait(20):
            raise RuntimeError("macOS did not answer. Is there a permission question on screen?")
        if box and box[-1] is not None:
            raise RuntimeError(self._explain(box[-1]))
        return box

    def _window(self):
        content = self._wait(self.SCK.SCShareableContent.getShareableContentWithCompletionHandler_)[0]
        mine = [w for w in content.windows() if w.owningApplication() is not None
                and w.owningApplication().bundleIdentifier() == BUNDLE_ID and w.frame().size.width > 600
                and w.isOnScreen()]
        if not mine:
            raise RuntimeError("The Uncrashed window is not on screen. Start the game and keep it in front.")
        window = max(mine, key=lambda w: w.frame().size.width)
        f = window.frame()
        x, y = f.origin.x + f.size.width / 2, f.origin.y + f.size.height / 2
        inside = [d for d in content.displays()
                  if 0 <= x - d.frame().origin.x < d.frame().size.width
                  and 0 <= y - d.frame().origin.y < d.frame().size.height]
        return window, (inside or list(content.displays()))[0]

    # ----- for the rest of the program

    def _fit(self, picture):
        """Only the game itself, 819 high: cuts off the title bar if there is one."""
        if self.windowed:
            return picture[-HEIGHT:]
        h, w = picture.shape[:2]
        return cv2.resize(picture, (round(w * HEIGHT / h), HEIGHT), interpolation=cv2.INTER_AREA)

    def read(self, panel, frame):
        """panel.read(), and until the panel is found it tries full screen and window in turn."""
        numbers = panel.read(frame)
        if not panel.found and panel.turn % 4 == 0:
            self.windowed, self.bars = not self.windowed, []
        return numbers

    def next(self, last, timeout=0.2):
        """Waits for a picture newer than number `last`. Returns (number, picture, time);
        the picture is None if nothing new came in time."""
        with self.cond:
            self.cond.wait_for(lambda: self.count > last or self.error, timeout)
            if self.error:
                raise RuntimeError(f"Could not copy a picture of the game: {self.error}")
            if self.count <= last:
                return last, None, time.monotonic()
            count, picture, t = self.count, self.frame, self.t
        picture = self._fit(picture)
        if len(self.bars) < 9 or count % 30 == 0:
            n = title_bar(picture)
            if n is not None:
                self.bars = self.bars[-8:] + [n]
                self.top = sorted(self.bars)[len(self.bars) // 2]
        return count, picture, t

    def close(self):
        self.grabbing = False
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                self._wait(stream.stopCaptureWithCompletionHandler_)
            except RuntimeError:   # it never started, or had already stopped
                pass


_output_class = None


def _frame_output(objc):
    """The small macOS object that receives the stream's pictures (made only once)."""
    global _output_class
    if _output_class is None:
        from Foundation import NSObject

        class FrameOutput(NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
            def stream_didOutputSampleBuffer_ofType_(self, stream, sample, kind):
                try:
                    self.screen._take(sample)
                except Exception as e:             # an error must not escape into macOS
                    self.screen._fail(e)

        _output_class = FrameOutput
    return _output_class
