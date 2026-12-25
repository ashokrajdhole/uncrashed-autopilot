"""
splits.py - sees when the game counts a checkpoint: for 1.2 seconds a small box with the split
time appears at the top of the picture (grey, and below it red or blue if there is a best time).
A tiny network, trained on pictures of the game, recognises it on any background.
"""

import cv2
import numpy as np

import uncrashed_link as ul


class Counter:
    LASTS = 1.35

    def __init__(self, path=None):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level, o.intra_op_num_threads = 3, 1
        self.net = ort.InferenceSession(str(path or ul.HOME / "box.onnx"), o, providers=["CPUExecutionProvider"])
        self.last = -99.0                              # when the last box appeared
        self.seen, self.gone = 0, 9                    # pictures in a row with and without a box
        self.text, self.other = None, 0

    @staticmethod
    def part(frame, top):
        """The place of the box, 96 x 26, as in training. top: height of the title bar."""
        size = (frame.shape[0] - top) / 795.0
        mid, y0, y1 = frame.shape[1] / 2, round(top - 3.5 * size), round(top + 48.5 * size)
        p = frame[max(y0, 0):y1, round(mid - 96 * size):round(mid + 96 * size)]
        if y0 < 0:
            p = cv2.copyMakeBorder(p, -y0, 0, 0, 0, cv2.BORDER_CONSTANT, value=(47, 47, 47))
        return cv2.resize(p, (96, 26), interpolation=cv2.INTER_AREA)

    def shown(self, part):
        x = part[1:25, 16:80].transpose(2, 0, 1)[None].astype(np.float32) / 255 - .5
        return float(self.net.run(None, {"part": x})[0][0, 0]) > 0

    def look(self, frame, top, t):
        """True once for every checkpoint that the game counts."""
        return self.check(self.part(frame, top), t)

    def check(self, part, t):
        if not self.shown(part):
            self.gone += 1
            if self.gone > 2:
                self.seen, self.text = 0, None
            return False
        self.gone = 0
        self.seen += 1
        text = part[3:10, 32:64].min(2).astype(np.float32)
        text = text - text.mean()
        new = False
        if self.seen == 2 and t - self.last > .25:
            new = True
        elif self.seen > 2 and self.text is not None:
            same = (text * self.text).sum() / max(np.linalg.norm(text) * np.linalg.norm(self.text), 1e-6)
            self.other = self.other + 1 if same < .6 else 0
            if self.other >= 2 and t - self.last > .25:    # other digits: the next checkpoint already
                new = True
        if new or self.text is None:
            self.text, self.other = text, 0
        elif self.other == 0:
            self.text = .7 * self.text + .3 * text
        if new:
            self.last = t
        return new
