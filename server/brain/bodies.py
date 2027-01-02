"""Bodies: someone's waist, arm or shoulder is in view but not their face. Which way is their head?

YOLOX-S (Apache-2.0, OpenCV's copy, ~36 MB, downloaded once into server/models/, pinned and checksummed) boxes the
people in a picture, all on this computer. It was picked over MediaPipe's pose model because that one starts from the
head: with the head cut off it found 1 of 9 people from the waist down and guessed their head wrong, where this finds
8 of 9 (public test photos, 2026-12-30).

People are upright and in one piece, so the box's edges say the rest. Cut off by the top of the picture: the head is
further up. Cut off by a side, with only a sliver showing (an arm, a shoulder): the rest of them is that way. All in
view: the head is at the top of the box. A body never says who it is; the face does, once he's looking at it.

The same model knows a TV and a laptop: people on one don't count (screens.py).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from . import neck
from .screens import STICKS_OUT, inside

MODEL = ("object_detection_yolox_2022nov.onnx",
         "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/"
         "object_detection_yolox_2022nov.onnx",
         "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063")
SURE = 0.45
SIZE = 640
EDGE = 0.03          # a box this close to the picture's edge (share of it) is cut off there
SLIVER = 0.40        # narrower than this share of the picture, and cut off at the side: only part of them
MIN_HEIGHT = 0.15    # smaller people are across the room (or on TV)
UP_DEG = 40.0        # head above the picture: this much further up (then he looks again)

SCREENS = (62, 63)   # the model's classes: TV or monitor, laptop
SCREEN_SURE = 0.35   # (at 0.45 it misses more of them in the dark, at 0.25 it gains nothing)
FAINT = 0.30         # a body this sure is enough to say that someone's in front of the screen

Box = tuple[int, int, int, int]


class Bodies:
    """people(picture) -> boxes of the people in it, biggest first. Empty until the model has loaded."""

    def __init__(self) -> None:
        self._net = None
        self._loading = False
        steps = []
        for stride in (8, 16, 32):
            n = SIZE // stride
            y, x = np.mgrid[:n, :n]
            steps.append(np.column_stack((x.ravel(), y.ravel(), np.full(n * n, stride))))
        self._grid = np.concatenate(steps).astype(np.float32)

    @property
    def ready(self) -> bool:
        return self._net is not None

    def start(self) -> None:
        """Load the model, in its own thread (the first time, download it)."""
        if self.ready or self._loading:
            return
        self._loading = True

        def load():
            try:
                self.load()
            except Exception as e:     # he still finds faces without it
                print(f"bodies: off ({e})")
            self._loading = False
        threading.Thread(target=load, daemon=True).start()

    def load(self, path: Path | None = None) -> None:
        import onnxruntime as ort

        from . import people
        path = path or people.ensure_model(MODEL)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self._net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def people(self, img) -> list[Box]:
        """The people in the picture, without those on a screen in it, biggest first."""
        if self._net is None or img is None:
            return []
        h = img.shape[0]
        out, scale = self._run(img)
        screens = self._boxes(out, SCREENS, SCREEN_SURE, scale)
        found = [b for b in self._boxes(out, (0,), SURE, scale) if b[3] >= MIN_HEIGHT * h
                 and not any(inside(b, s) >= 1 - STICKS_OUT for s in screens)]
        return sorted(found, key=lambda b: -b[2] * b[3])

    def look(self, img) -> tuple[list[Box], list[Box], list[Box]]:
        """(people, TVs, laptops), for screens.py: all people, also small and faint ones, and those on a screen."""
        if self._net is None or img is None:
            return [], [], []
        out, scale = self._run(img)
        return (self._boxes(out, (0,), FAINT, scale), *(self._boxes(out, (kind,), SCREEN_SURE, scale) for kind in SCREENS))

    def _run(self, img) -> tuple[np.ndarray, float]:
        import cv2
        h, w = img.shape[:2]
        scale = SIZE / max(h, w)
        small = cv2.resize(img, (round(w * scale), round(h * scale)))
        small = cv2.GaussianBlur(small, (0, 0), 1.0)     # in dim light the grain hides people (someone side-on on the sofa)
        square = np.full((SIZE, SIZE, 3), 114, np.uint8)
        square[:small.shape[0], :small.shape[1]] = small
        blob = square[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        return self._net.run(None, {self._net.get_inputs()[0].name: blob})[0][0], scale

    def _boxes(self, out: np.ndarray, kinds: tuple[int, ...], sure: float, scale: float) -> list[Box]:
        import cv2
        score = out[:, 4] * out[:, [5 + k for k in kinds]].max(1)
        keep = score >= sure
        out, grid, score = out[keep], self._grid[keep], score[keep]
        if not len(out):
            return []
        mid, size = (out[:, :2] + grid[:, :2]) * grid[:, 2:], np.exp(out[:, 2:4]) * grid[:, 2:]
        boxes = np.concatenate((mid - size / 2, size), 1) / scale
        best = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), sure, 0.5)).flatten()
        return [tuple(int(round(float(v))) for v in boxes[i]) for i in best]


def head_from(box: Box, width: int, height: int) -> tuple[float, float]:
    """(right, up): degrees from the middle of the picture to where this person's head should be."""
    x, y, w, h = box
    left, right, top = x <= EDGE * width, x + w >= (1 - EDGE) * width, y <= EDGE * height
    part = w < SLIVER * width and left != right
    col = (0 if left else width) if part else min(max(x + w / 2, 0), width)
    across = float(neck.bearing(col, width, neck.pan_fov()))
    if top:
        up = UP_DEG
    elif part:                       # an arm: the head is higher than it
        up = -float(neck.bearing(y, height, neck.tilt_fov())) + 10.0
    else:
        up = -float(neck.bearing(y + 0.1 * h, height, neck.tilt_fov()))
    return across, up


bodies = Bodies()
