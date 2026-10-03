import math
from collections import deque
import cv2
import numpy as np
from particles import RNG, Sparks, composite, fire_colors
 
IDLE, DRAWING, OPEN, CLOSING = range(4)
 
PATH_WINDOW = 4.0
GRACE = 0.7
MIN_STEP = 3
MIN_RADIUS = 30
SWEEP = 0.8
MAX_STD = 0.40
OPEN_TIME = 0.6
CLOSE_TIME = 0.5
ROT_SPEED = 3.0
FIST_HOLD = 0.5
 
 
def circle_fit(pts):
    n = len(pts)
    best = (None, 0.0, 0.0, False)
    if n < 12:
        return best
    for st in (0, n // 4, n // 2):
        p = pts[st:]
        if len(p) < 10:
            break
        c = p.mean(0)
        d = p - c
        r = np.hypot(d[:, 0], d[:, 1])
        mr = r.mean()
        if mr < MIN_RADIUS or r.std() / mr > MAX_STD:
            continue
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        prog = min(abs(ang[-1] - ang[0]) / (2 * math.pi * SWEEP), 1.0)
        if prog >= 1.0:
            return c, float(mr), 1.0, True
        if prog > best[2]:
            best = (c, float(mr), prog, False)
    return best
 
 
class Portal:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.sparks = Sparks(w, h)
        self.state = IDLE
        self.path = deque()
        self.smooth = None
        self.cursor = None
        self.last_seen = 0.0
        self.center = np.zeros(2, np.float32)
        self.R = 0.0
        self.t = 0.0
        self.rot = 0.0
        self.fist_t = 0.0
        self.progress = 0.0
 
    def update(self, dt, now, tip, anchor_ok, fist):
        if self.state in (IDLE, DRAWING):
            self._drawing(now, tip if anchor_ok else None)
        elif self.state == OPEN:
            self.t += dt
            self.rot += ROT_SPEED * dt
            self._emit_ring(dt)
            self.fist_t = self.fist_t + dt if fist else max(0.0, self.fist_t - dt * 0.5)
            if self.fist_t > FIST_HOLD:
                self.close()
        else:
            self.t += dt
            self._emit_ring(dt * 0.5)
            if self.t >= CLOSE_TIME:
                self.state = IDLE
        self.sparks.update(dt)
 
    def close(self):
        if self.state == OPEN:
            self.state, self.t, self.fist_t = CLOSING, 0.0, 0.0
 
    def _drawing(self, now, tip):
        if tip is None:
            self.cursor = None
            if now - self.last_seen > GRACE:
                self.path.clear()
                self.smooth = None
                self.state = IDLE
                self.progress = 0.0
            return
        self.last_seen = now
        p = np.array(tip, np.float32)
        self.smooth = p if self.smooth is None else self.smooth + (p - self.smooth) * 1.0
        p = self.smooth.copy()
        self.cursor = p
 
        if not self.path or np.hypot(*(p - self.path[-1][1])) > MIN_STEP:
            if self.path:
                self._emit_trail(self.path[-1][1], p)
            self.path.append((now, p))
            self.state = DRAWING
        while self.path and now - self.path[0][0] > PATH_WINDOW:
            self.path.popleft()
 
        c, r, self.progress, ok = circle_fit(np.array([q for _, q in self.path]))
        if ok:
            self._open(c, r)
 
    def _open(self, center, radius):
        self.center, self.R = center.astype(np.float32), radius
        self.state, self.t, self.rot = OPEN, 0.0, 0.0
        self.path.clear(); self.smooth = None; self.cursor = None; self.progress = 0.0
        n = 500
        a = RNG.uniform(0, 2 * math.pi, n)
        d = np.stack((np.cos(a), np.sin(a)), 1)
        self.sparks.emit(self.center + d * radius, d * RNG.uniform(80, 380, (n, 1)),
                         RNG.uniform(0.6, 1.2, n), fire_colors(n))
 
    def _emit_trail(self, a, b):
        n = max(1, int(np.hypot(*(b - a)) / 1.5))
        t = RNG.random((n, 1)).astype(np.float32)
        self.sparks.emit(a + (b - a) * t, RNG.normal(0, 30, (n, 2)),
                         RNG.uniform(0.9, 1.5, n), fire_colors(n))
 
    def radius(self):
        if self.state == OPEN:
            u = min(self.t / OPEN_TIME, 1.0)
            return self.R * (1 - (1 - u) ** 3)
        if self.state == CLOSING:
            return self.R * max(0.0, 1 - self.t / CLOSE_TIME) ** 2
        return 0.0
 
    def _emit_ring(self, dt):
        r = self.radius()
        if r < 5:
            return
        n = int((60 + r * 5) * dt) + 1
        arm = RNG.integers(0, 3, n) * (2 * math.pi / 3) + RNG.normal(0, 0.2, n)
        a = np.where(RNG.random(n) < 0.6, self.rot + arm, RNG.uniform(0, 2 * math.pi, n))
        rad = np.stack((np.cos(a), np.sin(a)), 1)
        tan = np.stack((-np.sin(a), np.cos(a)), 1)
        pos = self.center + rad * (r * (1 + RNG.normal(0, 0.02, (n, 1))))
        vel = tan * RNG.uniform(120, 300, (n, 1)) + rad * RNG.uniform(-30, 70, (n, 1))
        self.sparks.emit(pos, vel, RNG.uniform(0.4, 0.9, n), fire_colors(n))
        m = n // 4
        a2 = RNG.uniform(0, 2 * math.pi, m)
        r2 = r * np.sqrt(RNG.random(m)) * 0.9
        rad2 = np.stack((np.cos(a2), np.sin(a2)), 1)
        tan2 = np.stack((-np.sin(a2), np.cos(a2)), 1)
        self.sparks.emit(self.center + rad2 * r2[:, None], tan2 * (ROT_SPEED * r2[:, None] * 0.6),
                         RNG.uniform(0.3, 0.6, m), fire_colors(m) * 0.6)
 
    def render(self, frame):
        layer = np.zeros_like(frame)
        r = self.radius()
        if r > 2:
            self._shade(frame, r)
            ang = np.linspace(0, 2 * math.pi, 90, endpoint=False)
            rr = r + RNG.normal(0, 2.0, 90)
            pts = np.stack((self.center[0] + np.cos(ang) * rr,
                            self.center[1] + np.sin(ang) * rr), 1).astype(np.int32)
            k = RNG.uniform(0.75, 1.0)
            cv2.polylines(layer, [pts], True, (int(20 * k), int(110 * k), int(235 * k)), 2, cv2.LINE_AA)
            cv2.polylines(layer, [pts], True, (150, 200, 255), 1, cv2.LINE_AA)
        if self.state == DRAWING and len(self.path) > 1:
            now = self.path[-1][0]
            pl = [(a, tuple(int(v) for v in q)) for a, q in self.path]
            for (_, p1), (t2, p2) in zip(pl, pl[1:]):
                f = max(0.0, 1 - (now - t2) / PATH_WINDOW) ** 0.7
                cv2.line(layer, p1, p2, (int(20 * f), int(120 * f), int(255 * f)), 2, cv2.LINE_AA)
        self.sparks.render(layer)
        if self.cursor is not None:
            cv2.circle(layer, tuple(int(v) for v in self.cursor), 4, (210, 235, 255), -1, cv2.LINE_AA)
        return composite(frame, layer)
 
    def _shade(self, frame, r):
        cx, cy = int(self.center[0]), int(self.center[1])
        pad = int(r) + 20
        x0, x1 = max(0, cx - pad), min(self.w, cx + pad)
        y0, y1 = max(0, cy - pad), min(self.h, cy + pad)
        if x1 <= x0 or y1 <= y0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.circle(m, (cx - x0, cy - y0), int(r), 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, r * 0.08))[..., None]
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        roi = roi * (1 - 0.55 * m) + np.array((10, 50, 110), np.float32) * m * 0.5
        frame[y0:y1, x0:x1] = roi.astype(np.uint8)