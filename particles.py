import cv2
import numpy as np

RNG = np.random.default_rng()
_K3 = np.ones((3, 3), np.uint8)

def fire_colors(n):
    c = np.empty((n, 3), np.float32)
    c[:, 0] = RNG.uniform(0, 60, n)
    c[:, 1] = RNG.uniform(110, 200, n)
    c[:, 2] = 255
    return c

class Sparks:
    def __init__(self, w, h, cap=6000, gravity=120.0, drag=1.2):
        self.w, self.h, self.cap = w, h, cap
        self.gravity, self.drag = gravity, drag
        self.pos = np.empty((0, 2), np.float32)
        self.vel = np.empty((0, 2), np.float32)
        self.life = np.empty(0, np.float32)
        self.max_life = np.empty(0, np.float32)
        self.col = np.empty((0, 3), np.float32)

    def __len__(self):
        return len(self.life)

    def emit(self, pos, vel, life, col):
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        n = len(pos)
        if n == 0:
            return
        life = np.broadcast_to(np.asarray(life, np.float32), (n,)).copy()
        self.pos = np.concatenate((self.pos, pos))[-self.cap:]
        self.vel = np.concatenate((self.vel, np.asarray(vel, np.float32).reshape(-1, 2)))[-self.cap:]
        self.life = np.concatenate((self.life, life))[-self.cap:]
        self.max_life = np.concatenate((self.max_life, life))[-self.cap:]
        self.col = np.concatenate((self.col, np.asarray(col, np.float32).reshape(-1, 3)))[-self.cap:]
 
    def clear(self):
        self.__init__(self.w, self.h, self.cap, self.gravity, self.drag)
 
    def update(self, dt):
        if not len(self):
            return
        self.vel[:, 1] += self.gravity * dt
        self.vel *= max(0.0, 1.0 - self.drag * dt)
        self.pos += self.vel * dt
        self.life -= dt
        alive = self.life > 0
        if not alive.all():
            self.pos, self.vel = self.pos[alive], self.vel[alive]
            self.life, self.max_life, self.col = self.life[alive], self.max_life[alive], self.col[alive]
 
    def render(self, layer):
        if not len(self):
            return
        i = np.clip(self.life / self.max_life, 0, 1)[:, None]
        c = np.clip(self.col * i + 150 * i ** 4, 0, 255).astype(np.uint8)
        for k in (0.0, 0.015, 0.03):
            p = (self.pos - self.vel * k).astype(np.int32)
            x, y = p[:, 0], p[:, 1]
            ok = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
            layer[y[ok], x[ok]] = c[ok]

def composite(frame, layer, glow=2.5, sigma=4):
    h, w = frame.shape[:2]
    core = cv2.dilate(layer, _K3)
    small = cv2.GaussianBlur(cv2.resize(core, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (0, 0), sigma)
    halo = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.add(frame, core)
    return cv2.addWeighted(out, 1.0, halo, glow, 0)
 