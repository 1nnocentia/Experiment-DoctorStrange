import math
import numpy as np
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

FINGERS = {'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
NAMES = tuple(FINGERS)
ANG_PIP, ANG_DIP, ANG_MCP = (100, 160), (120, 165), (110, 165)
DIST_RATIO = (1.0, 2.0)
W_ANG, W_DIST = 0.6, 0.4
TAU = 0.06
ENTER, EXIT, DWELL = 0.62, 0.42, 0.08
COAST = 0.4
MATCH_DIST = 0.35

def _ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))

def _angle(a, b, c):
    u, v = a - b, c - b
    return math.degrees(math.acos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))

def finger_scores(P):
    palm = P[[5, 9, 13, 17]].mean(0)
    out = {}
    for n, (m, p, d, t) in FINGERS.items():
        s_ang = (0.5 * _ramp(_angle(P[m], P[p], P[d]), *ANG_PIP)
                 + 0.2 * _ramp(_angle(P[p], P[d], P[t]), *ANG_DIP)
                 + 0.3 * _ramp(_angle(P[0], P[m], P[p]), *ANG_MCP))
        r = np.linalg.norm(P[t] - palm) / (np.linalg.norm(P[p] - palm) + 1e-9)
        out[n] = W_ANG * s_ang + W_DIST * _ramp(r, *DIST_RATIO)
    return out

def pose_scores(f):
    comb = lambda v: 0.5 * float(np.mean(v)) + 0.5 * float(np.min(v))
    return {'SLING': comb([f['index'], f['middle'], 1 - f['ring'], 1 - f['pinky']]),
            'FIST': comb([1 - f[n] for n in NAMES]),
            'OPEN': comb([f[n] for n in NAMES])}
 
class OneEuro:
    """One Euro filter vektor: diam -> halus, bergerak cepat -> minim lag."""
    def __init__(self, mincut=1.2, beta=0.02, dcut=1.0):
        self.mincut, self.beta, self.dcut = mincut, beta, dcut
        self.x = self.dx = None
 
    @staticmethod
    def _alpha(cut, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cut) / dt)
 
    def __call__(self, x, dt):
        if self.x is None:
            self.x, self.dx = x.astype(np.float32).copy(), np.zeros_like(x, np.float32)
            return self.x.copy()
        self.dx += self._alpha(self.dcut, dt) * ((x - self.x) / dt - self.dx)
        cut = self.mincut + self.beta * np.linalg.norm(self.dx, axis=-1, keepdims=True)
        self.x += self._alpha(cut, dt) * (x - self.x)
        return self.x.copy()
 
 
class Hand:
    def __init__(self, hid, now):
        self.id, self.t, self.seen = hid, now, now
        self.filt = OneEuro()
        self.P = None
        self.f = None
        self.ps = {'SLING': 0.0, 'FIST': 0.0, 'OPEN': 0.0}
        self.pose, self.cand, self.cand_t = None, None, 0.0
        self.visible = True
 
    @property
    def palm(self):
        return self.P[[5, 9, 13, 17]].mean(0)[:2]
 
    @property
    def tip(self):
        return tuple((self.P[8] + self.P[12])[:2] * 0.5)
 
    def update(self, P, now):
        dt = min(max(now - self.t, 1e-3), 0.1)
        self.t = self.seen = now
        self.visible = True
        self.P = self.filt(P, dt)
        f = finger_scores(self.P)
        if self.f is None:
            self.f = f
        else:
            a = 1 - math.exp(-dt / TAU)
            self.f = {n: self.f[n] + a * (f[n] - self.f[n]) for n in NAMES}
        self.ps = pose_scores(self.f)
        if self.pose and self.ps[self.pose] < EXIT:
            self.pose = None
        best = max(self.ps, key=self.ps.get)
        if best != self.pose and self.ps[best] >= ENTER:
            self.cand_t = self.cand_t + dt if self.cand == best else dt
            self.cand = best
            if self.cand_t >= DWELL:
                self.pose, self.cand, self.cand_t = best, None, 0.0
        else:
            self.cand, self.cand_t = None, 0.0
 
 
class GestureTracker:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.hands, self._next = [], 0
 
    def update(self, detections, now):
        dets = [np.array([[l.x * self.W, l.y * self.H, l.z * self.W] for l in d], np.float32) for d in detections]
        pairs = sorted(((np.hypot(*(d[[5, 9, 13, 17]].mean(0)[:2] - h.palm)), i, j)
                        for i, d in enumerate(dets) for j, h in enumerate(self.hands)), key=lambda x: x[0])
        used_d, used_h = set(), set()
        for dist, i, j in pairs:
            if dist < MATCH_DIST * self.W and i not in used_d and j not in used_h:
                self.hands[j].update(dets[i], now)
                used_d.add(i); used_h.add(j)
        for j, h in enumerate(self.hands):
            if j not in used_h:
                h.visible = False
        for i, d in enumerate(dets):
            if i not in used_d and len(self.hands) < 4:
                h = Hand(self._next, now); self._next += 1
                h.update(d, now); self.hands.append(h)
        self.hands = [h for h in self.hands if now - h.seen <= COAST]
        return self.hands

def get_left_right_hands(hand_landmarks, handedness):
    left = right = None
    for i, hand in enumerate(hand_landmarks):
        label = handedness[i][0].category_name
        if label == "Left":
            left = hand
        elif label == "Right":
            right = hand
    return left, right