import math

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

FINGERS = {'index': (8, 6), 'middle': (12, 10), 'ring': (16, 14), 'pinky': (20, 18)}

def finger_states(hand, W, H):
    wx = sum(hand[i].x for i in (5, 9, 13, 17)) / 4 * W
    wy = sum(hand[i].y for i in (5, 9, 13, 17)) / 4 * H
    d = lambda i: math.hypot(hand[i].x * W - wx, hand[i].y * H - wy)
    return {n: d(t) > d(p) * 1.1 for n, (t, p) in FINGERS.items()}

def is_sling_pose(hand, W, H):
    f = finger_states(hand, W, H)
    return f['index'] and f['middle'] and not (f['ring'] and f['pinky'])

def is_sling_loose(hand, W, H):
    f = finger_states(hand, W, H)
    return f['index'] or f['middle'] and not (f['ring'] and f['pinky'])

def is_fist(hand, W, H):
    wx, wy = hand[0].x * W, hand[0].y * H
    d = lambda i: math.hypot(hand[i].x * W - wx, hand[i].y * H - wy)
    return not any(d(t) > d(p) * 1.1 for t, p in FINGERS.values())
  
def fingertip(hand, W, H):
    return ((hand[8].x + hand[12].x) * 0.5 * W, (hand[8].y + hand[12].y) * 0.5 * H)
 
def get_left_right_hands(hand_landmarks, handedness):
    left = right = None
    for i, hand in enumerate(hand_landmarks):
        label = handedness[i][0].category_name
        if label == "Left":
            left = hand
        elif label == "Right":
            right = hand
    return left, right