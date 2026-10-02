import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

def get_left_right_hands(hand_landmarks, handedness):
    left_hand = None
    right_hand = None
    for i, hand in enumerate(hand_landmarks):
        label = handedness[i][0].category_name
        if label == "Left":
            left_hand = hand
        elif label == "Right":
            right_hand = hand
    return left_hand, right_hand

def is_fist(hand):
    return (hand[8].y > hand[6].y and 
            hand[12].y > hand[10].y and 
            hand[16].y > hand[14].y and 
            hand[20].y > hand[18].y)

def is_sling_ring(hand):
    return (hand[8].y < hand[6].y and 
            hand[12].y < hand[10].y and 
            hand[16].y > hand[14].y and 
            hand[20].y > hand[18].y)

def detect_action(hand_landmarks, handedness):
    left_hand, right_hand = get_left_right_hands(hand_landmarks, handedness)
    
    if left_hand is None or right_hand is None:
        return "None"

    if is_sling_ring(left_hand) and is_sling_ring(right_hand):
        return "Portal"
        
    if is_fist(left_hand) and is_fist(right_hand):
        distance_x = abs(left_hand[0].x - right_hand[0].x)
        if distance_x < 0.25:
            return "Sword"
        else:
            return "Shield"

    return "None"