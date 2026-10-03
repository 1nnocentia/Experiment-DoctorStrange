import time
import cv2
import mediapipe as mp
from hand_pose import HandLandmarker, options, GestureTracker, NAMES
from portal import Portal, DRAWING, IDLE, OPEN, CLOSING, FIST_HOLD

W, H = 640, 480
DRAW_HAND = "Right"

def assign_hands(hands, draw_hand):
    if len(hands) >= 2:
        l, r = sorted(hands[:2], key=lambda h: h.palm[0])
        return (r, l) if draw_hand == "Right" else (l, r)
    if len(hands) == 1:
        h = hands[0]
        return (h, None) if (h.palm[0] >= W / 2) == (draw_hand == "Right") else (None, h)
    return None, None

def main():
    global DRAW_HAND

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    portal = Portal(W, H)
    tracker = GestureTracker(W, H)
    t0 = prev = time.perf_counter()
    last_ts = -1

    with HandLandmarker.create_from_options(options) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            dt, prev = min(now - prev, 0.1), now
 
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
 
            hands = tracker.update(res.hand_landmarks, now - t0)
            draw_h, anchor_h = assign_hands(hands, DRAW_HAND)
            d_ok = draw_h is not None and draw_h.visible and draw_h.pose == 'SLING'
            a_ok = anchor_h is not None and anchor_h.pose == 'SLING'
            tip = draw_h.tip if d_ok else None
            fist = any(h.pose == 'FIST' and h.visible for h in hands)
 
            portal.update(dt, now - t0, tip, a_ok, fist)
            out = portal.render(frame)
 
            for h, tag in ((draw_h, "GAMBAR"), (anchor_h, "DIAM")):
                if h is None:
                    continue

                x, y = int(h.palm[0]), int(h.palm[1]) + 45
                col = (0, 255, 0) if h.pose == 'SLING' else (0, 0, 255)

                for i, n in enumerate(NAMES):
                    cv2.rectangle(out, (x - 25 + i * 14, y + 8), (x - 15 + i * 14, y + 8 + int(30 * h.f[n])), col, -1)

 
            # if portal.state == DRAWING:
            #     cv2.rectangle(out, (15, 42), (15 + int(200 * portal.progress), 52), (0, 160, 255), -1)
            #     cv2.rectangle(out, (15, 42), (215, 52), (255, 255, 255), 1)

            # if portal.state == OPEN and portal.fist_t > 0:
            #     w = int(200 * min(portal.fist_t / FIST_HOLD, 1.0))
            #     cv2.rectangle(out, (15, 42), (15 + w, 52), (0, 0, 255), -1)
            #     cv2.rectangle(out, (15, 42), (215, 52), (255, 255, 255), 1)

            cv2.imshow("Doctor Strange", out)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
            if k == ord('c'):
                portal.close()
            if k == ord('h'):
                DRAW_HAND = "Left" if DRAW_HAND == "Right" else "Right"
 
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()