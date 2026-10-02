import time
import cv2
import mediapipe as mp
from hand_pose import HandLandmarker, options, is_sling_pose, is_sling_loose, is_fist, fingertip
from portal import Portal, DRAWING

W, H = 640, 480
DRAW_HAND = "Right"

def assign_hands(hands, draw_hand):
    if len(hands) >= 2:
        l, r = sorted(hands[:2], key=lambda h: h[0].x)
        return (r, l) if draw_hand == "Right" else (l, r)
    if len(hands) == 1:
        h = hands[0]
        return (h, None) if (h[0].x >= 0.5) == (draw_hand == "Right") else (None, h)
    return None, None

def main():
    global DRAW_HAND

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    portal = Portal(W, H)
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
 
            hands = res.hand_landmarks
            draw_h, anchor_h = assign_hands(hands, DRAW_HAND)
            pose_ok = is_sling_loose if portal.state == DRAWING else is_sling_pose
            d_ok = draw_h is not None and pose_ok(draw_h, W, H)
            a_ok = anchor_h is not None and pose_ok(anchor_h, W, H)
            tip = fingertip(draw_h, W, H) if d_ok else None
            fist = any(is_fist(h, W, H) for h in hands)
 
            portal.update(dt, now - t0, tip, a_ok, fist)
            out = portal.render(frame)
 
            for hnd, good, tag in ((draw_h, d_ok, "GAMBAR"), (anchor_h, a_ok, "DIAM")):
                if hnd is not None:
                    p = (int(hnd[0].x * W), int(hnd[0].y * H) + 25)
                    col = (0, 255, 0) if good else (0, 0, 255)
                    cv2.putText(out, tag, (p[0] - 30, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
 
            if portal.state == DRAWING:
                cv2.rectangle(out, (15, 42), (15 + int(200 * portal.progress), 52), (0, 160, 255), -1)
                cv2.rectangle(out, (15, 42), (215, 52), (255, 255, 255), 1)
            cv2.putText(out, "Kedua tangan pose sama (telunjuk+tengah) | Kepalan: tutup | H: tukar tangan | Q: keluar",
                        (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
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