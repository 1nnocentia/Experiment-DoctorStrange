import cv2
import mediapipe as mp
import pygame
import numpy as np
import math
import time
import random

from hand_pose import HandLandmarker, options, get_left_right_hands, detect_action
from particles import Spark

def main():
    pygame.init()
    WIDTH, HEIGHT = 640, 480
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    
    cap_shield = cv2.VideoCapture('images/shield.mp4')

    particles = []
    portal_radius = 10.0
    portal_angle = 0.0

    with HandLandmarker.create_from_options(options) as landmarker:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            ret, frame = cap.read()
            if not ret: break
            
            frame = cv2.flip(frame, 1)
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = landmarker.detect_for_video(mp_image, int(time.time() * 1000))
            
            action = "None"
            left_hand = None
            right_hand = None

            if results.hand_landmarks:
                action = detect_action(results.hand_landmarks, results.handedness)
                left_hand, right_hand = get_left_right_hands(results.hand_landmarks, results.handedness)

            frame_rgb_pg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb_pg = np.rot90(frame_rgb_pg) 
            frame_surface = pygame.surfarray.make_surface(frame_rgb_pg)
            frame_surface = pygame.transform.flip(frame_surface, True, False)
            screen.blit(frame_surface, (0, 0))

            if left_hand and right_hand:
                if action == "Portal":
                    if portal_radius < 150: portal_radius += 4 
                    portal_angle += 15 
                    
                    cx = int((left_hand[0].x + right_hand[0].x) / 2 * WIDTH)
                    cy = int((left_hand[0].y + right_hand[0].y) / 2 * HEIGHT)
                    
                    for i in range(4): 
                        spawn_angle = portal_angle + (i * 90)
                        spawn_x = cx + math.cos(math.radians(spawn_angle)) * portal_radius
                        spawn_y = cy + math.sin(math.radians(spawn_angle)) * portal_radius
                        
                        vx = math.cos(math.radians(spawn_angle)) * random.uniform(2, 6)
                        vy = math.sin(math.radians(spawn_angle)) * random.uniform(2, 6)
                        
                        for _ in range(10):
                            particles.append(Spark(spawn_x, spawn_y, vx, vy))
                            
                elif action == "Sword":
                    portal_radius = 10.0
                    
                    lx, ly = int(left_hand[9].x * WIDTH), int(left_hand[9].y * HEIGHT)
                    rx, ry = int(right_hand[9].x * WIDTH), int(right_hand[9].y * HEIGHT)
                    
                    num_sparks = int(math.hypot(rx - lx, ry - ly) / 5) 
                    for _ in range(num_sparks):
                        t = random.uniform(0, 1)
                        spawn_x = lx + t * (rx - lx)
                        spawn_y = ly + t * (ry - ly)
                        vx, vy = random.uniform(-3, 3), random.uniform(-3, 3)
                        particles.append(Spark(spawn_x, spawn_y, vx, vy))
                        
                elif action == "Shield":
                    ret_shield, shield_frame = cap_shield.read()
                    if not ret_shield:
                        cap_shield.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret_shield, shield_frame = cap_shield.read()
                    
                    if ret_shield:
                        hsv = cv2.cvtColor(shield_frame, cv2.COLOR_BGR2HSV)
                        
                        lower_green = np.array([35, 40, 40])
                        upper_green = np.array([85, 255, 255])
                        
                        mask = cv2.inRange(hsv, lower_green, upper_green)
                        
                        shield_frame[mask != 0] = [255, 0, 255]
                        
                        shield_size = 350
                        shield_resized = cv2.resize(shield_frame, (shield_size, shield_size))
                        shield_rgb = cv2.cvtColor(shield_resized, cv2.COLOR_BGR2RGB)
                        shield_rgb = np.rot90(shield_rgb)
                        
                        shield_surface = pygame.surfarray.make_surface(shield_rgb)
                        shield_surface = pygame.transform.flip(shield_surface, True, False)
                        
                        shield_surface.set_colorkey((255, 0, 255))
                        
                        lx = int(left_hand[9].x * WIDTH)
                        ly = int(left_hand[9].y * HEIGHT)
                        screen.blit(shield_surface, (lx - (shield_size // 2), ly - (shield_size // 2)))
                        
                        rx = int(right_hand[9].x * WIDTH)
                        ry = int(right_hand[9].y * HEIGHT)
                        screen.blit(shield_surface, (rx - (shield_size // 2), ry - (shield_size // 2)))

            if action not in ["Portal", "Sword"]:
                portal_radius = max(10.0, portal_radius - 8)
            if action != "Shield":
                cap_shield.set(cv2.CAP_PROP_POS_FRAMES, 0)

            for p in particles[:]:
                p.update()
                p.draw(screen)
                if p.lifetime <= 0 or p.size <= 0:
                    particles.remove(p)

            font = pygame.font.SysFont(None, 36)
            text_surface = font.render(f"Mode: {action}", True, (0, 255, 0))
            screen.blit(text_surface, (20, 20))

            pygame.display.flip()
            clock.tick(60)

    cap.release()
    cap_shield.release()
    pygame.quit()

if __name__ == "__main__":
    main()