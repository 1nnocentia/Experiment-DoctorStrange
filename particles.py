import random
import pygame

class Spark:
    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx + random.uniform(-1, 1)
        self.vy = vy + random.uniform(-1, 1)
        
        self.size = random.uniform(2, 5)
        self.lifetime = random.randint(20, 40)
        
        self.color = (255, random.randint(100, 200), 0)

    def update(self):
        self.vy += 0.1 
        self.x += self.vx
        self.y += self.vy
        self.size -= 0.1
        self.lifetime -= 1

    def draw(self, surface):
        if self.size > 0 and self.lifetime > 0:
            pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), int(self.size))