import random
import pygame


class FlappyBirdEnv:
    def __init__(self, width=400, height=500, render_mode=False):
        self.width = width
        self.height = height
        self.gravity = 1
        self.jump_force = -10
        self.pipe_width = 60
        self.gap_size = 120
        self.bird_x = 60
        self.bird_radius = 12

        self.render_mode = render_mode
        self.screen = None
        self.clock = None

        self.reset()

    def reset(self):
        self.bird_y = 250
        self.velocity = 0
        self.score = 0

        self.pipe_x = self.width
        self.pipe_gap_y = random.randint(140, self.height - 140)

        self.done = False
        return self.get_state()

    def get_state(self):
        gap_top = self.pipe_gap_y - self.gap_size // 2
        gap_bottom = self.pipe_gap_y + self.gap_size // 2
        gap_center = (gap_top + gap_bottom) / 2

        return [
            self.bird_y / self.height,
            max(-1.0, min(1.0, self.velocity / 15.0)),
            (self.pipe_x - self.bird_x) / self.width,
            (self.bird_y - gap_center) / self.height,
            (gap_bottom - self.bird_y) / self.height,
        ]

    def step(self, action):
        if self.done:
            return self.get_state(), 0, True, {"score": self.score}

        if action == 1 and self.bird_y > (self.bird_radius + 55):
            self.velocity = self.jump_force

        self.velocity += self.gravity
        self.velocity = max(-8, min(14, self.velocity))
        self.bird_y += self.velocity

        self.pipe_x -= 5

        if self.pipe_x < 0:
            self.pipe_x = self.width
            self.pipe_gap_y = random.randint(140, self.height - 140)
            self.score += 1
            reward = 10

        else:
            # Small survival reward and mild shaping toward gap center.
            reward = 0.2

        gap_top = self.pipe_gap_y - self.gap_size // 2
        gap_bottom = self.pipe_gap_y + self.gap_size // 2

        bird_left = self.bird_x - self.bird_radius
        bird_right = self.bird_x + self.bird_radius
        bird_top = self.bird_y - self.bird_radius
        bird_bottom = self.bird_y + self.bird_radius

        pipe_overlap = bird_right > self.pipe_x and bird_left < (self.pipe_x + self.pipe_width)
        hits_pipe = pipe_overlap and (bird_top < gap_top or bird_bottom > gap_bottom)
        hits_bounds = bird_top < 0 or bird_bottom > self.height

        if not hits_pipe and not hits_bounds:
            gap_center = (gap_top + gap_bottom) / 2
            center_error = abs(self.bird_y - gap_center) / self.height
            reward += (0.5 - center_error)

        if hits_bounds or hits_pipe:
            self.done = True
            reward = -100

        return self.get_state(), reward, self.done, {"score": self.score}

    def render(self):
        if not self.render_mode:
            return

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Flappy Bird AI")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("arial", 24)

        self.screen.fill((140, 210, 255))

        # Draw pipes
        top_pipe_height = self.pipe_gap_y - self.gap_size // 2
        bottom_pipe_y = self.pipe_gap_y + self.gap_size // 2
        bottom_pipe_height = self.height - bottom_pipe_y

        pygame.draw.rect(self.screen, (40, 160, 60), (int(self.pipe_x), 0, self.pipe_width, int(top_pipe_height)))
        pygame.draw.rect(self.screen, (40, 160, 60), (int(self.pipe_x), int(bottom_pipe_y), self.pipe_width, int(bottom_pipe_height)))

        # Draw bird
        pygame.draw.circle(self.screen, (255, 220, 40), (self.bird_x, int(self.bird_y)), self.bird_radius)

        # Draw score
        score_surface = self.font.render(f"Score: {self.score}", True, (20, 20, 20))
        self.screen.blit(score_surface, (10, 10))

        pygame.display.flip()
        self.clock.tick(30)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None