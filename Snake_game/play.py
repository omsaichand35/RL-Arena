import pygame
import torch

from snake_env import SnakeEnv
from dqn_model import DQN

# init
pygame.init()
cell_size = 40
grid_size = 10
screen = pygame.display.set_mode((cell_size*grid_size, cell_size*grid_size))
clock = pygame.time.Clock()
font = pygame.font.SysFont("arial", 24)

# load model
model = DQN()
model.load_state_dict(torch.load(r"/leed/Snake_game/snake_model.pth"))
model.eval()

env = SnakeEnv()
state = env.reset()

running = True
game_over = False

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r and game_over:
            state = env.reset()
            game_over = False

    screen.fill((0, 0, 0))

    if not game_over:
        # choose action
        state_tensor = torch.FloatTensor(state)
        with torch.no_grad():
            action = torch.argmax(model(state_tensor)).item()

        state, _, done = env.step(action)
        if done:
            game_over = True

    # draw food
    fx, fy = env.food
    pygame.draw.rect(screen, (255, 0, 0),
                     (fy*cell_size, fx*cell_size, cell_size, cell_size))

    # draw snake
    for (x, y) in env.snake:
        pygame.draw.rect(screen, (0, 255, 0),
                         (y*cell_size, x*cell_size, cell_size, cell_size))

    score_text = font.render(f"Score: {env.score}", True, (255, 255, 255))
    screen.blit(score_text, (8, 8))

    if game_over:
        game_over_text = font.render("Game Over", True, (255, 120, 120))
        screen.blit(game_over_text, (cell_size * 3, cell_size * 4))
        restart_text = font.render("Press R to restart", True, (200, 200, 200))
        screen.blit(restart_text, (cell_size * 2, cell_size * 5))

    pygame.display.flip()
    clock.tick(5)

pygame.quit()