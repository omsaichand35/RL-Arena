from pathlib import Path
import time

import pygame
import torch

from env import Env
from model import Agent


WINDOW_SIZE = 700
FPS = 12
PADDING = 20


def get_runtime_seconds() -> float:
    raw = input("Enter play time in seconds (default 20): ").strip()
    if not raw:
        return 20.0

    try:
        seconds = float(raw)
        if seconds <= 0:
            raise ValueError
        return seconds
    except ValueError:
        print("Invalid time. Using default 20 seconds.")
        return 20.0


def draw_env(screen: pygame.Surface, env: Env, score: int, remaining: float, font: pygame.font.Font) -> None:
    screen.fill((16, 19, 26))

    grid_px = WINDOW_SIZE - (PADDING * 2)
    cell = max(2, grid_px // env.size)
    board_w = cell * env.size
    board_h = cell * env.size
    board_x = (WINDOW_SIZE - board_w) // 2
    board_y = (WINDOW_SIZE - board_h) // 2

    pygame.draw.rect(screen, (35, 42, 58), (board_x, board_y, board_w, board_h), border_radius=6)

    for i in range(env.size + 1):
        x = board_x + i * cell
        y = board_y + i * cell
        pygame.draw.line(screen, (54, 64, 86), (x, board_y), (x, board_y + board_h), 1)
        pygame.draw.line(screen, (54, 64, 86), (board_x, y), (board_x + board_w, y), 1)

    gx, gy = env.goal
    ax, ay = env.agent

    goal_rect = pygame.Rect(board_x + gy * cell, board_y + gx * cell, cell, cell)
    agent_rect = pygame.Rect(board_x + ay * cell, board_y + ax * cell, cell, cell)

    pygame.draw.rect(screen, (235, 185, 58), goal_rect)
    pygame.draw.rect(screen, (88, 214, 141), agent_rect)

    hud = font.render(f"RL GrodWorld  Score: {score}  Time Left: {remaining:0.1f}s", True, (236, 238, 242))
    screen.blit(hud, (18, 12))


def main() -> None:
    runtime_seconds = get_runtime_seconds()

    env = Env()
    agent = Agent(state_dim=4, action_dim=4)

    model_path = Path(__file__).resolve().parent / "model.pth"
    if not model_path.exists():
        print(f"Model not found at: {model_path}")
        print("Run train.py first to create model.pth")
        return

    agent.model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    agent.model.eval()
    agent.epsilon = 0.0

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("GrodWorld RL Play")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 22)

    score = 0
    state = env.reset()
    start = time.time()
    running = True

    while running:
        elapsed = time.time() - start
        remaining = runtime_seconds - elapsed
        if remaining <= 0:
            break

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        action = agent.act(state)
        next_state, _, done, _ = env.step(action)
        state = next_state

        if done:
            score += 1
            state = env.reset()

        draw_env(screen, env, score, remaining, font)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    print(f"Time selected: {runtime_seconds:.1f}s")
    print(f"Total points scored by RL agent: {score}")


if __name__ == "__main__":
    main()