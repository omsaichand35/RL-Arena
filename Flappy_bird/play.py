from FlappybirdEnv import FlappyBirdEnv
from model import Agent
import torch
import time
import pygame
from pathlib import Path

env = FlappyBirdEnv(render_mode=True)
agent = Agent(state_dim=5, action_dim=2)
pygame.init()
font = pygame.font.SysFont("arial", 26)

# Keeps AI from repeatedly flapping into the ceiling or dropping too low.
ai_safety_enabled = True
top_safe_y = 110
bottom_safe_y = env.height - 90
hybrid_assist_enabled = True

model_path = Path(__file__).resolve().parent / "model.pth"
model_available = model_path.exists()
ai_enabled = model_available

if model_available:
    agent.model.load_state_dict(torch.load(model_path, map_location="cpu"))
    agent.epsilon = 0
    print("Model loaded. Press M for manual mode, A for AI mode, S safety toggle, H hybrid toggle.")
else:
    print("No model.pth found. Starting manual mode (press SPACE to flap).")

state = env.reset()
env.render()
done = False
running = True
manual_flap = False

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            manual_flap = True
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
            ai_enabled = False
            print("Switched to manual mode.")
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_a and model_available:
            ai_enabled = True
            print("Switched to AI mode.")
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
            ai_safety_enabled = not ai_safety_enabled
            print(f"AI safety {'ON' if ai_safety_enabled else 'OFF'}.")
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_h:
            hybrid_assist_enabled = not hybrid_assist_enabled
            print(f"Hybrid assist {'ON' if hybrid_assist_enabled else 'OFF'}.")
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r and done:
            state = env.reset()
            done = False
            manual_flap = False

    if not done:
        if ai_enabled:
            action = agent.act(state)

            if hybrid_assist_enabled:
                gap_center = env.pipe_gap_y
                # Keep bird close to pipe-gap center with a tighter control band.
                if env.bird_y > gap_center + 8:
                    action = 1
                elif env.bird_y < gap_center - 8:
                    action = 0

            if ai_safety_enabled:
                pipe_gap_top = env.pipe_gap_y - env.gap_size // 2
                near_pipe = (env.pipe_x - env.bird_x) < 120

                if env.bird_y < top_safe_y:
                    action = 0
                elif near_pipe and env.bird_y < (pipe_gap_top + 12):
                    action = 0
                elif env.bird_y > bottom_safe_y and env.velocity > 0:
                    action = 1
        else:
            action = 1 if manual_flap else 0
            manual_flap = False

        state, reward, done, info = env.step(action)
        print(f"Y: {env.bird_y:.2f}, Pipe X: {env.pipe_x}, Reward: {reward:.2f}, Score: {info['score']}")

    env.render()

    if done and env.screen is not None:
        game_over_surface = font.render("Game Over - Press R to Retry", True, (200, 30, 30))
        env.screen.blit(game_over_surface, (35, 220))
        pygame.display.flip()

    time.sleep(0.05)

env.close()