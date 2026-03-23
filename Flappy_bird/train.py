from FlappybirdEnv import FlappyBirdEnv
from model import Agent
import torch
from pathlib import Path

env = FlappyBirdEnv()
agent = Agent(state_dim=5, action_dim=2)

episodes = 500

for episode in range(episodes):
    state = env.reset()
    total_reward = 0

    done = False
    while not done:
        action = agent.act(state)
        next_state, reward, done, _ = env.step(action)

        agent.store(state, action, reward, next_state, done)
        agent.train()

        state = next_state
        total_reward += reward

    if episode % 10 == 0:
        agent.update_target()

    agent.decay_epsilon()

    print(f"Episode: {episode}, Reward: {total_reward}. Epsilon: {agent.epsilon}")

model_path = Path(__file__).resolve().parent / "model.pth"
torch.save(agent.model.state_dict(), model_path)