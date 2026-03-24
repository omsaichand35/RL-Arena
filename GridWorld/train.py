from env import Env
from model import Agent
import torch

env = Env()
agent = Agent(state_dim=4, action_dim=4)

episodes = 300

for ep in range(episodes):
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

    if ep % 10 == 0:
        agent.update_target()

    print(f"Episode {ep}, Reward: {total_reward}, Epsilon: {agent.epsilon:.3f}")

torch.save(agent.model.state_dict(), "model.pth")