import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt

from snake_env import SnakeEnv
from dqn_model import DQN

env = SnakeEnv()

model = DQN()
target_model = DQN()
target_model.load_state_dict(model.state_dict())
target_model.eval()

optimizer = optim.Adam(model.parameters(), lr=0.0005)
loss_fn = nn.MSELoss()

memory = deque(maxlen=10000)

gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.990
epsilon_min = 0.01

episodes = 500
batch_size = 32

reward_history = []

def choose_action(state):
    if random.random() < epsilon:
        return random.randint(0, 3)
    else:
        with torch.no_grad():
            return torch.argmax(model(state)).item()

def train_step(batch):
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.stack(states)
    next_states = torch.stack(next_states)

    actions = torch.tensor(actions, dtype=torch.long)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    dones = torch.tensor(dones, dtype=torch.float32)

    q_values = model(states)
    current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze()

    with torch.no_grad():
        next_q = target_model(next_states)
        max_next_q = torch.max(next_q, dim=1)[0]

    target = rewards + gamma * max_next_q * (1 - dones)

    loss = loss_fn(current_q, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

for episode in range(episodes):
    state = torch.FloatTensor(env.reset())
    total_reward = 0

    for _ in range(300):  # increased steps
        action = choose_action(state)

        next_state, reward, done = env.step(action)
        next_state = torch.FloatTensor(next_state)

        memory.append((state, action, reward, next_state, done))

        state = next_state
        total_reward += reward

        if len(memory) > batch_size:
            batch = random.sample(memory, batch_size)
            train_step(batch)

        if done:
            break

    reward_history.append(total_reward)

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if episode % 10 == 0:
        target_model.load_state_dict(model.state_dict())

    print(f"Episode {episode+1}, Reward: {total_reward}, Epsilon: {epsilon:.3f}")

# SAVE MODEL
torch.save(model.state_dict(), "snake_model.pth")

# PLOT
plt.plot(reward_history)
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("Training Progress")
plt.show()