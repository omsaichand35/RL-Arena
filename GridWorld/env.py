import numpy as np

class Env:
    def __init__(self, size=100):
        self.size = size
        self.reset()

    def reset(self):
        self.agent = [0, 0]
        self.goal = [self.size - 1, self.size - 1]
        self.done = False
        return self.get_state()

    def get_state(self):
        return np.array([
            self.agent[0] / self.size,
            self.agent[1] / self.size,
            self.goal[0] / self.size,
            self.goal[1] / self.size
        ], dtype=np.float32)

    def step(self, action):
        # 0=up, 1=down, 2=left, 3=right
        if action == 0:
            self.agent[0] -= 1
        elif action == 1:
            self.agent[0] += 1
        elif action == 2:
            self.agent[1] -= 1
        elif action == 3:
            self.agent[1] += 1

        # stay in bounds
        self.agent[0] = max(0, min(self.size - 1, self.agent[0]))
        self.agent[1] = max(0, min(self.size - 1, self.agent[1]))

        reward = -1
        self.done = False

        if self.agent == self.goal:
            reward = 10
            self.done = True

        return self.get_state(), reward, self.done, {}

    def render(self):
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        grid[self.goal[0]][self.goal[1]] = "G"
        grid[self.agent[0]][self.agent[1]] = "A"

        for row in grid:
            print(" ".join(row))
        print()