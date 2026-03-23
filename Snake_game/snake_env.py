import numpy as np
import random

class SnakeEnv:
    def __init__(self, size=10):
        self.size = size
        self.reset()

    def reset(self):
        self.snake = [(5, 5)]
        self.direction = (0, 1)
        self.food = self._place_food()
        self.done = False
        self.score = 0

        head = self.snake[0]
        self.prev_distance = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])

        return self._get_state()

    def _place_food(self):
        while True:
            pos = (random.randint(0, self.size-1), random.randint(0, self.size-1))
            if pos not in self.snake:
                return pos

    def _get_state(self):
        head = self.snake[0]


        def is_collision(pos):
            return (
                pos[0] < 0 or pos[0] >= self.size or
                pos[1] < 0 or pos[1] >= self.size or
                pos in self.snake
            )

        danger_up = is_collision((head[0] - 1, head[1]))
        danger_down = is_collision((head[0] + 1, head[1]))
        danger_left = is_collision((head[0], head[1] - 1))
        danger_right = is_collision((head[0], head[1] + 1))

        food_dx = (self.food[0] - head[0]) / self.size
        food_dy = (self.food[1] - head[1]) / self.size

        return np.array([
            danger_up, danger_down, danger_left, danger_right,
            food_dx, food_dy
        ], dtype=np.float32)

    def step(self, action):
        directions = [(-1,0),(1,0),(0,-1),(0,1)]
        self.direction = directions[action]

        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])

        # COLLISION
        if (
            new_head[0] < 0 or new_head[0] >= self.size or
            new_head[1] < 0 or new_head[1] >= self.size or
            new_head in self.snake
        ):
            return self._get_state(), -20, True

        self.snake.insert(0, new_head)

        # FOOD EATEN 🍎
        if new_head == self.food:
            self.score += 1
            reward = 30 + self.score * 2  # increasing reward
            self.food = self._place_food()

            # reset distance
            self.prev_distance = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])

        else:
            self.snake.pop()

            new_distance = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])

            if new_distance < self.prev_distance:
                reward = 1
            else:
                reward = -1

            self.prev_distance = new_distance

            # survival reward
            reward += 0.2

        return self._get_state(), reward, False