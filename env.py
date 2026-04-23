import numpy as np

class GridWorld:
    def __init__(self, size=10):
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.state = self.start

        # 🔴 trap states (make problem harder)
        self.traps = [(5,5), (6,5), (5,6)]

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, state, action):
        x, y = state

        if action == 0:   # up
            x = max(x - 1, 0)
        elif action == 1: # down
            x = min(x + 1, self.size - 1)
        elif action == 2: # left
            y = max(y - 1, 0)
        elif action == 3: # right
            y = min(y + 1, self.size - 1)

        next_state = (x, y)

        reward = -0.01
        done = False

        # 🔴 trap penalty
        if next_state in self.traps:
            reward = -1.0

        # goal
        if next_state == self.goal:
            reward = 1.0
            done = True

        return next_state, reward, done

    def get_all_states(self):
        return [(i, j) for i in range(self.size) for j in range(self.size)]

    def get_actions(self):
        return [0, 1, 2, 3]