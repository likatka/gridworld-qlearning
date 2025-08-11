import numpy as np

class GridWorld:
    def __init__(self, size=(5, 5), start=(0, 0), goal=(4, 4)):
        self.size = size
        self.start = start
        self.goal = goal
        self.reset()

    def reset(self):
        self.agent_pos = self.start
        return self.agent_pos

    def step(self, action):
        x, y = self.agent_pos
        if action == 0:    # nahoru
            x = max(x - 1, 0)
        elif action == 1:  # dolů
            x = min(x + 1, self.size[0] - 1)
        elif action == 2:  # vlevo
            y = max(y - 1, 0)
        elif action == 3:  # vpravo
            y = min(y + 1, self.size[1] - 1)

        self.agent_pos = (x, y)
        reward = 5 if self.agent_pos == self.goal else -0.1
        done = self.agent_pos == self.goal
        return self.agent_pos, reward, done
