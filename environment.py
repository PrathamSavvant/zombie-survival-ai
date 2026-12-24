"""The original turn-based Zombie Survival reinforcement learning environment."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ZombieSurvivalEnv(gym.Env):
    SIZE = 7
    START = (6, 0)
    ZOMBIE_START = (0, 0)
    SAFE_ZONE = (0, 6)
    WALLS = frozenset({(1, 1), (1, 2), (2, 4), (3, 4), (4, 1), (4, 2), (5, 4)})
    SUPPLIES = ((5, 1), (2, 5))
    DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # Up, down, left, right
    MAX_STEPS = 60

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(len(self.DIRECTIONS))
        # Survivor row/column, zombie row/column, supply mask, zombie movement phase.
        self.observation_space = spaces.MultiDiscrete(
            [self.SIZE, self.SIZE, self.SIZE, self.SIZE, 2 ** len(self.SUPPLIES), 2]
        )

    def _observation(self):
        return np.array(
            [*self.survivor, *self.zombie, self.supply_mask, self.turn % 2],
            dtype=np.int64,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.survivor = tuple(options.get("start", self.START))
        self.zombie = tuple(options.get("zombie_start", self.ZOMBIE_START))
        for tile in (self.survivor, self.zombie):
            if len(tile) != 2 or not all(0 <= value < self.SIZE for value in tile) or tile in self.WALLS:
                raise ValueError(f"Invalid spawn location: {tile}")
        if self.survivor == self.zombie or self.survivor == self.SAFE_ZONE:
            raise ValueError("The survivor must start away from the zombie and safe zone.")
        self.supply_mask = (1 << len(self.SUPPLIES)) - 1
        self.turn = 0
        self.score = 0
        self.finished = False
        return self._observation(), {"score": self.score, "event": "Explore the city"}

    def model_step(self, state, action):
        """Calculate a transition from an arbitrary state on a fresh planning environment."""
        self.survivor = tuple(state[:2])
        self.zombie = tuple(state[2:4])
        self.supply_mask, self.turn = int(state[4]), int(state[5])
        self.score = 0
        self.finished = False
        next_state, reward, terminated, _, _ = self.step(action)
        return tuple(next_state), reward, terminated

    def _move(self, position, action):
        row, col = position
        dr, dc = self.DIRECTIONS[action]
        target = (row + dr, col + dc)
        inside = 0 <= target[0] < self.SIZE and 0 <= target[1] < self.SIZE
        if inside and target not in self.WALLS:
            return target
        return position

    def _move_zombie(self):
        """Choose the legal neighbouring tile closest to the survivor (Manhattan distance)."""
        candidates = [self._move(self.zombie, action) for action in range(4)]
        row, col = self.survivor
        self.zombie = min(
            [self.zombie, *candidates],
            key=lambda tile: abs(tile[0] - row) + abs(tile[1] - col),
        )

    def step(self, action):
        if self.finished:
            raise RuntimeError("The episode has ended. Call reset() to start again.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.turn += 1
        reward = -1
        event = "Moved"
        previous = self.survivor
        self.survivor = self._move(self.survivor, int(action))
        if self.survivor == previous:
            event = "Blocked by a wall or edge"

        # A zombie moves every second action, allowing the survivor to outrun it.
        if self.survivor != self.zombie and self.turn % 2 == 0:
            self._move_zombie()

        terminated = False
        if self.survivor == self.zombie:
            reward -= 100
            event = "Caught by a zombie"
            terminated = True
        elif self.survivor == self.SAFE_ZONE:
            reward += 100
            event = "Escaped to the safe zone!"
            terminated = True
        else:
            for index, tile in enumerate(self.SUPPLIES):
                available = self.supply_mask & (1 << index)
                if self.survivor == tile and available:
                    self.supply_mask &= ~(1 << index)
                    reward += 20
                    event = "Collected supplies"

        truncated = self.turn >= self.MAX_STEPS and not terminated
        if truncated:
            event = "Out of time"
        self.finished = terminated or truncated
        self.score += reward
        info = {"score": self.score, "event": event, "turn": self.turn}
        return self._observation(), reward, terminated, truncated, info
