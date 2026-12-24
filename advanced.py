"""Small MARL and Reptile-style meta-learning experiments in the survival setting."""

import json
from collections import defaultdict

import numpy as np

from classical import ARTIFACTS, SHAPE, choose_action, evaluate, train_tabular


class CooperativeCity:
    """Both survivors must escape while sharing one enemy and a team reward."""

    START = ((3, 0), (3, 3), (0, 1), 0)
    GOALS = ((0, 0), (0, 3))
    MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))

    @staticmethod
    def distance(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def move(self, position, action):
        delta = self.MOVES[action]
        result = tuple(a + b for a, b in zip(position, delta))
        return result if all(0 <= value < 4 for value in result) else position

    def step(self, state, joint_action):
        first, second, zombie, parity = state
        actions = divmod(joint_action, 5)
        survivors = tuple(position if position == goal else self.move(position, action)
                          for position, goal, action in zip((first, second), self.GOALS, actions))
        active = [position for position, goal in zip(survivors, self.GOALS) if position != goal]
        caught = any(position == zombie for position in active)
        if parity == 1 and active and not caught:
            candidates = [self.move(zombie, action) for action in range(5)]
            zombie = min(candidates, key=lambda tile: min(self.distance(tile, survivor) for survivor in active))
            caught = any(position == zombie for position in active)
        won = not active
        reward = -101 if caught else 99 if won else -1
        return (*survivors, zombie, 1 - parity), reward, caught or won, won


def cooperative_experiment(episodes=6500, seed=7):
    rng = np.random.default_rng(seed)
    city = CooperativeCity()
    joint_values = defaultdict(lambda: np.zeros(25, dtype=np.float32))
    for episode in range(episodes):
        state = city.START
        epsilon = max(0.05, 1 - episode / (episodes * 0.75))
        for _ in range(20):
            values = joint_values[state]
            if rng.random() < epsilon:
                action = int(rng.integers(25))
            else:
                action = int(rng.choice(np.flatnonzero(values == values.max())))
            following, reward, terminal, won = city.step(state, action)
            future = 0 if terminal else joint_values[following].max()
            values[action] += 0.2 * (reward + 0.95 * future - values[action])
            if terminal:
                break
            state = following
    state = city.START
    trace = [{"survivors": list(state[:2]), "zombie": state[2]}]
    total = 0
    for _ in range(20):
        action = int(np.argmax(joint_values[state]))
        state, reward, done, won = city.step(state, action)
        trace.append({"survivors": list(state[:2]), "zombie": state[2]})
        total += reward
        if done:
            break
    print(f"Cooperative MARL: escaped together={won}, team score={total}")
    return {"escaped_together": won, "team_score": total, "trace": trace}


def meta_experiment(seed=7):
    """Learn a shared initialization with Reptile-style outer updates across spawn tasks."""
    rng = np.random.default_rng(seed)
    tasks = [{"start": (6, 0), "zombie_start": (0, 0)},
             {"start": (6, 3), "zombie_start": (0, 0)},
             {"start": (6, 5), "zombie_start": (1, 0)}]
    held_out = {"start": (6, 2), "zombie_start": (1, 0)}
    initialization = np.zeros(SHAPE, dtype=np.float32)
    for _ in range(30):
        task = tasks[int(rng.integers(len(tasks)))]
        adapted, _ = train_tabular("q", 90, seed=int(rng.integers(100000)),
                                   initial_q=initialization, reset_options=task)
        # Reptile-like meta update: move initialization toward task-adapted parameters.
        initialization += 0.3 * (adapted - initialization)
    scratch, _ = train_tabular("q", 75, seed=seed, reset_options=held_out)
    adapted, _ = train_tabular("q", 75, seed=seed, initial_q=initialization, reset_options=held_out)
    result = {}
    for name, table in (("scratch", scratch), ("meta_initialized", adapted)):
        result[name] = evaluate(lambda state, random: choose_action(table[tuple(state)], random),
                                episodes=10, reset_options=held_out)
    print("Meta-learning held-out spawn task:", result)
    return result


if __name__ == "__main__":
    ARTIFACTS.mkdir(exist_ok=True)
    results = {"marl": cooperative_experiment(), "meta_learning": meta_experiment()}
    (ARTIFACTS / "advanced.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
