"""Tabular reinforcement learning and model-based planning for the survival city."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from environment import ZombieSurvivalEnv


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
GAMMA = 0.97
SHAPE = (7, 7, 7, 7, 4, 2, 4)


def choose_action(values, rng, epsilon=0.0):
    if rng.random() < epsilon:
        return int(rng.integers(4))
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


def build_model():
    """Enumerate states reachable from the starting situation, using known game rules."""
    env = ZombieSurvivalEnv()
    start, _ = env.reset()
    states = [tuple(start)]
    index = {states[0]: 0}
    queue = deque(states)
    transitions = []
    while queue:
        state = queue.popleft()
        row = []
        for action in range(4):
            next_state, reward, done = env.model_step(state, action)
            if not done and next_state not in index:
                index[next_state] = len(states)
                states.append(next_state)
                queue.append(next_state)
            row.append((next_state, reward, done))
        transitions.append(row)
    return states, index, transitions


def value_iteration(mission="balanced", gamma=GAMMA):
    """Bellman optimality backups: Q(s,a) = r + gamma V(s')."""
    states, index, transitions = build_model()
    next_indices = np.zeros((len(states), 4), dtype=int)
    rewards = np.zeros_like(next_indices, dtype=float)
    ongoing = np.zeros_like(next_indices, dtype=bool)
    for i, row in enumerate(transitions):
        for action, (next_state, reward, done) in enumerate(row):
            next_indices[i, action] = index.get(next_state, 0)
            ongoing[i, action] = not done
            if mission == "escape" and reward == 19:
                reward = -1
            elif mission == "avoid" and not done:
                distance = abs(next_state[0] - next_state[2]) + abs(next_state[1] - next_state[3])
                reward -= 3 * max(0, 3 - distance)
            rewards[i, action] = reward

    values = np.zeros(len(states))
    for iteration in range(1000):
        q = rewards + gamma * values[next_indices] * ongoing
        updated = q.max(axis=1)
        if np.max(np.abs(updated - values)) < 1e-7:
            break
        values = updated

    table = np.zeros(SHAPE, dtype=np.float32)
    table[tuple(np.array(states).T)] = q
    return table, iteration + 1, len(states)


def train_tabular(method, episodes, seed=7, alpha=0.15, initial_q=None, reset_options=None):
    """First-visit Monte Carlo control, SARSA, and off-policy Q-learning."""
    env = ZombieSurvivalEnv()
    rng = np.random.default_rng(seed)
    q = np.zeros(SHAPE, dtype=np.float32) if initial_q is None else initial_q.copy()
    visits = np.zeros(SHAPE, dtype=np.int32)
    scores = []
    for episode in range(episodes):
        state, _ = env.reset(options=reset_options)
        state = tuple(state)
        epsilon = max(0.05, 1.0 - episode / (episodes * 0.7))
        action = choose_action(q[state], rng, epsilon)
        trajectory = []

        while True:
            observed, reward, terminated, truncated, info = env.step(action)
            next_state = tuple(observed)
            next_action = choose_action(q[next_state], rng, epsilon)
            key = (*state, action)
            if method == "mc":
                trajectory.append((key, reward))
            else:
                # SARSA evaluates the action actually chosen; Q-learning uses the greedy target.
                future = q[next_state][next_action] if method == "sarsa" else q[next_state].max()
                target = reward + GAMMA * future * (not terminated)
                q[key] += alpha * (target - q[key])
            if terminated or truncated:
                break
            state, action = next_state, next_action

        if method == "mc":
            returns = np.zeros(len(trajectory))
            total = 0.0
            for i in reversed(range(len(trajectory))):
                total = trajectory[i][1] + GAMMA * total
                returns[i] = total
            seen = set()
            for (key, _), total in zip(trajectory, returns):
                if key not in seen:
                    visits[key] += 1
                    q[key] += (total - q[key]) / visits[key]
                    seen.add(key)
        scores.append(info["score"])
    return q, scores


def evaluate(policy, episodes=30, seed=42, reset_options=None):
    """Evaluate without exploration using a shared, seeded environment."""
    env = ZombieSurvivalEnv()
    rng = np.random.default_rng(seed)
    scores, turns, supplies = [], [], []
    wins = 0
    for _ in range(episodes):
        state, _ = env.reset(options=reset_options)
        while True:
            state, _, terminated, truncated, info = env.step(policy(state, rng))
            if terminated or truncated:
                break
        wins += env.survivor == env.SAFE_ZONE and env.survivor != env.zombie
        scores.append(info["score"])
        turns.append(env.turn)
        supplies.append(len(env.SUPPLIES) - int(env.supply_mask).bit_count())
    return {"win_rate": wins / episodes, "score": float(np.mean(scores)),
            "turns": float(np.mean(turns)), "supplies": float(np.mean(supplies))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1800)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    table, iterations, states = value_iteration()
    np.save(ARTIFACTS / "dp.npy", table)
    print(f"DP: {states} reachable states; {iterations} Bellman sweeps")
    for method in ("mc", "sarsa", "q"):
        table, scores = train_tabular(method, args.episodes)
        np.save(ARTIFACTS / f"{method}.npy", table)
        np.save(ARTIFACTS / f"{method}_scores.npy", scores)
        print(method, evaluate(lambda state, rng: choose_action(table[tuple(state)], rng)))


if __name__ == "__main__":
    main()
