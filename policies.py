"""Load trained policies through one interface used by the game and benchmark."""

import numpy as np

from classical import ARTIFACTS, choose_action, value_iteration


TABULAR = ("dp", "mc", "sarsa", "q")
NEURAL = ("dqn", "ddqn", "reinforce", "a2c", "ppo")
AGENTS = ("human", "random", *TABULAR, *NEURAL)


def available_agents():
    agents = ["human", "random"]
    agents += [name for name in TABULAR if (ARTIFACTS / f"{name}.npy").exists()]
    agents += [name for name in NEURAL if (ARTIFACTS / f"{name}.keras").exists()]
    return agents


def load_policy(name, mission="balanced"):
    if name == "human":
        return None
    if name == "random":
        return lambda state, rng: int(rng.integers(4))
    if name == "dp" and mission != "balanced":
        table, _, _ = value_iteration(mission)
        return lambda state, rng: choose_action(table[tuple(state)], rng)
    if name in TABULAR:
        table = np.load(ARTIFACTS / f"{name}.npy")
        return lambda state, rng: choose_action(table[tuple(state)], rng)
    if name in NEURAL:
        from deep import keras, neural_policy
        model = keras.models.load_model(ARTIFACTS / f"{name}.keras", compile=False)
        return neural_policy(model)
    raise ValueError(f"Unknown policy: {name}")
