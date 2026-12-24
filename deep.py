"""Deep Q-learning, policy gradients, A2C and PPO using TensorFlow/Keras."""

import argparse
import os
from collections import deque

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras

from classical import ARTIFACTS, GAMMA, choose_action, evaluate
from environment import ZombieSurvivalEnv


def features(state):
    """Turn the six discrete state fields into normalized neural network inputs."""
    state = np.asarray(state, dtype=np.float32)
    row, col, zombie_row, zombie_col, mask, phase = np.moveaxis(state, -1, 0)
    mask = mask.astype(np.int32)
    return np.stack([
        row / 6, col / 6, zombie_row / 6, zombie_col / 6,
        (mask & 1) != 0, (mask & 2) != 0, phase,
        (zombie_row - row) / 6, (zombie_col - col) / 6,
        (6 - row + col) / 12,
    ], axis=-1).astype(np.float32)


def make_network(actor_critic=False):
    inputs = keras.Input((10,))
    x = keras.layers.Dense(64, activation="relu")(inputs)
    x = keras.layers.Dense(64, activation="relu")(x)
    actions = keras.layers.Dense(4, name="actions")(x)
    if actor_critic:
        value = keras.layers.Dense(1, name="critic")(x)
        return keras.Model(inputs, [actions, value])
    return keras.Model(inputs, actions)


def train_dqn(method, episodes, seed=7):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    env = ZombieSurvivalEnv()
    online = make_network()
    target = keras.models.clone_model(online)
    target.set_weights(online.get_weights())
    optimizer = keras.optimizers.Adam(0.001)
    replay = deque(maxlen=30000)
    scores, steps = [], 0
    best_result = (-1, -np.inf)
    best_weights = online.get_weights()

    @tf.function(reduce_retracing=True)
    def update(states, actions, rewards, next_states, terminal):
        future = target(next_states, training=False)
        if method == "ddqn":
            # Double DQN uses the online network for selection and target for evaluation.
            best = tf.argmax(online(next_states, training=False), axis=1, output_type=tf.int32)
            future = tf.gather(future, best, batch_dims=1)
        else:
            future = tf.reduce_max(future, axis=1)
        targets = rewards + GAMMA * (1.0 - terminal) * future
        with tf.GradientTape() as tape:
            chosen = tf.gather(online(states, training=True), actions, batch_dims=1)
            loss = keras.losses.huber(targets, chosen)
        gradients = tape.gradient(loss, online.trainable_variables)
        optimizer.apply_gradients(zip(gradients, online.trainable_variables))
        return loss

    for episode in range(episodes):
        state, _ = env.reset()
        epsilon = max(0.05, 1.0 - episode / (episodes * 0.7))
        while True:
            encoded = features(state)
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                action = choose_action(online(encoded[None], training=False).numpy()[0], rng)
            next_state, reward, terminated, truncated, info = env.step(action)
            replay.append((encoded, action, reward / 100, features(next_state), float(terminated)))
            steps += 1
            if len(replay) >= 64 and steps % 4 == 0:
                items = [replay[i] for i in rng.choice(len(replay), 64, replace=False)]
                states, actions, rewards, next_states, terminal = map(np.asarray, zip(*items))
                update(states, actions.astype(np.int32), rewards.astype(np.float32),
                       next_states, terminal.astype(np.float32))
            if steps % 200 == 0:
                target.set_weights(online.get_weights())
            if terminated or truncated:
                break
            state = next_state
        scores.append(info["score"])
        if (episode + 1) % 25 == 0 or episode + 1 == episodes:
            metrics = evaluate(neural_policy(online), episodes=1)
            result = (metrics["win_rate"], metrics["score"])
            if result > best_result:
                best_result, best_weights = result, online.get_weights()
    online.set_weights(best_weights)
    return online, scores


def train_policy(method, updates, seed=7):
    """REINFORCE uses full returns; A2C/PPO use parallel rollout advantage estimates."""
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_network(actor_critic=method != "reinforce")
    optimizer = keras.optimizers.Adam(0.001)
    count = 1 if method == "reinforce" else 8
    environments = [ZombieSurvivalEnv() for _ in range(count)]
    states = np.array([env.reset()[0] for env in environments])
    scores = []
    best_result = (-1, -np.inf)
    best_weights = model.get_weights()
    baseline = 0.0

    @tf.function(reduce_retracing=True)
    def update(states, actions, returns, advantages, previous_log_prob):
        with tf.GradientTape() as tape:
            outputs = model(states, training=True)
            logits = outputs if method == "reinforce" else outputs[0]
            log_probs = tf.nn.log_softmax(logits)
            selected = tf.gather(log_probs, actions, batch_dims=1)
            entropy = -tf.reduce_mean(tf.reduce_sum(tf.exp(log_probs) * log_probs, axis=1))
            if method == "ppo":
                ratio = tf.exp(selected - previous_log_prob)
                clipped = tf.clip_by_value(ratio, 0.8, 1.2)
                policy_loss = -tf.reduce_mean(tf.minimum(ratio * advantages, clipped * advantages))
            else:
                policy_loss = -tf.reduce_mean(selected * advantages)
            loss = policy_loss - 0.01 * entropy
            if method != "reinforce":
                critic_loss = tf.reduce_mean(tf.square(returns - tf.squeeze(outputs[1], axis=1)))
                loss += 0.5 * critic_loss
        gradients = tape.gradient(loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    for iteration in range(updates):
        rollout = []
        limit = 60 if method == "reinforce" else 16
        for _ in range(limit):
            encoded = features(states)
            outputs = model(encoded, training=False)
            logits = outputs if method == "reinforce" else outputs[0]
            values = np.zeros(count, dtype=np.float32) if method == "reinforce" else outputs[1].numpy().ravel()
            probabilities = tf.nn.softmax(logits).numpy()
            actions = np.array([rng.choice(4, p=p / p.sum()) for p in probabilities], dtype=np.int32)
            log_probs = np.log(np.maximum(probabilities[np.arange(count), actions], 1e-8))
            reward, terminal, boundary, actual_next = [], [], [], []
            for i, env in enumerate(environments):
                next_state, points, terminated, truncated, info = env.step(actions[i])
                actual_next.append(next_state)
                reward.append(points / 100)
                terminal.append(terminated)
                boundary.append(terminated or truncated)
                if terminated or truncated:
                    scores.append(info["score"])
                    states[i] = env.reset()[0]
                else:
                    states[i] = next_state
            next_values = np.zeros(count, dtype=np.float32)
            if method != "reinforce":
                next_values = model(features(actual_next), training=False)[1].numpy().ravel()
            rollout.append((encoded, actions, np.array(reward), values, next_values,
                            np.array(terminal), np.array(boundary), log_probs))
            if method == "reinforce" and boundary[0]:
                break

        observations, actions, rewards, values, next_values, terminal, boundary, log_probs = map(np.stack, zip(*rollout))
        advantages = np.zeros_like(rewards, dtype=np.float32)
        running = np.zeros(count, dtype=np.float32)
        for i in reversed(range(len(rollout))):
            delta = rewards[i] + GAMMA * next_values[i] * (~terminal[i]) - values[i]
            decay = 1.0 if method == "reinforce" else 0.95
            running = delta + GAMMA * decay * running * (~boundary[i])
            advantages[i] = running
        returns = (advantages + values).ravel().astype(np.float32)
        normalized = advantages.ravel()
        if method == "reinforce":
            # An exponentially averaged baseline from previous episodes reduces variance.
            normalized = normalized - baseline
            baseline = 0.95 * baseline + 0.05 * float(returns.mean())
        else:
            normalized = (normalized - normalized.mean()) / (normalized.std() + 1e-8)
        batch = (observations.reshape(-1, 10), actions.ravel(), returns, normalized, log_probs.ravel())
        for _ in range(4 if method == "ppo" else 1):
            update(*batch)
        if (iteration + 1) % 20 == 0 or iteration + 1 == updates:
            metrics = evaluate(neural_policy(model), episodes=1)
            result = (metrics["win_rate"], metrics["score"])
            if result > best_result:
                best_result, best_weights = result, model.get_weights()
    model.set_weights(best_weights)
    return model, scores


def neural_policy(model):
    def policy(state, rng):
        prediction = model(features(state)[None], training=False)
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        return choose_action(prediction.numpy()[0], rng)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", choices=["dqn", "ddqn", "reinforce", "a2c", "ppo"],
                        default=["dqn", "ddqn", "reinforce", "a2c", "ppo"])
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--updates", type=int, default=250)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    for method in args.agents:
        print(f"Training {method}...", flush=True)
        if method in ("dqn", "ddqn"):
            model, scores = train_dqn(method, args.episodes)
        else:
            model, scores = train_policy(method, args.updates)
        model.save(ARTIFACTS / f"{method}.keras")
        np.save(ARTIFACTS / f"{method}_scores.npy", scores)
        print(method, evaluate(neural_policy(model), episodes=5), flush=True)


if __name__ == "__main__":
    main()
