"""Evaluate the trained survivors and plot their learning curves."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classical import ARTIFACTS, evaluate
from policies import available_agents, load_policy


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    results = {}
    for agent in available_agents()[1:]:
        results[agent] = evaluate(load_policy(agent), episodes=30)
        print(f"{agent:<12} {results[agent]}", flush=True)
    (ARTIFACTS / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (ARTIFACTS / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["agent", "win_rate", "score", "turns", "supplies"])
        writer.writeheader()
        writer.writerows({"agent": name, **metrics} for name, metrics in results.items())

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    names = list(results)
    scores = [results[name]["score"] for name in names]
    colors = ["#267f69" if score >= 0 else "#b64d53" for score in scores]
    left.barh(names, scores, color=colors)
    left.axvline(0, color="#77828c", linewidth=0.8)
    left.set_title("Evaluation on the fixed starting map")
    left.set_xlabel("Mean episode reward")
    for name in names:
        path = ARTIFACTS / f"{name}_scores.npy"
        if path.exists():
            history = np.load(path)
            if len(history) >= 20:
                curve = np.convolve(history, np.ones(20) / 20, mode="valid")
                right.plot(np.arange(19, len(history)), curve, label=name, linewidth=1.3)
    right.set_title("Training reward (20-episode average)")
    right.set_xlabel("Completed training episode")
    right.set_ylabel("Mean reward")
    right.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
