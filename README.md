# Zombie Survival RL Lab

An interactive zombie survival simulator and machine learning laboratory. A survivor collects supplies, evades a pursuing zombie, and escapes to safety. Compare classical reinforcement learning, deep RL, policy optimization, vision, language understanding, synthetic image generation, and small advanced RL experiments in one game setting.

![RL agent benchmark](artifacts/benchmark.png)

![Zombie survival game with CNN detections](artifacts/game_demo.png)

## Quick start

Use Python 3.11. From PowerShell in the repository, create an environment and install dependencies if needed.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The development environment and trained artifacts are already available locally. Run the simulator directly.

```powershell
.\.venv\Scripts\python.exe game.py --agent q
.\.venv\Scripts\python.exe game.py --agent dqn --vision
.\.venv\Scripts\python.exe game.py --agent a2c --gan-sprite
.\.venv\Scripts\python.exe game.py --command "find food and supplies" --vision
```

| Control | Effect |
| --- | --- |
| Arrow keys / WASD | Move while using the human agent |
| Tab | Cycle through available AI agents |
| R | Restart the episode |
| Space | Pause or resume automatic play |
| N | Advance one AI decision |
| Esc | Quit |

Available policies are `human`, `random`, `dp`, `mc`, `sarsa`, `q`, `dqn`, `ddqn`, `reinforce`, `a2c`, and `ppo`. The language interpreter can choose a planning objective of reaching safety, collecting supplies, or avoiding danger. `--command` uses the DP planner with that objective. The game always displays the original game rewards.

## Project components

| File | Implementation |
| --- | --- |
| [environment.py](environment.py) | Gymnasium MDP, state representation, movement, rewards, zombie chase |
| [classical.py](classical.py) | Value iteration, first-visit Monte Carlo, SARSA, Q-learning |
| [deep.py](deep.py) | Dense networks, DQN, Double DQN, REINFORCE, A2C, PPO |
| [language.py](language.py) | CBOW, Skip-Gram, vector similarity, LSTM mission classification |
| [vision.py](vision.py) | CNN spatial segmentation, tile-based object boxes, sprite GAN |
| [advanced.py](advanced.py) | Cooperative joint-action Q-learning and Reptile-style initialization |
| [policies.py](policies.py) | Shared controller interface |
| [game.py](game.py) | Pygame human and AI gameplay, vision overlay and generated zombie sprite |
| [benchmark.py](benchmark.py) | Evaluation, CSV/JSON output and learning curves |
| [EXAM_GUIDE.md](EXAM_GUIDE.md) | Four-unit exam study guide using the code |

## RL environment interface

```python
from environment import ZombieSurvivalEnv

env = ZombieSurvivalEnv()
state, info = env.reset()
next_state, reward, terminated, truncated, info = env.step(0)
```

The state contains survivor row/column, zombie row/column, remaining supply mask and zombie movement phase. Action indices are up (0), down (1), left (2), and right (3). Escape, collision or the external 60-turn limit ends an episode. Rewards are additive: -1 per action, +20 per supply, +100 for escape, -100 for collision.

## Reproduce training and evaluation

```powershell
.\.venv\Scripts\python.exe classical.py --episodes 2500
.\.venv\Scripts\python.exe deep.py --agents ddqn a2c ppo --episodes 400 --updates 220
.\.venv\Scripts\python.exe deep.py --agents dqn reinforce --episodes 900 --updates 900
.\.venv\Scripts\python.exe language.py
.\.venv\Scripts\python.exe vision.py
.\.venv\Scripts\python.exe advanced.py
.\.venv\Scripts\python.exe benchmark.py
```

The benchmark evaluates every saved policy on the same fixed starting map. Random exploration is disabled during evaluation. The greedy policies typically repeat the same trajectory, so the results measure performance on that scenario. Neural training selects a checkpoint using greedy performance on the starting scenario. Different hardware may produce different results.

The CNN receives compact RGB tile observations generated from the game world and learns spatial segmentation on generated scenes. The LSTM recognizes a limited synthetic command vocabulary. The GAN learns a small grayscale sprite. All datasets are generated locally.

## Visual outputs

![CNN segmentation comparison](artifacts/vision_demo.png)

![GAN sprite gallery](artifacts/gan_gallery.png)

The meta-learning and MARL experiments use small scenarios in the same survival setting. Their metrics and cooperative trajectory are in `artifacts/advanced.json`. The exam guide covers architectural and theoretical topics including A3C, MCTS, POMDPs, large-scale object detectors and attention.
