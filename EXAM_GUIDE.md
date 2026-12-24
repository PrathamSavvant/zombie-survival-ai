# RLDL exam guide — Zombie Survival RL Lab

Both supplied end-sem papers (December 2024 and December 2025–January 2026) have five short answers worth 25 marks in total and one 12.5-mark question from each unit. Practice the high-priority questions at the end of this guide. The game's components provide examples for their theory and mathematics.

## Unit 1 — Reinforcement learning fundamentals

### RL framework and MDP

The survivor is the **agent**, the city is the **environment**, and its observation is the state. An **action** is one of four movements. The **reward** is immediate feedback, while the **return** is the discounted sum of rewards. The **policy** specifies which action to select. An **episode** is one survival attempt.

`[6,0,0,0,3,0]` encodes the initial survivor position, zombie position, two available supplies (bit mask `11`) and zombie movement phase. `reset()` initializes an episode. `step(action)` executes a turn, determines the reward, and returns the observation and termination/truncation flags.

The MDP tuple is `(S,A,P,R,γ)`. `S` is the state space, `A` the action space, `P(s'|s,a)` the transition probability, `R(s,a,s')` the reward function, and `γ` the discount factor. The Markov property holds when the current state and action determine the distribution of the next state. The game tracks supply availability and movement phase because both affect future dynamics. The time limit truncates episodes externally.

**Implementation** in [environment.py](environment.py), `reset`, `step`, `model_step`.

### Return, policy, value functions and Bellman equations

`G_t = r_(t+1) + γr_(t+2) + γ²r_(t+3) + ...` is the discounted return. Discounting makes distant rewards less valuable. A deterministic policy selects a particular action and a stochastic policy assigns probabilities.

- `Vπ(s) = Eπ[G_t | S_t=s]` is the value of being in a state.
- `Qπ(s,a) = Eπ[G_t | S_t=s,A_t=a]` is the value of taking an action and then following the policy.
- `Vπ(s) = Σ_a π(a|s) Qπ(s,a)` is the policy-weighted average action value.

The Bellman expectation state-value equation is `Vπ(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)[R(s,a,s') + γVπ(s')]`. The action-value equation is `Qπ(s,a) = Σ_s' P(s'|s,a)[R(s,a,s') + γΣ_a' π(a'|s') Qπ(s',a')]`.

The Bellman optimality equation is `Q*(s,a) = Σ_s' P(s'|s,a)[R(s,a,s') + γmax_a' Q*(s',a')]`, with `V*(s) = max_a Σ_s' P(s'|s,a)[R(s,a,s') + γV*(s')] = max_a Q*(s,a)`.

To derive these equations, split the return into its first reward and remaining return, then condition on the current state, action and next state using the law of total expectation. The optimality form follows by maximizing the expected action values. These relations enable iterative planning and learning.

If a move costs 1 and the estimated next-state value is 80 at γ=0.9, the Bellman target is `−1 + 0.9×80 = 71`. With current estimate 50 and α=0.1, a TD update gives `50 + 0.1×(71−50) = 52.1`.

### DP, Monte Carlo and TD learning

| Method | Core idea | Game application |
| --- | --- | --- |
| Dynamic Programming | Expected backups using a known model | Enumerate reachable states and calculate an optimal policy |
| Monte Carlo | Return observed after a complete episode | Average first-visit state-action returns |
| TD | Bootstrap from estimated future value after each transition | SARSA and Q-learning update during gameplay |

DP relies on optimal substructure and overlapping subproblems. Policy iteration alternates evaluation and improvement. Value iteration repeatedly applies Bellman optimality backups. MC needs sampled experience and full episodes to observe returns. MC can have high variance, while TD can introduce bias due to bootstrapping.

TD(0) prediction uses `V(s) ← V(s) + α[r + γV(s') − V(s)]`. SARSA uses `Q(s,a) ← Q(s,a) + α[r + γQ(s',a') − Q(s,a)]`, learning on-policy. Q-learning uses `max_a' Q(s',a')` instead, learning off-policy. Terminal transitions have zero future bootstrap.

Exploration tries unfamiliar actions. Exploitation uses the best-known actions. Epsilon-greedy selects a random action with probability ε and a greedy action otherwise. Epsilon decreases during learning.

**Implementation** in [classical.py](classical.py), `value_iteration`, `train_tabular`, `choose_action`.

### Deep Q-Networks

DQN uses a neural network `Q(s,a;θ)` to estimate action values. The target is `y = r + γmax_a' Q_target(s',a')`, with zero future value after true termination. Regression loss compares the prediction with this target.

- Experience replay stores transitions and samples random batches to reuse data and reduce correlations.
- The target network changes less frequently than the online network to stabilize targets.
- Double DQN selects an action using the online network and evaluates it using the target network, reducing maximization overestimation.
- Dueling DQN separates state-value and advantage streams. Prioritized replay samples more informative transitions, commonly according to TD error.

The project implements DQN and Double DQN, with standard replay and a target network. Dueling DQN and prioritized replay are theory extensions.

**Implementation** in [deep.py](deep.py), `features`, `make_network`, `train_dqn`.

TensorFlow provides tensor computation, automatic differentiation, optimized execution, accelerators and tools for custom RL training loops. Keras provides high-level layers, model architectures, losses, optimizers, and model saving/loading. Gymnasium standardizes agent/environment interaction, and NumPy provides the tabular mathematics. Training metadata is information describing an experiment, such as algorithm, seed, episode count and model settings.

## Unit 2 — Advanced reinforcement learning

### Policy optimization, REINFORCE and Actor-Critic

Value-based methods learn values used for action selection. Policy-based methods directly learn policy probabilities `πθ(a|s)`. The policy objective `J(θ)` is expected return. Policy-gradient ascent follows `θ ← θ + α∇J(θ)`.

REINFORCE uses the full sampled return, with a gradient estimator `Σ_t ∇θ log πθ(a_t|s_t) G_t`. Actions preceding successful escapes should become more probable. The project uses a running baseline to reduce variance and optimizes the negative policy objective with gradient descent.

The actor selects actions. The critic evaluates the current state or state-action pair. The advantage `A(s,a)=Q(s,a)−V(s)` compares a particular action with the average action value. A one-step advantage estimate uses `δ = r + γV(s')−V(s)`. The actor minimizes negative advantage-weighted log probability, and the critic minimizes value prediction loss.

| Method | Working mechanism |
| --- | --- |
| A2C | Workers collect experiences in parallel, then update the shared actor/critic synchronously |
| A3C | Independent workers asynchronously apply local gradients to shared parameters |
| PPO | Clips the probability ratio to limit policy updates |
| TRPO | Restricts policy changes through a trust-region constraint, commonly KL divergence |
| DDPG | Deterministic actor and critic for continuous actions |

The A2C implementation uses eight independent city copies and synchronizes updates after sixteen rollout steps. PPO updates the collected batch four times using a clipped ratio of 0.8–1.2. A3C, TRPO and DDPG are theory topics.

**Implementation** in [deep.py](deep.py), `train_policy`, `make_network`.

### Model-based RL, meta-learning, MARL and POMDP

Model-based RL uses a known or learned transition/reward model to plan ahead. Our DP solver predicts the consequences of every action and solves the Bellman equations. Model-free methods such as Q-learning and DQN learn from experience. Model-based methods can improve sample efficiency and suffer from inaccurate models or expensive planning. MCTS explores a search tree through simulations. Model predictive control plans over a finite horizon.

Meta-learning learns a starting point that adapts rapidly across tasks. MAML optimizes initial parameters through inner and outer gradient steps. Reptile moves initialization parameters toward task-adapted parameters. The project's tabular Reptile-style experiment trains temporary Q-tables in different spawn scenarios and updates a shared initialization. It then compares Q-learning starting from this initialization with learning from zero on a held-out spawn task.

Multi-agent RL allows multiple agents to cooperate or compete in a shared environment. In the cooperative city, two survivors learn joint actions and share a team reward when both escape. The example uses centralized joint control. Non-stationarity and credit assignment are major challenges. Centralized training with decentralized execution uses centralized information in training and separate action decisions during execution.

POMDPs model situations where the underlying state is only partially observable. A survivor seeing only nearby tiles might maintain a belief about a hidden zombie. Recurrent networks can support memory.

**Implementation** in [advanced.py](advanced.py), `CooperativeCity`, `meta_experiment`, `cooperative_experiment`.

## Unit 3 — Deep learning

### Neural networks, perceptron and activations

A perceptron computes `z=Σ_i w_i x_i+b` and applies an activation `f(z)`. A network has input, hidden and output layers. The game's multilayer perceptron processes normalized state features using two 64-unit hidden layers and outputs four action values or policy logits. The Actor-Critic model adds a state-value output. A deep network learns progressively useful features.

| Activation | Formula / behavior | Typical application |
| --- | --- | --- |
| Sigmoid | `1/(1+exp(-z))`, range 0–1 | Binary probability, LSTM gates |
| Tanh | Range -1 to 1 | Recurrent hidden states |
| ReLU | `max(0,z)` | Hidden dense and convolutional layers |
| Softmax | `exp(z_i)/Σ_j exp(z_j)` | Multiclass or action probabilities |

Sigmoid and tanh can saturate. ReLU handles positive gradients efficiently and may produce inactive neurons for negative inputs.

### Cost function, backpropagation and gradient descent

Training proceeds through a forward pass, loss calculation, gradient calculation through the chain rule, and a weight update. MSE is `Σ(y−ŷ)²/n`. Cross-entropy measures classification error. Huber loss behaves quadratically for small errors and linearly for large errors. DQN uses Huber, the critic uses squared error and classification networks use cross-entropy.

Gradient descent performs `w ← w − η∂L/∂w`. For `L=(w−3)²`, starting `w=1`, gradient `−4`, and η=0.1, the new weight is `1.4`. Backpropagation calculates derivatives for the network layers. `tf.GradientTape` is used to calculate these derivatives in the deep RL models, and Adam applies adaptive updates. Batch, stochastic and mini-batch gradient descent use different quantities of data per update.

Dropout masks activations during training. L1/L2 regularization penalize weights and batch normalization normalizes intermediate activations. These improve generalization or training stability. Transfer learning fine-tunes a pretrained model for a new task. The small project models train locally on generated data.

### CNN architecture and pooling

The vision model processes a 56×56×3 RGB image.

```text
RGB → Conv2D/ReLU → 28×28 max pooling → Conv2D/ReLU
→ 7×7 max pooling → 7×7×6 class logits → spatial labels
```

A convolutional filter slides across local regions and forms a feature map. Pooling reduces spatial dimensions. Max pooling chooses the maximum value and average pooling takes the average. On a 2×2 patch `[1,3;2,6]`, max pooling produces 6 and average pooling produces 3. A classification CNN often flattens features and adds dense prediction layers. The segmentation model retains spatial output. CNN applications include recognition, autonomous vehicles, medical imaging and detection.

### RNN, LSTM and GRU

An RNN processes sequences using an internal hidden state. Standard RNNs have difficulty learning long-range dependencies because gradients can vanish. An LSTM maintains a cell state controlled by forget, input and output gates. The forget gate controls old memory, the input gate controls new information, and the output gate determines the exposed hidden state. The memory update is `c_t=f_t⊙c_(t−1)+i_t⊙c̃_t`, and exposed hidden state is `h_t=o_t⊙tanh(c_t)`. GRU combines some gates for a simpler structure.

The command LSTM reads word sequences and predicts one of three missions. Its architecture is `Embedding → LSTM → Dense(softmax)`.

**Implementation** in [deep.py](deep.py), [vision.py](vision.py), [language.py](language.py).

## Unit 4 — NLP and computer vision applications

### NLP, VSM, CBOW and Skip-Gram

NLP lets computers understand, analyze and generate language. Applications include machine translation, chatbots, sentiment analysis, text classification and search. In the game, a human types “find food and supplies” and the model selects a planning objective.

The Vector Space Model represents language using numerical vectors. One-hot, Bag-of-Words and TF-IDF representations are typically sparse. Word2Vec and GloVe learn dense embeddings. Cosine similarity is `a·b/(||a|| ||b||)`.

| Model | Input | Prediction objective |
| --- | --- | --- |
| CBOW | Nearby context words | Target word |
| Skip-Gram | Target word | Nearby context words |
| GloVe | Corpus-wide word co-occurrence information | Dense vectors reflecting co-occurrence relationships |

For “survivor avoids dangerous zombies,” CBOW predicts “avoids” from surrounding words. Skip-Gram predicts words around “avoids.” The project trains both objectives using embedding tables and vocabulary softmax predictions. The LSTM initializes its embedding layer with CBOW weights. Training and the six held-out commands are small, generated examples.

### Segmentation and object detection

Classification labels an entire image. Semantic segmentation labels spatial locations. Instance segmentation distinguishes individual objects. Object detection predicts locations and classes, commonly with bounding boxes.

Our CNN predicts ground, walls, safe zone, supply, survivor and zombie for each grid tile. The detected object tiles become simple bounding boxes in the game. Intersection over Union is intersection area divided by union area. Dice is twice the intersection divided by total predicted plus ground-truth area. Both measure segmentation overlap.

- R-CNN, Fast R-CNN and Faster R-CNN are region-based detectors. Faster R-CNN adds a region proposal network.
- YOLO and SSD are single-stage object detectors.
- HOG with SVM and Viola-Jones are traditional detection approaches. Segmentation architectures such as U-Net use encoder-decoder structures with skip connections to retain spatial detail.
- Image captioning can encode an image with a CNN and decode words using an LSTM. Attention weights relevant features. Video-to-text can add temporal encoding with recurrent networks.

### GANs and image generation

A GAN trains a generator G and discriminator D. The generator transforms random noise into synthetic images. The discriminator identifies training images and generated images. The minimax objective is `min_G max_D E_real[log D(x)] + E_noise[log(1−D(G(z)))]`. The project uses the common non-saturating generator loss `−log D(G(z))`.

The GAN training set consists of procedural 16×16 zombie-face sprites. A generator maps a 32-dimensional noise vector to a 16×16 image. The discriminator learns real versus generated. The optional `--gan-sprite` flag displays a generated image in the game. Common GAN challenges are mode collapse, unstable training and weak gradients. Generated sprites are experimental and may be blurry or distorted.

**Implementation** in [language.py](language.py) and [vision.py](vision.py).

## Final revision — prioritize these past-paper topics

1. RL terms, elements, framework and MDP diagram.
2. Derive state/action Bellman expectation and optimality equations. Compare DP, MC and TD.
3. Policy optimization, REINFORCE, Actor-Critic and A2C versus A3C.
4. Model-based and model-free RL with examples, plus meta-learning and MARL applications.
5. Neural network types, perceptron, working of deep learning, activation graphs.
6. Cost functions, backpropagation and gradient descent with a numerical example.
7. CNN architecture, convolution, pooling, applications and LSTM gates.
8. NLP and applications, VSM, CBOW, Skip-Gram, word embeddings.
9. Computer vision architecture, object detection methods and GAN image generation.

For a 12.5-mark answer, include a definition, a labeled diagram, mathematics where applicable, working steps, a game or real-world example, advantages and limitations. For 5-mark answers, prioritize a concise definition, key points and a precise example.
