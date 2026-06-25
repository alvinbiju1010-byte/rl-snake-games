# Reinforcement Learning: DQN Snake Agent 🐍

**Author:** Alvin Biju  
**Student ID:** Gh1029339  
**Module:** Individual Project — Reinforcement Learning for a Game

---

## Overview

This project implements a **Deep Q-Network (DQN)** agent that learns to play the classic Snake game from scratch. The agent starts with no knowledge of the game and learns optimal strategies through trial and error using reinforcement learning.

The Snake environment is custom-built from scratch using Pygame, and the DQN agent is implemented in PyTorch with Experience Replay and a Target Network for stable learning.

## Features

- 🎮 Custom Snake game environment (Gym-style interface)
- 🧠 Deep Q-Network with 2 hidden layers (256 neurons each)
- 📦 Experience Replay Memory (capacity: 100,000 transitions)
- 🎯 Target Network for stable Q-targets
- 📊 Comprehensive training visualizations (rewards, scores, convergence)
- 💾 Model checkpointing (saves best and final models)

## Project Structure

```
rl-snake-game/
├── snake_env.py       # Custom Snake game environment
├── dqn_agent.py       # DQN agent with neural network & replay memory
├── train.py           # Training, evaluation & visualization script
├── requirements.txt   # Python dependencies
├── report.md          # Project report (~2,800 words)
└── README.md          # This file
```

## Installation

```bash
# Clone the repository
git clone https://github.com/alvinbiju1010-byte/rl-snake-game.git
cd rl-snake-game

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train the Agent
```bash
python train.py
```
Trains for 500 episodes. Saves the best model to `dqn_snake_model.pth` and generates training curves (`training_curves.png`).

### Evaluate the Trained Agent
```bash
python train.py --eval
```
Runs 20 evaluation episodes (no exploration) and reports the average score.

### Watch the Agent Play
```bash
python train.py --demo 5
```
Renders 5 episodes of the trained agent playing Snake.

## Algorithm Details

### Deep Q-Network (DQN)

| Component | Description |
|-----------|-------------|
| **Architecture** | Input(11) → FC(256)+ReLU → FC(256)+ReLU → FC(3) |
| **Experience Replay** | Buffer of 100,000 (s, a, r, s', done) transitions |
| **Target Network** | Updated every 1,000 steps for stable targets |
| **Loss Function** | Huber Loss (Smooth L1) |
| **Optimizer** | Adam (lr=0.001) |
| **Exploration** | ε-greedy, decaying from 1.0 to 0.01 (decay=0.995/step) |
| **Discount Factor** | γ = 0.99 |
| **Batch Size** | 64 |

### State Representation (11 features)

The agent observes:
- **Danger signals** (3): Is there danger straight ahead, to the right, to the left?
- **Direction** (4 one-hot): Which way is the snake currently heading?
- **Food location** (4 binary): Is food to the left, right, up, or down from the head?

### Reward Structure

| Event | Reward |
|-------|--------|
| Eat food | +10 |
| Hit wall / self | −10 |
| Idle step | 0 |

## Results

Performance metrics from 500 episodes of training:

- **Best evaluation score:** Varies by run (typically 20-40 food items)
- **Convergence:** Agent converges to a stable policy after ~200-300 episodes
- **Average reward:** Shows clear upward trend across training

See `training_curves.png` for detailed visualizations and `report.md` for comprehensive analysis.

## License

This project is submitted as part of an academic assessment. All design and implementation is original work by the author.
