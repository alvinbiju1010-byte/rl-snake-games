# Reinforcement Learning: DQN Snake Agent 

**Author:** Alvin Biju  
**Student ID:** Gh1029339  
**Module:** Individual Project — Reinforcement Learning for a Game

---

## Overview

A **Deep Q-Network (DQN)** agent that sort of learns to play the classic Snake game from the ground up is built in this project. The agent relies on reinforcement learning, basically learning the most decent tactics using trial and error, even though it starts with zero prior knowledge about the game at all.

The DQN side is done in PyTorch, with Experience Replay, plus a Target Network to keep the updates more stable, so it doesn’t swing too wildly. Meanwhile the Snake setting is written from scratch too, using Pygame, and it’s all wired so the agent can interact with it continuously.
## Features

A unique snake game environment , with an interface kinda like a gym  Two hidden layers inside a deep Q network, each having 256 neurons. You can store 100,000 transitions in the experience replay memory, and use it later. There’s also a target network so the Q targets stay consistent, not jittery. For training you get plenty visualizations , convergence curves, scores, and rewards over time. The best and final models are saved through model checkpointing, so nothing gets lost.

## Project Structure

```
rl-snake-game/
├── snake_env.py       # Custom Snake game environment
├── dqn_agent.py       # DQN agent with neural network & replay memory
├── train.py           # Training, evaluation & visualization script
├── requirements.txt   # Python dependencies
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

### Setup the Agent: ```bash python train.py``` runs for 500 episodes and,  it basically makes the training curves, like  `training_curves.png` , and it also stores the best weights in `dqn_snake_model.pth` ok.

### Check how it does ```bash python train.py --eval``` gives you the mean score after 20 assessment runs, with no exploration stuff. 

### See it in action ```bash python train.py --demo 5``` shows five episodes where the trained agent plays Snake,  the game gets rendered each time too.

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

The agent notes:  - danger signals (3) , like is there danger to the left , or to the right, or straight up ahead?  Then Direction (4 one-hot) , basically what is the snake present direction, right now. And also Food location (4 binary) , does the food sit up , down , left , or right of the head?

### Reward Structure

| Event | Reward |
|-------|--------|
| Eat food | +10 |
| Hit wall / self | −10 |
| Idle step | 0 |

## Results

In these, performance indicators from around 500 training episodes , the best evaluation score isn’t the same every time , it tends to land somewhere like 20–40 food items depending on the run. Roughly after 200–300 cases the agent seems to settle, like it converges into a stable strategy that it keeps using. Also the mean reward shows this steady climb during the training , it just keeps going up, more or less without big surprises .

See `training_curves.png` for detailed visualizations and `report.md` for comprehensive analysis.

## License

This project is submitted as part of an academic assessment. All design and implementation is original work by the author.
