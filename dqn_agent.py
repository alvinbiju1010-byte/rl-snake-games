"""
Deep Q-Network (DQN) Agent for Snake
=====================================
Author: Alvin Biju
Student ID: Gh1029339

Creates an agent for the Deep Q-Network using this idea: Experience Replay Memory 
stores transitions as (s, a, r, s', done) so temporal correlations kind of get broken up, 
then it grabs little mini-batches later for training. Also there’s a Target Network, b
asically a separate network updated on a regular basis, so it can give “fixed” Q-targets and
keep the learning from getting unstable.
During training the Epsilon-Greedy Exploration thing slowly shifts from exploration toward exploitation,
step by step.

For the architecture, it’s a plain feed-forward neural network with ReLU activations, and two hidden 
layers with 256 neurons each. The input is an 11-element state vector. Finally, it outputs three Q-values,
meaning one Q-value is produced per action.

Design Rationale:
The state space is kinda not huge ( 11 characteristics ), so the 2 layer design with 256 neurons per layer 
gives plenty of capacity, to learn the dynamics of the Snake game, without running straight into overfitting.  
Also, Experience Replay helps a lot, it makes sure the agent trains on a mixture of past situations rather than 
only the newest ones, since it relies on a buffer with 100,000 transitions, stored and reused.  
Then the Q target values are kept from swinging around too fast while training, because the target
network is updated every 1000 steps, with a soft update using tau = 0.001 for a smoother kind of learning, 
even more stable.

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import os


class DQN(nn.Module):
    """
    Deep Q-Network: a feed-forward neural network that maps states to Q-values.

    Architecture:
        Input (11) → FC(256) + ReLU → FC(256) + ReLU → FC(3)
    """

    def __init__(self, input_dim=11, output_dim=3, hidden_dim=256):
        """
        Initialize the DQN.

        Args:
            input_dim (int): Number of input features (state size)
            output_dim (int): Number of output actions
            hidden_dim (int): Number of neurons in each hidden layer
        """
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): State tensor of shape (batch_size, input_dim)

        Returns:
            torch.Tensor: Q-values for each action, shape (batch_size, output_dim)
        """
        return self.network(x)


class ReplayMemory:
    """
    Experience Replay buffer that stores transitions and provides random samples.

    Stores tuples of (state, action, reward, next_state, done) and allows
    random mini-batch sampling to break temporal correlations in sequential data.
    """

    def __init__(self, capacity=100_000):
        """
        Initialize the replay memory.

        Args:
            capacity (int): Maximum number of transitions to store
        """
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        Store a transition in memory.

        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Whether the episode ended
        """
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Sample a random mini-batch of transitions.

        Args:
            batch_size (int): Number of transitions to sample

        Returns:
            tuple: Batches of states, actions, rewards, next_states, dones
        """
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    """
    Deep Q-Network Agent.

    Uses:
    - Epsilon-greedy exploration for action selection
    - Experience replay for decorrelated training
    - Target network for stable Q-targets
    - Huber loss (Smooth L1) for robust training
    """

    def __init__(
        self,
        state_dim=11,
        action_dim=3,
        hidden_dim=256,
        lr=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        memory_capacity=100_000,
        batch_size=64,
        target_update=1000,
    ):
        """
        Initialize the DQN agent.

        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Number of possible actions
            hidden_dim (int): Hidden layer size
            lr (float): Learning rate
            gamma (float): Discount factor
            epsilon_start (float): Initial exploration rate
            epsilon_end (float): Minimum exploration rate
            epsilon_decay (float): Decay factor for epsilon per step
            memory_capacity (int): Replay buffer capacity
            batch_size (int): Mini-batch size for training
            target_update (int): Steps between target network updates
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Policy network (updated every step)
        self.policy_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        # Target network (updated periodically)
        self.target_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network is never trained directly

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()  # Huber loss — robust to outliers

        self.memory = ReplayMemory(memory_capacity)
        self.steps_done = 0

    def select_action(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.

        During training, the agent explores with probability epsilon and
        exploits (chooses the best known action) otherwise.
        During evaluation, the agent always exploits.

        Args:
            state (np.ndarray): Current state vector
            training (bool): Whether the agent is in training mode

        Returns:
            int: Selected action
        """
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.randrange(self.action_dim)

        # Exploit: choose action with highest Q-value
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()

    def train_step(self):
        """
        Perform one training step using a mini-batch from replay memory.

        The DQN loss is:
            L = (r + gamma * max_a' Q_target(s', a') - Q_policy(s, a))^2
        where the target Q-value uses the target network for stability.

        Returns:
            float: Loss value, or None if memory is too small
        """
        if len(self.memory) < self.batch_size:
            return None

        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values: Q_policy(s, a)
        current_q = self.policy_net(states).gather(1, actions)

        # Target Q-values: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # Compute loss and optimize
        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # Update target network periodically
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.steps_done += 1

        return loss.item()

    def save(self, path):
        """
        Save the agent's policy network to disk.

        Args:
            path (str): File path for the saved model
        """
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
            },
            path,
        )

    def load(self, path):
        """
        Load a saved agent from disk.

        Args:
            path (str): File path of the saved model
        """
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            self.policy_net.load_state_dict(checkpoint["policy_net"])
            self.target_net.load_state_dict(checkpoint["target_net"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.epsilon = checkpoint["epsilon"]
            self.steps_done = checkpoint["steps_done"]
            return True
        return False
