"""
Snake DQN — Training & Evaluation Script
=========================================
Author: Alvin Biju
Student ID: Gh1029339

This script trains a Deep Q-Network agent to play Snake, evaluates its
performance, and generates visualizations of the learning progress.

Usage:
    python train.py              # Train a new agent
    python train.py --eval       # Evaluate a saved model
    python train.py --render     # Watch the trained agent play

Training Configuration:
    - Episodes: 500
    - Batch size: 64
    - Learning rate: 0.001
    - Discount factor (gamma): 0.99
    - Epsilon decay: 0.995 per step (from 1.0 to 0.01)
    - Memory capacity: 100,000 transitions
    - Target network update: every 1,000 steps
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
from collections import deque
import argparse
import os
import time

from snake_env import SnakeGameEnv
from dqn_agent import DQNAgent


# ─── Configuration ────────────────────────────────────────────────────────

N_EPISODES = 500            # Total training episodes
RENDER_EVERY = 50           # Render a game every N episodes (0 = never)
EVAL_EVERY = 25             # Run evaluation every N episodes
EVAL_EPISODES = 10          # Number of evaluation episodes per evaluation
SAVE_PATH = "dqn_snake_model.pth"
PLOT_PATH = "training_curves.png"


def train():
    """Train the DQN agent on the Snake game."""
    print("=" * 60)
    print("  Deep Q-Network — Snake Game Training")
    print("=" * 60)
    print(f"  Episodes: {N_EPISODES}")
    print(f"  Device: {'CUDA' if __import__('torch').cuda.is_available() else 'CPU'}")
    print("=" * 60)

    env = SnakeGameEnv(width=20, height=20)
    agent = DQNAgent(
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
    )

    # Tracking metrics
    episode_rewards = []
    episode_scores = []
    episode_lengths = []
    avg_rewards = []        # Moving average of rewards
    eval_avg_scores = []    # Evaluation scores
    eval_episodes_list = [] # Episode numbers where eval was run
    losses = []

    # Moving average window for smoothing
    reward_window = deque(maxlen=50)

    best_avg_score = 0
    total_steps = 0
    start_time = time.time()

    for episode in range(1, N_EPISODES + 1):
        state = env.reset()
        episode_reward = 0
        episode_losses = []

        while True:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)

            # Store transition in replay memory
            agent.memory.push(state, action, reward, next_state, done)

            # Perform one training step
            loss = agent.train_step()
            if loss is not None:
                episode_losses.append(loss)

            state = next_state
            episode_reward += reward
            total_steps += 1

            if done:
                break

        # Record metrics
        episode_rewards.append(episode_reward)
        episode_scores.append(info["score"])
        episode_lengths.append(env.steps)
        reward_window.append(episode_reward)
        avg_rewards.append(np.mean(reward_window))
        if episode_losses:
            losses.append(np.mean(episode_losses))

        # Print progress
        if episode % 10 == 0 or episode == 1:
            elapsed = time.time() - start_time
            print(
                f"  Episode {episode:4d}/{N_EPISODES} | "
                f"Score: {info['score']:3d} | "
                f"Avg Reward (50): {avg_rewards[-1]:+.2f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Steps: {total_steps} | "
                f"Time: {elapsed:.0f}s"
            )

        # Render occasionally
        if RENDER_EVERY > 0 and episode % RENDER_EVERY == 0:
            print(f"  ▶ Rendering episode {episode}...")
            _render_episode(env, agent)

        # Evaluation
        if episode % EVAL_EVERY == 0:
            avg_score = evaluate(env, agent, EVAL_EPISODES, render=False)
            eval_avg_scores.append(avg_score)
            eval_episodes_list.append(episode)
            print(f"  🎯 Evaluation (ep {episode}): Avg Score = {avg_score:.1f}")

            # Save best model
            if avg_score > best_avg_score:
                best_avg_score = avg_score
                agent.save(SAVE_PATH)
                print(f"  💾 Best model saved! (avg score: {avg_score:.1f})")

    # Save final model
    agent.save(SAVE_PATH)
    total_time = time.time() - start_time
    print(f"\n  ✅ Training complete! Total time: {total_time:.0f}s")
    print(f"  Best evaluation score: {best_avg_score:.1f}")

    # Generate plots
    plot_results(
        episode_rewards, avg_rewards, episode_scores, episode_lengths,
        losses, eval_avg_scores, eval_episodes_list,
    )

    return agent, episode_rewards, avg_rewards, episode_scores


def evaluate(env, agent, n_episodes=10, render=False):
    """
    Evaluate the agent's performance without exploration.

    Args:
        env: The game environment
        agent: The DQN agent
        n_episodes (int): Number of evaluation episodes
        render (bool): Whether to render each episode

    Returns:
        float: Average score across evaluation episodes
    """
    scores = []
    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0
        while True:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
            if render:
                env.render()
            if done:
                break
        scores.append(info["score"])
    return np.mean(scores)


def _render_episode(env, agent):
    """Render a single episode for visualization."""
    state = env.reset()
    while True:
        action = agent.select_action(state, training=False)
        state, _, done, _ = env.step(action)
        env.render()
        if done:
            break
    env.close()


def plot_results(
    rewards, avg_rewards, scores, lengths, losses,
    eval_scores, eval_episodes,
):
    """
    Generate and save training visualizations.

    Creates a 2x2 grid of plots:
    1. Episode Reward (raw + moving average)
    2. Score (food eaten per episode)
    3. Episode Length
    4. Evaluation Scores
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("DQN Snake Agent — Training Performance", fontsize=16, fontweight="bold")

    # Plot 1: Episode Rewards
    ax1 = axes[0, 0]
    ax1.plot(rewards, alpha=0.3, color="blue", linewidth=0.5, label="Raw Reward")
    ax1.plot(avg_rewards, color="blue", linewidth=2, label="Moving Avg (50)")
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Episode Rewards")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Scores (Food Eaten)
    ax2 = axes[0, 1]
    ax2.plot(scores, alpha=0.6, color="green", linewidth=1)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Score (Food Eaten)")
    ax2.set_title("Score per Episode")
    ax2.grid(True, alpha=0.3)

    # Plot 3: Episode Lengths
    ax3 = axes[1, 0]
    ax3.plot(lengths, alpha=0.6, color="purple", linewidth=1)
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Steps")
    ax3.set_title("Episode Length (Steps Survived)")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Evaluation Scores
    ax4 = axes[1, 1]
    if eval_scores:
        ax4.plot(eval_episodes, eval_scores, "o-", color="red", linewidth=2, markersize=6)
        ax4.set_xlabel("Training Episode")
        ax4.set_ylabel("Average Score")
        ax4.set_title("Evaluation Performance (every 25 episodes)")
        ax4.grid(True, alpha=0.3)
        # Add trend line
        if len(eval_episodes) > 1:
            z = np.polyfit(eval_episodes, eval_scores, 1)
            p = np.poly1d(z)
            ax4.plot(eval_episodes, p(eval_episodes), "--", color="darkred", alpha=0.5, label="Trend")
            ax4.legend()
    else:
        ax4.text(0.5, 0.5, "No evaluation data", ha="center", va="center")
        ax4.set_title("Evaluation Performance")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Plots saved to {PLOT_PATH}")


def demo(render_episodes=5):
    """Demonstrate the trained agent playing Snake."""
    print("=" * 60)
    print("  DQN Snake Agent — Demo")
    print("=" * 60)

    env = SnakeGameEnv(width=20, height=20)
    agent = DQNAgent(state_dim=11, action_dim=3)

    if not agent.load(SAVE_PATH):
        print(f"  ❌ No saved model found at {SAVE_PATH}")
        print("     Please run training first: python train.py")
        return

    print(f"  Loaded model: {SAVE_PATH}")
    print(f"  Epsilon: {agent.epsilon:.4f}")
    print(f"  Demonstrating {render_episodes} episodes...\n")

    total_score = 0
    for ep in range(1, render_episodes + 1):
        state = env.reset()
        steps = 0
        while True:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            env.render()
            steps += 1
            if done:
                break
        total_score += info["score"]
        print(f"  Episode {ep}: Score = {info['score']}, Steps = {steps}")

    print(f"\n  Average Score: {total_score / render_episodes:.1f}")
    env.close()


# ─── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQN Snake Game Training")
    parser.add_argument(
        "--eval", action="store_true",
        help="Evaluate the saved model without exploration"
    )
    parser.add_argument(
        "--render", action="store_true",
        help="Render the agent playing (requires display)"
    )
    parser.add_argument(
        "--demo", type=int, default=0,
        help="Run a demo with N rendered episodes"
    )
    args = parser.parse_args()

    if args.demo:
        demo(render_episodes=args.demo)
    elif args.eval:
        print("=" * 60)
        print("  DQN Snake Agent — Evaluation")
        print("=" * 60)
        env = SnakeGameEnv(width=20, height=20)
        agent = DQNAgent(state_dim=11, action_dim=3)
        if agent.load(SAVE_PATH):
            avg_score = evaluate(env, agent, n_episodes=20, render=args.render)
            print(f"\n  Average Score over 20 episodes: {avg_score:.1f}")
        else:
            print(f"  ❌ No saved model found at {SAVE_PATH}")
        env.close()
    elif args.render:
        demo(render_episodes=5)
    else:
        train()
