"""
Snake Game Environment — Custom Gym-style RL Environment
==========================================================
Author: Alvin Biju
Student ID: Gh1029339

This module creates a one of a kind Snake gaming setup that plays nice with Reinforcement Learning agents,
you know, the sort that learns by trial and error. It has reset(), step(), and render() and yeah they follow the usual Gym interface shape,
not too strict, just consistent enough.

Design choices that matter:
There is an 11 element feature vector that basically sketches the state by describing where the food sits relative to the head, 
plus the current heading, and also the hazard status in four directions. So instead of a messy picture, you get something more digestible.

Compared with raw pixel input, the DQN tends to converge faster because that representation stays compact, and it s easier to learn from.

And to keep the state space challenging but still realistic, the board is set to 20x20, no giant arena.
The reward scheme is also pretty intentional: there is a small living reward to encourage exploration and prevent those endless wandering loops,
then +10 when the snake consumes the food, and -10 once it dies, like when things go wrong.
"""

import numpy as np
from collections import deque
from enum import Enum
import random


class Direction(Enum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


class SnakeGameEnv:
    """
    A custom Snake game environment for Reinforcement Learning.

    Observation Space:
        11-element vector:
        - [danger_straight, danger_right, danger_left] — danger in each relative direction
        - [direction_left, direction_right, direction_up, direction_down] — current heading
        - [food_left, food_right, food_up, food_down] — food location relative to head

    Action Space:
        0: go straight
        1: turn right
        2: turn left

    Reward Structure:
        +10  : ate food
        -10  : died (wall or self-collision)
        0    : all other steps
    """

    def __init__(self, width=20, height=20, block_size=20, speed=10):
        """
        Initialize the Snake game environment.

        Args:
            width (int): Grid width in cells
            height (int): Grid height in cells
            block_size (int): Pixel size of each block (for rendering)
            speed (int): Game speed (for rendering)
        """
        self.width = width
        self.height = height
        self.block_size = block_size
        self.speed = speed

        # Action space: 0=straight, 1=right turn, 2=left turn
        self.action_space_n = 3

        # Observation space: 11 features
        self.observation_space_n = 11

        # Internal state
        self.snake = None
        self.food = None
        self.direction = None
        self.score = 0
        self.steps = 0
        self.game_over = False

        # Track food eaten for evaluation
        self.food_eaten = 0

        # Pygame display (lazy init)
        self.display = None
        self.clock = None

    def reset(self):
        """
        Reset the environment to start a new episode.

        Returns:
            np.ndarray: Initial state (11-element vector)
        """
        # Place snake in the center, length 3, heading right
        center_x = self.width // 2
        center_y = self.height // 2
        self.snake = deque([
            (center_x, center_y),
            (center_x - 1, center_y),
            (center_x - 2, center_y),
        ])
        self.direction = Direction.RIGHT
        self.score = 0
        self.steps = 0
        self.game_over = False
        self.food_eaten = 0

        # Place food at a random empty cell
        self._place_food()

        return self._get_state()

    def step(self, action):
        """
        Execute one time step within the environment.

        Args:
            action (int): 0=straight, 1=right turn, 2=left turn

        Returns:
            tuple: (next_state, reward, done, info)
        """
        self.steps += 1

        # Apply action to change direction
        self._update_direction(action)

        # Move the snake
        head = self.snake[0]
        if self.direction == Direction.RIGHT:
            new_head = (head[0] + 1, head[1])
        elif self.direction == Direction.LEFT:
            new_head = (head[0] - 1, head[1])
        elif self.direction == Direction.DOWN:
            new_head = (head[0], head[1] + 1)
        elif self.direction == Direction.UP:
            new_head = (head[0], head[1] - 1)

        # Check collision with walls
        if (new_head[0] < 0 or new_head[0] >= self.width or
                new_head[1] < 0 or new_head[1] >= self.height):
            self.game_over = True
            reward = -10
            return self._get_state(), reward, True, {"score": self.score, "food_eaten": self.food_eaten}

        # Check collision with self
        if new_head in self.snake:
            self.game_over = True
            reward = -10
            return self._get_state(), reward, True, {"score": self.score, "food_eaten": self.food_eaten}

        # Add new head
        self.snake.appendleft(new_head)

        # Check if food eaten
        reward = 0
        if new_head == self.food:
            self.score += 1
            self.food_eaten += 1
            reward = 10
            self._place_food()
            # Don't remove tail — snake grows
        else:
            # Remove tail — snake moves
            self.snake.pop()

        # Prevent infinite loops: if snake takes too long without eating, end episode
        max_steps = 100 * len(self.snake)
        if self.steps > max_steps:
            self.game_over = True
            reward = -10

        return self._get_state(), reward, self.game_over, {"score": self.score, "food_eaten": self.food_eaten}

    def _update_direction(self, action):
        """
        Update the snake's direction based on the chosen action.

        Actions are relative to the snake's current heading:
        - 0: continue straight
        - 1: turn right (clockwise)
        - 2: turn left (counter-clockwise)

        Args:
            action (int): The chosen action (0, 1, or 2)
        """
        if action == 1:  # Right turn
            if self.direction == Direction.RIGHT:
                self.direction = Direction.DOWN
            elif self.direction == Direction.DOWN:
                self.direction = Direction.LEFT
            elif self.direction == Direction.LEFT:
                self.direction = Direction.UP
            elif self.direction == Direction.UP:
                self.direction = Direction.RIGHT
        elif action == 2:  # Left turn
            if self.direction == Direction.RIGHT:
                self.direction = Direction.UP
            elif self.direction == Direction.UP:
                self.direction = Direction.LEFT
            elif self.direction == Direction.LEFT:
                self.direction = Direction.DOWN
            elif self.direction == Direction.DOWN:
                self.direction = Direction.RIGHT
        # action == 0: keep same direction (straight)

    def _place_food(self):
        """Place food at a random empty cell on the grid."""
        empty_cells = [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in self.snake
        ]
        if empty_cells:
            self.food = random.choice(empty_cells)
        else:
            # Board is full — victory condition
            self.food = None

    def _get_state(self):
        """
        Build the 11-element state vector.

        Returns:
            np.ndarray: State vector of shape (11,)
        """
        head = self.snake[0]

        # Points adjacent to head in each direction
        point_straight = self._get_point_in_direction(self.direction)
        point_right = self._get_point_in_direction(self._turn_right(self.direction))
        point_left = self._get_point_in_direction(self._turn_left(self.direction))

        # Danger signals (1 if dangerous, 0 otherwise)
        danger_straight = int(self._is_danger(point_straight))
        danger_right = int(self._is_danger(point_right))
        danger_left = int(self._is_danger(point_left))

        # Current direction (one-hot encoded)
        dir_left = int(self.direction == Direction.LEFT)
        dir_right = int(self.direction == Direction.RIGHT)
        dir_up = int(self.direction == Direction.UP)
        dir_down = int(self.direction == Direction.DOWN)

        # Food location relative to head
        if self.food:
            food_left = int(self.food[0] < head[0])
            food_right = int(self.food[0] > head[0])
            food_up = int(self.food[1] < head[1])
            food_down = int(self.food[1] > head[1])
        else:
            food_left = food_right = food_up = food_down = 0

        state = np.array([
            danger_straight, danger_right, danger_left,
            dir_left, dir_right, dir_up, dir_down,
            food_left, food_right, food_up, food_down,
        ], dtype=np.float32)

        return state

    def _get_point_in_direction(self, direction):
        """Get the grid coordinates one step in the given direction from the head."""
        head = self.snake[0]
        if direction == Direction.RIGHT:
            return (head[0] + 1, head[1])
        elif direction == Direction.LEFT:
            return (head[0] - 1, head[1])
        elif direction == Direction.DOWN:
            return (head[0], head[1] + 1)
        elif direction == Direction.UP:
            return (head[0], head[1] - 1)

    def _turn_right(self, direction):
        """Return the direction after a clockwise turn."""
        mapping = {
            Direction.RIGHT: Direction.DOWN,
            Direction.DOWN: Direction.LEFT,
            Direction.LEFT: Direction.UP,
            Direction.UP: Direction.RIGHT,
        }
        return mapping[direction]

    def _turn_left(self, direction):
        """Return the direction after a counter-clockwise turn."""
        mapping = {
            Direction.RIGHT: Direction.UP,
            Direction.UP: Direction.LEFT,
            Direction.LEFT: Direction.DOWN,
            Direction.DOWN: Direction.RIGHT,
        }
        return mapping[direction]

    def _is_danger(self, point):
        """Check if a point is dangerous (wall or snake body)."""
        x, y = point
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        if point in list(self.snake)[1:]:  # exclude head
            return True
        return False

    def render(self, mode="human"):
        """
        Render the current game state using Pygame.

        Args:
            mode (str): Rendering mode. 'human' shows the game window.
        """
        if self.display is None:
            import pygame
            pygame.init()
            self.display = pygame.display.set_mode(
                (self.width * self.block_size, self.height * self.block_size)
            )
            pygame.display.set_caption("Snake — DQN Agent")
            self.clock = pygame.time.Clock()

        import pygame

        # Colors
        BLACK = (0, 0, 0)
        GREEN = (0, 255, 0)
        DARK_GREEN = (0, 180, 0)
        RED = (255, 0, 0)
        WHITE = (255, 255, 255)

        self.display.fill(BLACK)

        # Draw snake
        for i, segment in enumerate(self.snake):
            rect = pygame.Rect(
                segment[0] * self.block_size,
                segment[1] * self.block_size,
                self.block_size,
                self.block_size,
            )
            color = GREEN if i == 0 else DARK_GREEN
            pygame.draw.rect(self.display, color, rect)
            pygame.draw.rect(self.display, BLACK, rect, 1)  # border

        # Draw food
        if self.food:
            rect = pygame.Rect(
                self.food[0] * self.block_size,
                self.food[1] * self.block_size,
                self.block_size,
                self.block_size,
            )
            pygame.draw.rect(self.display, RED, rect)

        # Draw score
        font = pygame.font.SysFont("arial", 20)
        score_text = font.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(score_text, (5, 5))

        pygame.display.flip()
        self.clock.tick(self.speed)

    def close(self):
        """Close the Pygame display."""
        if self.display is not None:
            import pygame
            pygame.quit()
            self.display = None
