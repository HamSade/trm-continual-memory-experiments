"""
Replay Buffer Implementations

Standard Replay Buffer and Prioritized Replay Buffer for continual learning.
"""

import random
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import torch
from collections import deque
from .replay_strategy import ReplayStrategy


class ReplayBuffer(ReplayStrategy):
    """
    Standard uniform replay buffer for continual learning.
    """
    
    def __init__(self, capacity: int, seed: Optional[int] = None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def add(self, experiences: List[Dict[str, Any]]):
        """Add experiences to buffer."""
        for exp in experiences:
            self.buffer.append(exp)
    
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample uniformly random experiences."""
        if len(self.buffer) == 0:
            return []
        
        indices = np.random.choice(len(self.buffer), 
                                  min(batch_size, len(self.buffer)), 
                                  replace=False)
        return [self.buffer[i] for i in indices]
    
    def update_priorities(self, indices: List[int], priorities: torch.Tensor):
        """No-op for uniform replay."""
        pass
    
    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplay(ReplayStrategy):
    """
    Prioritized Replay Buffer using loss-based priorities.
    
    Implements proportional prioritization with importance sampling.
    """
    
    def __init__(self, 
                 capacity: int, 
                 alpha: float = 0.6, 
                 beta: float = 0.4,
                 beta_annealing: float = 0.001,
                 epsilon: float = 1e-6,
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_annealing: Rate to anneal beta towards 1.0
            epsilon: Small constant to ensure non-zero priorities
            seed: Random seed for reproducibility
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_annealing = beta_annealing
        self.epsilon = epsilon
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        
        if seed is not None:
            np.random.seed(seed)
    
    def add(self, experiences: List[Dict[str, Any]]):
        """Add experiences with maximum priority."""
        for exp in experiences:
            # New experiences get maximum priority
            max_priority = np.max(self.priorities) if self.size > 0 else 1.0
            
            if self.size < self.capacity:
                self.buffer.append(exp)
                self.size += 1
            else:
                self.buffer[self.position] = exp
            
            self.priorities[self.position] = max_priority
            self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample experiences based on priorities."""
        if self.size == 0:
            return []
        
        # Calculate sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(self.size, 
                                  min(batch_size, self.size), 
                                  p=probs,
                                  replace=False)
        
        # Calculate importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize for stability
        
        experiences = [self.buffer[i] for i in indices]
        
        # Add sampling info to experiences for training
        for exp, idx, weight in zip(experiences, indices, weights):
            exp['replay_index'] = idx
            exp['importance_weight'] = float(weight)
        
        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_annealing)
        
        return experiences
    
    def update_priorities(self, indices: List[int], priorities: torch.Tensor):
        """Update priorities based on TD errors."""
        for idx, priority in zip(indices, priorities):
            if idx < self.size:  # Only update if index is valid
                self.priorities[idx] = float(priority) + self.epsilon
    
    def __len__(self) -> int:
        return self.size


class UniformReplay(ReplayBuffer):
    """Alias for standard replay buffer."""
    pass
