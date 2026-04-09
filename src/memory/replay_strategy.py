"""
Replay Strategy Interface

Abstract base class for different replay strategies in continual learning.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import torch


class ReplayStrategy(ABC):
    """
    Abstract base class for replay strategies.
    
    All replay strategies must implement the sample() method.
    """
    
    @abstractmethod
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """
        Sample a batch of experiences from the replay buffer.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of experience dictionaries
        """
        pass
    
    @abstractmethod
    def add(self, experiences: List[Dict[str, Any]]):
        """
        Add experiences to the replay buffer.
        
        Args:
            experiences: List of experience dictionaries
        """
        pass
    
    @abstractmethod
    def update_priorities(self, indices: List[int], priorities: torch.Tensor):
        """
        Update priorities for sampled experiences (for prioritized replay).
        
        Args:
            indices: Indices of experiences to update
            priorities: New priority values
        """
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """Return current buffer size."""
        pass
