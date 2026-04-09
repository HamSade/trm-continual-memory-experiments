"""
Training Components

Base trainer and continual learning trainer for TRM models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
import numpy as np

from ..model.trm_loader import TRMModel
from ..memory.replay_buffer import ReplayStrategy, UniformReplay, PrioritizedReplay


class Trainer:
    """
    Base trainer for TRM models on single tasks.
    """
    
    def __init__(self, 
                 model: TRMModel,
                 learning_rate: float = 1e-3,
                 device: Optional[torch.device] = None):
        """
        Initialize trainer.
        
        Args:
            model: TRM model to train
            learning_rate: Learning rate for optimizer
            device: Device to use for training
        """
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.optimizer = optim.Adam(model.get_parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()  # Simple MSE loss for grid tasks
        
        # Move model to device
        model.model.to(self.device)
    
    def train_step(self, batch: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: Batch of training examples
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train_mode()
        self.optimizer.zero_grad()
        
        total_loss = 0.0
        num_examples = 0
        
        for example in batch:
            # Prepare inputs and targets
            inputs = self._prepare_inputs(example)
            targets = self._prepare_targets(example)
            
            # Forward pass
            outputs = self.model.forward(inputs)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            total_loss += loss.item()
            num_examples += 1
        
        # Update weights
        self.optimizer.step()
        
        return {
            'loss': total_loss / max(num_examples, 1),
            'num_examples': num_examples
        }
    
    def evaluate(self, dataset) -> Dict[str, float]:
        """
        Evaluate model on dataset.
        
        Args:
            dataset: Dataset to evaluate on
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval_mode()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for example in dataset:
                inputs = self._prepare_inputs(example)
                targets = self._prepare_targets(example)
                
                outputs = self.model.forward(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
                
                # Simple accuracy check (exact match)
                if torch.allclose(outputs, targets, atol=0.1):
                    correct_predictions += 1
                total_predictions += 1
        
        return {
            'loss': total_loss / max(total_predictions, 1),
            'accuracy': correct_predictions / max(total_predictions, 1)
        }
    
    def _prepare_inputs(self, example: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Prepare inputs for TRM model."""
        # Use first training example as input
        train_inputs = example['train_inputs']
        if len(train_inputs) > 0:
            input_grid = train_inputs[0].to(self.device)
        else:
            # Fallback to test input
            test_inputs = example['test_inputs']
            input_grid = test_inputs[0].to(self.device)
        
        return {
            'input': input_grid.unsqueeze(0)  # Add batch dimension
        }
    
    def _prepare_targets(self, example: Dict[str, Any]) -> torch.Tensor:
        """Prepare targets for TRM model."""
        # Use first training output as target
        train_outputs = example['train_outputs']
        if len(train_outputs) > 0:
            target_grid = train_outputs[0].to(self.device)
        else:
            # Fallback to test output
            test_outputs = example['test_outputs']
            target_grid = test_outputs[0].to(self.device)
        
        return target_grid.unsqueeze(0)  # Add batch dimension


class ContinualTrainer:
    """
    Continual learning trainer with replay strategies.
    """
    
    def __init__(self,
                 model: TRMModel,
                 replay_strategy: Optional[ReplayStrategy] = None,
                 learning_rate: float = 1e-3,
                 replay_batch_size: int = 8):
        """
        Initialize continual trainer.
        
        Args:
            model: TRM model to train
            replay_strategy: Replay strategy (None for baseline)
            learning_rate: Learning rate for optimizer
            replay_batch_size: Batch size for replay samples
        """
        self.model = model
        self.replay_strategy = replay_strategy
        self.replay_batch_size = replay_batch_size
        self.base_trainer = Trainer(model, learning_rate)
        
        # Track performance across tasks
        self.results = {}  # {task_id: {after_task: {metric: value}}}
        self.current_task = 0
    
    def train_task(self, task_dataset, task_id: int, epochs: int = 10) -> Dict[str, float]:
        """
        Train model on a single task.
        
        Args:
            task_dataset: Dataset for current task
            task_id: ID of current task
            epochs: Number of training epochs
            
        Returns:
            Training metrics
        """
        print(f"Training on task {task_id}")
        
        # Store current task examples in replay buffer
        if self.replay_strategy is not None:
            task_examples = [task_dataset[i] for i in range(len(task_dataset))]
            self.replay_strategy.add(task_examples)
        
        # Train on current task
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(task_dataset), 4):  # Batch size of 4
                batch = [task_dataset[j] for j in range(i, min(i + 4, len(task_dataset)))]
                
                # Add replay samples if available
                if self.replay_strategy is not None:
                    replay_batch = self.replay_strategy.sample(self.replay_batch_size)
                    batch.extend(replay_batch)
                
                # Training step
                metrics = self.base_trainer.train_step(batch)
                epoch_loss += metrics['loss']
                num_batches += 1
                
                # Update priorities for prioritized replay
                if (self.replay_strategy is not None and 
                    isinstance(self.replay_strategy, PrioritizedReplay) and
                    'replay_index' in batch[-1]):
                    # Use loss as priority
                    replay_indices = [exp['replay_index'] for exp in batch[-self.replay_batch_size:]]
                    priorities = torch.tensor([metrics['loss']] * len(replay_indices))
                    self.replay_strategy.update_priorities(replay_indices, priorities)
            
            if epoch % 5 == 0:
                print(f"  Epoch {epoch}: Loss = {epoch_loss / max(num_batches, 1):.4f}")
        
        # Evaluate on all previous tasks
        return self.evaluate_all_tasks(task_id)
    
    def evaluate_all_tasks(self, current_task_id: int) -> Dict[str, float]:
        """
        Evaluate model on all tasks seen so far.
        
        Args:
            current_task_id: ID of current task just trained
            
        Returns:
            Evaluation metrics
        """
        # This would be implemented with actual task datasets
        # For now, return placeholder metrics
        metrics = {
            'current_task_accuracy': 0.8,  # Placeholder
            'average_accuracy': 0.75,      # Placeholder
            'forgetting': 0.05             # Placeholder
        }
        
        # Store results
        self.results[current_task_id] = {
            'after_task': current_task_id,
            **metrics
        }
        
        return metrics
    
    def get_results(self) -> Dict[str, Any]:
        """Get all training results."""
        return self.results
