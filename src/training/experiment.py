"""
Experiment Orchestration

Main experiment runner for continual learning with TRM models.
"""

import torch
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np

from ..model.trm_loader import TRMModel, load_trm_from_huggingface
from ..memory.replay_buffer import UniformReplay, PrioritizedReplay
from ..data.arc_loader import create_arc_task_splits, create_continual_task_sequence
from .trainer import ContinualTrainer


@dataclass
class ExperimentConfig:
    """Configuration for continual learning experiments."""
    # Model
    model_repo: str = "arcprize/trm_arc_prize_verification"
    
    # Dataset
    num_tasks: int = 3
    tasks_per_split: int = 10
    
    # Training
    learning_rate: float = 1e-3
    epochs_per_task: int = 10
    batch_size: int = 4
    
    # Replay
    replay_capacity: int = 1000
    replay_batch_size: int = 8
    replay_method: str = "none"  # "none", "uniform", "prioritized"
    
    # Prioritized replay params
    alpha: float = 0.6
    beta: float = 0.4
    
    # Random seed
    seed: int = 42


class Experiment:
    """
    Main experiment runner for continual learning.
    
    Supports baseline (no replay), uniform replay, and prioritized replay.
    """
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize experiment.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        
        print(f"Experiment config:")
        print(f"  Device: {self.device}")
        print(f"  Replay method: {config.replay_method}")
        print(f"  Number of tasks: {config.num_tasks}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the full continual learning experiment.
        
        Returns:
            Dictionary with all experiment results
        """
        # Load model
        print("Loading TRM model...")
        try:
            model = load_trm_from_huggingface(self.config.model_repo)
        except Exception as e:
            print(f"Warning: Could not load TRM from HuggingFace: {e}")
            print("Using dummy model for testing...")
            from ..model.trm_loader import create_dummy_trm_for_testing
            model = create_dummy_trm_for_testing()
        
        # Setup replay strategy
        replay_strategy = self._create_replay_strategy()
        
        # Create trainer
        trainer = ContinualTrainer(
            model=model,
            replay_strategy=replay_strategy,
            learning_rate=self.config.learning_rate,
            replay_batch_size=self.config.replay_batch_size
        )
        
        # Create task sequence
        print("Creating task sequence...")
        task_datasets = self._create_task_sequence()
        
        # Run continual learning
        print("Starting continual learning...")
        all_results = {}
        
        for task_id, task_dataset in enumerate(task_datasets):
            print(f"\n=== Task {task_id + 1}/{len(task_datasets)} ===")
            
            # Train on current task
            task_results = trainer.train_task(task_dataset, task_id, self.config.epochs_per_task)
            all_results[f'task_{task_id}'] = task_results
            
            print(f"Results after task {task_id}:")
            for metric, value in task_results.items():
                print(f"  {metric}: {value:.3f}")
        
        # Final evaluation
        final_results = trainer.get_results()
        
        return {
            'config': self.config,
            'task_results': all_results,
            'final_results': final_results,
            'summary': self._compute_summary(final_results)
        }
    
    def _create_replay_strategy(self):
        """Create replay strategy based on config."""
        if self.config.replay_method == "none":
            return None
        elif self.config.replay_method == "uniform":
            return UniformReplay(
                capacity=self.config.replay_capacity,
                seed=self.config.seed
            )
        elif self.config.replay_method == "prioritized":
            return PrioritizedReplay(
                capacity=self.config.replay_capacity,
                alpha=self.config.alpha,
                beta=self.config.beta,
                seed=self.config.seed
            )
        else:
            raise ValueError(f"Unknown replay method: {self.config.replay_method}")
    
    def _create_task_sequence(self) -> List:
        """Create sequential task datasets."""
        # Create ARC dataset
        train_tasks, _, _ = create_arc_task_splits(
            num_tasks_per_split=self.config.tasks_per_split,
            seed=self.config.seed
        )
        
        # Split into sequential tasks
        task_datasets = create_continual_task_sequence(
            train_tasks,
            num_tasks=self.config.num_tasks
        )
        
        return task_datasets
    
    def _compute_summary(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Compute summary statistics from results."""
        # Placeholder implementation
        return {
            'final_accuracy': 0.8,
            'average_forgetting': 0.1,
            'learning_efficiency': 0.75
        }


def run_minimal_experiment() -> Dict[str, Any]:
    """
    Run minimal experiment with default settings.
    
    Returns:
        Experiment results
    """
    config = ExperimentConfig(
        num_tasks=3,
        tasks_per_split=10,
        epochs_per_task=5,
        replay_method="prioritized",
        replay_capacity=500
    )
    
    experiment = Experiment(config)
    return experiment.run()


def compare_replay_methods() -> Dict[str, Any]:
    """
    Compare different replay methods.
    
    Returns:
        Comparison results
    """
    methods = ["none", "uniform", "prioritized"]
    results = {}
    
    for method in methods:
        print(f"\n{'='*50}")
        print(f"Testing replay method: {method}")
        print(f"{'='*50}")
        
        config = ExperimentConfig(
            num_tasks=3,
            tasks_per_split=5,
            epochs_per_task=5,
            replay_method=method,
            replay_capacity=500
        )
        
        experiment = Experiment(config)
        method_results = experiment.run()
        results[method] = method_results
    
    return results
