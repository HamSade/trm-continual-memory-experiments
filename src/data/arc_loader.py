"""
ARC Dataset Loader

Minimal ARC-AGI dataset loader for continual learning experiments.
Starts with small subset for fast iteration.
"""

import json
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class ARCDataset(Dataset):
    """
    Minimal ARC-AGI dataset wrapper for continual learning.
    
    Focuses on small subset for fast iteration and Colab compatibility.
    """
    
    def __init__(self, 
                 split: str = "train",
                 max_tasks: Optional[int] = 10,
                 seed: int = 42):
        """
        Initialize ARC dataset.
        
        Args:
            split: Dataset split ('train', 'validation', 'test')
            max_tasks: Maximum number of tasks to load (None for all)
            seed: Random seed for reproducibility
        """
        self.split = split
        self.max_tasks = max_tasks
        self.seed = seed
        
        # Load dataset
        try:
            # Try loading from HuggingFace datasets
            self.dataset = load_dataset("arc-benchmark/arc-agi", split=split)
        except Exception:
            # Fallback to minimal synthetic data for testing
            print("Warning: Could not load ARC dataset. Using synthetic data.")
            self.dataset = self._create_synthetic_arc_data()
        
        # Limit tasks for fast iteration
        if self.max_tasks is not None and len(self.dataset) > self.max_tasks:
            np.random.seed(seed)
            indices = np.random.choice(len(self.dataset), self.max_tasks, replace=False)
            self.dataset = [self.dataset[i] for i in indices]
        
        print(f"Loaded {len(self.dataset)} ARC tasks for {split} split")
    
    def _create_synthetic_arc_data(self) -> List[Dict[str, Any]]:
        """Create minimal synthetic ARC data for testing."""
        synthetic_tasks = []
        
        for i in range(10):  # 10 simple tasks
            task = {
                'train': [
                    {
                        'input': np.random.randint(0, 10, (5, 5)).tolist(),
                        'output': np.random.randint(0, 10, (5, 5)).tolist()
                    }
                    for _ in range(3)
                ],
                'test': [
                    {
                        'input': np.random.randint(0, 10, (5, 5)).tolist(),
                        'output': np.random.randint(0, 10, (5, 5)).tolist()
                    }
                ]
            }
            synthetic_tasks.append(task)
        
        return synthetic_tasks
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single ARC task."""
        task = self.dataset[idx]
        
        # Convert to tensors and normalize
        processed_task = self._process_task(task)
        processed_task['task_id'] = idx
        processed_task['split'] = self.split
        
        return processed_task
    
    def _process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Process ARC task into model-ready format."""
        # Convert grids to tensors
        train_inputs = []
        train_outputs = []
        
        for example in task['train']:
            # Normalize grid values to [0, 1]
            input_grid = np.array(example['input'], dtype=np.float32) / 9.0
            output_grid = np.array(example['output'], dtype=np.float32) / 9.0
            
            train_inputs.append(torch.FloatTensor(input_grid))
            train_outputs.append(torch.FloatTensor(output_grid))
        
        test_inputs = []
        test_outputs = []
        
        for example in task['test']:
            input_grid = np.array(example['input'], dtype=np.float32) / 9.0
            output_grid = np.array(example['output'], dtype=np.float32) / 9.0
            
            test_inputs.append(torch.FloatTensor(input_grid))
            test_outputs.append(torch.FloatTensor(output_grid))
        
        return {
            'train_inputs': train_inputs,
            'train_outputs': train_outputs,
            'test_inputs': test_inputs,
            'test_outputs': test_outputs,
            'num_train_examples': len(train_inputs),
            'num_test_examples': len(test_inputs)
        }


def create_arc_task_splits(num_tasks_per_split: int = 3, 
                          seed: int = 42) -> Tuple[ARCDataset, ARCDataset, ARCDataset]:
    """
    Create ARC task splits for continual learning experiments.
    
    Args:
        num_tasks_per_split: Number of tasks per split
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_tasks, val_tasks, test_tasks) datasets
    """
    # Create small splits for fast iteration
    train_tasks = ARCDataset(split="train", max_tasks=num_tasks_per_split, seed=seed)
    val_tasks = ARCDataset(split="validation", max_tasks=num_tasks_per_split, seed=seed+1)
    test_tasks = ARCDataset(split="test", max_tasks=num_tasks_per_split, seed=seed+2)
    
    return train_tasks, val_tasks, test_tasks


def create_continual_task_sequence(dataset: ARCDataset, 
                                 num_tasks: int = 3) -> List[ARCDataset]:
    """
    Split dataset into sequential tasks for continual learning.
    
    Args:
        dataset: Original ARC dataset
        num_tasks: Number of sequential tasks to create
        
    Returns:
        List of task datasets in order
    """
    tasks_per_split = len(dataset) // num_tasks
    
    task_datasets = []
    for i in range(num_tasks):
        start_idx = i * tasks_per_split
        end_idx = start_idx + tasks_per_split
        
        # Create subset
        task_data = [dataset[j] for j in range(start_idx, min(end_idx, len(dataset)))]
        
        # Create simple dataset wrapper
        class TaskSubset:
            def __init__(self, data):
                self.data = data
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                return self.data[idx]
        
        task_datasets.append(TaskSubset(task_data))
    
    return task_datasets
