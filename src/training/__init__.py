"""
Training Components

Continual training loop and experiment orchestration for TRM models.
Supports baseline, replay, and prioritized replay methods.
"""

from .trainer import Trainer, ContinualTrainer
from .experiment import Experiment, ExperimentConfig

__all__ = ['Trainer', 'ContinualTrainer', 'Experiment', 'ExperimentConfig']
