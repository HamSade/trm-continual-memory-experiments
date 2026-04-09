"""
Minimal Dataset Loaders

Focused on ARC-AGI dataset for fast continual learning experiments.
Start small, iterate quickly.
"""

from .arc_loader import ARCDataset, create_arc_task_splits

__all__ = ['ARCDataset', 'create_arc_task_splits']
