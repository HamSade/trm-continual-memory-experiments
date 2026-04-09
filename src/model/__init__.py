"""
TRM Model Loading and Wrappers

Provides clean interfaces for loading and using Tiny Recursive Models
in continual learning experiments.
"""

from .trm_loader import TRMModel, load_trm_from_huggingface

__all__ = ['TRMModel', 'load_trm_from_huggingface']
