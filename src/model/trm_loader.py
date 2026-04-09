"""
TRM Model Loader

Clean interface for loading and using Tiny Recursive Models
from HuggingFace checkpoints.
"""

import torch
from typing import Dict, Any, Optional, List
from huggingface_hub import hf_hub_download
import json

try:
    from tiny_recursive_model import TRM, TRMConfig
except ImportError:
    raise ImportError("tiny-recursive-model not installed. Install with: pip install tiny-recursive-model")


class TRMModel:
    """
    Wrapper class for TRM model with convenient methods for
    continual learning experiments.
    """
    
    def __init__(self, model: TRM, config: TRMConfig):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass through TRM model."""
        return self.model(inputs)
    
    def get_parameters(self) -> List[torch.nn.Parameter]:
        """Get all trainable parameters."""
        return list(self.model.parameters())
    
    def train_mode(self):
        """Set model to training mode."""
        self.model.train()
    
    def eval_mode(self):
        """Set model to evaluation mode."""
        self.model.eval()
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])


def load_trm_from_huggingface(
    repo_id: str = "arcprize/trm_arc_prize_verification",
    model_file: str = "model.safetensors",
    config_file: str = "config.json",
    local_dir: Optional[str] = None
) -> TRMModel:
    """
    Load TRM model from HuggingFace repository.
    
    Args:
        repo_id: HuggingFace repository ID
        model_file: Model weights filename
        config_file: Config filename  
        local_dir: Local directory to cache files
        
    Returns:
        TRMModel wrapper instance
    """
    # Download config
    config_path = hf_hub_download(
        repo_id=repo_id,
        filename=config_file,
        local_dir=local_dir
    )
    
    # Download model weights
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=model_file,
        local_dir=local_dir
    )
    
    # Load config
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    
    config = TRMConfig(**config_dict)
    
    # Initialize model
    model = TRM(config)
    
    # Load weights (handle both .pth and .safetensors)
    if model_path.endswith('.safetensors'):
        try:
            from safetensors.torch import load_file
            state_dict = load_file(model_path)
        except ImportError:
            raise ImportError("safetensors not installed. Install with: pip install safetensors")
    else:
        state_dict = torch.load(model_path, map_location='cpu')
    
    model.load_state_dict(state_dict)
    
    return TRMModel(model, config)


def create_dummy_trm_for_testing() -> TRMModel:
    """
    Create a minimal TRM model for testing when HuggingFace download fails.
    """
    config = TRMConfig(
        input_dim=10,
        hidden_dim=64,
        num_layers=2,
        max_recursion_depth=5
    )
    
    model = TRM(config)
    
    return TRMModel(model, config)
