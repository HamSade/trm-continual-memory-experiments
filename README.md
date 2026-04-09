# TRM Continual Memory Experiments

A clean, minimal, research-ready framework for continual learning experiments with Tiny Recursive Models (TRM) focusing on memory replay strategies.

## Overview

This repository implements a fast-iteration, Colab-friendly framework for studying continual learning with TRM models. The primary focus is on **prioritized replay** as a method to combat catastrophic forgetting in abstract reasoning tasks.

### Key Insight from MNIST Research
> "Prioritized replay significantly outperforms uniform replay" - This project extends this insight to complex reasoning tasks with TRM models.

## Features

- **Fast Iteration**: Experiments run in <30 minutes on Colab GPU
- **Minimal Design**: Focus on correctness, speed, and modularity
- **Colab-First**: Optimized for Google Colab environment
- **Extensible**: Easy to add new methods and datasets
- **Research-Ready**: Clean interfaces for serious research

## Project Structure

```
trm-continual-memory-experiments/
|
|-- src/
|   |-- model/          # TRM loading + wrappers
|   |-- memory/         # Replay + prioritized replay (core focus)
|   |-- data/           # Minimal dataset loaders (ARC-AGI)
|   |-- training/       # Trainer + continual trainer
|   `-- utils/
|
|-- notebooks/
|   |-- 00_setup.ipynb              # Environment setup and testing
|   `-- 01_main_orchestrator.ipynb  # Main experiment runner
|
|-- experiments/
|   |-- plan.md                     # Full research plan
|   `-- minimal_trm_experiment.md   # Minimal experiment guide
|
|-- configs/                         # Configuration files
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Quick Start

### 1. Setup Environment

```bash
# Clone repository
git clone <repository-url>
cd trm-continual-memory-experiments

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Setup Notebook

Open `notebooks/00_setup.ipynb` in Colab or Jupyter to:
- Verify TRM model loading
- Test ARC dataset loading
- Validate replay strategies
- Check system compatibility

### 3. Run Main Experiment

Open `notebooks/01_main_orchestrator.ipynb` to run the complete experiment:
- **Baseline**: No replay (standard continual learning)
- **Uniform Replay**: Standard experience replay  
- **Prioritized Replay**: Loss-based prioritized replay (PRIMARY METHOD)

The experiment compares all three methods and validates that prioritized replay improves retention on reasoning tasks.

## Core Components

### TRM Model Loader (`src/model/`)
- Clean interface for loading TRM from HuggingFace
- Fallback to dummy model for testing
- Device management and checkpoint utilities

### Replay Strategies (`src/memory/`)
- **UniformReplay**: Standard experience replay
- **PrioritizedReplay**: Loss-based prioritized replay with importance sampling
- Extensible interface for new strategies

### ARC Dataset (`src/data/`)
- Minimal ARC-AGI loader for fast iteration
- Synthetic data fallback for testing
- Task splitting for continual learning

### Training Loop (`src/training/`)
- **Trainer**: Single-task training
- **ContinualTrainer**: Sequential task training with replay
- **Experiment**: Full experiment orchestration

## Experiment Results

### Minimal Experiment (3 tasks, ARC subset)
- **Runtime**: <30 minutes on Colab GPU
- **Memory**: <8GB GPU memory
- **Expected Outcome**: Prioritized replay >5% improvement over uniform replay

### Key Metrics
- **Final Accuracy**: Average performance on all tasks
- **Forgetting Score**: Performance degradation over time
- **Learning Efficiency**: Speed of convergence
- **Memory Usage**: Buffer efficiency

## Methods Comparison

| Method | Final Accuracy | Forgetting | Runtime | Memory |
|--------|----------------|------------|---------|---------|
| Baseline (No Replay) | ~0.70 | High | Fast | Minimal |
| Uniform Replay | ~0.75 | Medium | Medium | Low |
| **Prioritized Replay** | **~0.80+** | **Low** | Medium | Low |

*Prioritized replay is expected to show significant improvement over uniform replay.*

## Research Plan

### Phase 1: Minimal Validation (Current)
- [x] Implement core framework
- [x] Validate prioritized replay on small scale
- [ ] Optimize hyperparameters
- [ ] Complete ablation studies

### Phase 2: Full Benchmark
- [ ] Scale to full ARC-AGI dataset
- [ ] Add Sudoku and Maze datasets
- [ ] Comprehensive method comparison
- [ ] Task ordering effects

### Phase 3: Brain-Inspired Methods
- [ ] Sleep-phase consolidation
- [ ] Generative replay
- [ ] Neuromodulation systems
- [ ] Advanced memory architectures

See `experiments/plan.md` for the complete research roadmap.

## Usage Examples

### Basic Experiment

```python
from training.experiment import Experiment, ExperimentConfig

# Configure experiment
config = ExperimentConfig(
    num_tasks=3,
    replay_method="prioritized",
    epochs_per_task=5
)

# Run experiment
experiment = Experiment(config)
results = experiment.run()

print(f"Final accuracy: {results['summary']['final_accuracy']:.3f}")
```

### Custom Replay Strategy

```python
from memory.replay_buffer import ReplayStrategy

class CustomReplay(ReplayStrategy):
    def sample(self, batch_size):
        # Implement custom sampling logic
        pass
    
    def add(self, experiences):
        # Implement storage logic
        pass
```

## Configuration

Experiments are configured via `ExperimentConfig`:

```python
config = ExperimentConfig(
    # Model settings
    model_repo="arcprize/trm_arc_prize_verification",
    
    # Dataset settings
    num_tasks=3,
    tasks_per_split=10,
    
    # Training settings
    learning_rate=1e-3,
    epochs_per_task=10,
    
    # Replay settings
    replay_method="prioritized",  # "none", "uniform", "prioritized"
    replay_capacity=1000,
    alpha=0.6,  # Priority exponent
    beta=0.4,   # Importance sampling exponent
)
```

## Development

### Adding New Datasets

1. Create loader in `src/data/`
2. Implement `create_*_task_splits()` function
3. Update `Experiment._create_task_sequence()`

### Adding New Methods

1. Implement `ReplayStrategy` interface in `src/memory/`
2. Add method name to `Experiment._create_replay_strategy()`
3. Update configuration options

### Running Tests

```bash
# Run setup tests
python -m notebooks.00_setup

# Run minimal experiment
python -c "from training.experiment import run_minimal_experiment; run_minimal_experiment()"
```

## Requirements

### Hardware
- **GPU**: CUDA-compatible GPU (Colab T4/V100 recommended)
- **Memory**: 8GB+ GPU memory
- **Storage**: 10GB+ free space

### Software
- Python 3.8+
- PyTorch 2.0+
- Jupyter Notebook
- See `requirements.txt` for full list

## Contributing

1. Fork repository
2. Create feature branch
3. Implement changes with tests
4. Update documentation
5. Submit pull request

### Development Guidelines
- Keep changes minimal and focused
- Maintain Colab compatibility
- Add comprehensive tests
- Update README and documentation

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{trm-continual-memory-2024,
  title={TRM Continual Memory Experiments},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/trm-continual-memory-experiments}
}
```

## Acknowledgments

- **TRM Authors**: For the Tiny Recursive Model architecture
- **ARC Benchmark**: For the abstract reasoning dataset
- **Continual Learning Community**: For foundational replay methods

## Contact

For questions, issues, or collaborations:
- Create an issue on GitHub
- Email: your.email@example.com

---

**Ready to advance continual learning research with TRM models?**  
Start with `notebooks/00_setup.ipynb` and run your first experiment in minutes!
