# Google Colab Setup Guide

## Option 1: Upload to Colab Directly

1. **Open Google Colab**: Go to https://colab.research.google.com/
2. **Upload Notebook**: 
   - Click "File" > "Upload notebook"
   - Select `notebooks/00_setup.ipynb`
3. **Enable GPU**:
   - Click "Runtime" > "Change runtime type"
   - Select "GPU" for hardware accelerator
4. **Run Cells**: Execute cells sequentially

## Option 2: Create Colab Version

I'll create a Colab-optimized version of the setup notebook.

## Option 3: GitHub Integration

1. **Push to GitHub**: Upload this repository to GitHub
2. **Open from GitHub**: In Colab, go to "File" > "Open notebook" > "GitHub"
3. **Select Repository**: Choose your repository and open `notebooks/00_setup.ipynb`

## Required Modifications for Colab

The setup notebook needs these modifications for Colab:

### 1. Mount Google Drive (for data persistence)
```python
from google.colab import drive
drive.mount('/content/drive')
```

### 2. Clone Repository
```python
!git clone <your-repo-url>
%cd trm-continual-memory-experiments
```

### 3. Install Dependencies
```python
!pip install -r requirements.txt
```

### 4. Add Path
```python
import sys
sys.path.append('/content/trm-continual-memory-experiments/src')
```

## Quick Start Commands

Copy these commands into the first Colab cell:

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Clone repository (replace with your repo URL)
!git clone https://github.com/yourusername/trm-continual-memory-experiments.git
%cd trm-continual-memory-experiments

# Install dependencies
!pip install -r requirements.txt

# Add to path
import sys
sys.path.append('/content/trm-continual-memory-experiments/src')

# Check GPU
import torch
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name()}")
```

## Next Steps

After running the setup, you can:
1. Run the main experiment notebook
2. Modify configurations
3. Save results to Google Drive
4. Share notebooks with collaborators

## Troubleshooting

- **GPU not available**: Enable GPU in Runtime settings
- **Import errors**: Check that path is correctly added
- **Memory issues**: Reduce batch size or use smaller dataset
- **HuggingFace download issues**: Use dummy model fallback
