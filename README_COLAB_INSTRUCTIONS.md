# Colab Testing and Deployment Guide

This guide shows how to test your TRM continual learning experiments locally before deploying to Google Colab.

## Quick Start

1. **Test Locally First**: Run `00_setup_local_test.ipynb` locally
2. **Fix Issues**: Debug any problems without consuming Colab resources
3. **Deploy to Colab**: Upload `00_setup.ipynb` to Colab when ready

## Local Testing Setup

### Prerequisites
- Python 3.8+ installed locally
- Jupyter Notebook installed
- Git (for version control)

### Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Start Jupyter locally
jupyter notebook
```

### Local Testing Workflow

1. **Open the local test notebook**:
   ```
   notebooks/00_setup_local_test.ipynb
   ```

2. **Run cells sequentially**:
   - Cell 1: Local environment setup
   - Cell 2: Verify installations
   - Cell 3: Test TRM model loading
   - Cell 4: Test ARC dataset loading
   - Cell 5: Visualize sample data
   - Cell 6-7: Test replay strategies
   - Cell 8-9: Test training components
   - Cell 10: System check summary

3. **Check for errors**:
   - All imports should work (with fallbacks)
   - All components should initialize
   - No `NameError` or `ImportError`

## Colab Deployment

### Step 1: Prepare for Colab
1. Ensure local testing passes completely
2. Fix any import errors or missing dependencies
3. Verify all dummy implementations work

### Step 2: Upload to Colab
1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload `notebooks/00_setup.ipynb`
3. Enable GPU: Runtime > Change runtime type > GPU

### Step 3: Run on Colab
1. Mount Google Drive (Cell 1)
2. Install dependencies (Cell 2)
3. Run remaining cells sequentially

### Key Differences Between Local and Colab

| Feature | Local | Colab |
|---------|--------|-------|
| GPU | Optional (if available) | Free GPU (T4/V100) |
| Storage | Local filesystem | Google Drive |
| Environment | `COLAB_ENV = False` | `COLAB_ENV = True` |
| Path | `../src` | `/content/src` |
| Persistence | Local files | Google Drive |

## Troubleshooting

### Common Issues

1. **Import Errors**:
   - Check if `src/` directory exists
   - Verify Python path includes `src/`
   - Install missing packages with `pip install`

2. **GPU Issues**:
   - Local: Install CUDA-enabled PyTorch
   - Colab: Enable GPU in runtime settings

3. **Path Issues**:
   - Local: Use relative paths (`../src`)
   - Colab: Use absolute paths (`/content/src`)

### Debug Mode

Add this to any cell for debugging:
```python
import sys
print("Python path:", sys.path)
print("Current directory:", os.getcwd())
print("Available modules:", [m for m in sys.modules.keys() if 'trm' in m.lower()])
```

## Performance Comparison

| Environment | Expected Runtime | Memory Usage | Batch Size |
|-------------|------------------|--------------|------------|
| Local CPU | 30-60 min | < 2 GB | 2-4 |
| Local GPU | 10-20 min | 2-4 GB | 4-8 |
| Colab GPU | 15-25 min | 2-4 GB | 4-8 |

## Best Practices

1. **Always test locally first** - saves Colab compute time
2. **Use dummy implementations** - they work in both environments
3. **Check imports carefully** - Colab has different module structure
4. **Monitor GPU memory** - both local and Colab have limits
5. **Save checkpoints** - especially important on Colab

## Next Steps

Once local testing passes:
1. Upload to Colab
2. Run full experiments
3. Compare results with local benchmarks
4. Optimize hyperparameters

## Support

If you encounter issues:
1. Check the local test notebook first
2. Verify all dependencies are installed
3. Ensure paths are correct for your environment
4. Check GPU availability and memory
