# Installation Guide

This guide explains how to install the DeepSeek-V3 package for deployment in your own repositories.

## Installation Methods

### Method 1: Install from Source (Development)

For development or when you want to modify the code:

```bash
# Clone the repository
git clone https://github.com/deepseek-ai/DeepSeek-V3.git
cd DeepSeek-V3

# Install in editable mode
pip install -e .
```

### Method 2: Install from Wheel

Build and install the wheel package:

```bash
# Clone the repository
git clone https://github.com/deepseek-ai/DeepSeek-V3.git
cd DeepSeek-V3

# Build the wheel
python -m pip install build
python -m build --wheel

# Install the wheel
pip install dist/deepseek_v3_inference-1.0.0-py3-none-any.whl
```

### Method 3: Install Directly from GitHub

You can install directly from the GitHub repository:

```bash
pip install git+https://github.com/deepseek-ai/DeepSeek-V3.git
```

## System Requirements

- Python 3.10 or higher
- Linux operating system (Mac and Windows are not supported)
- CUDA-compatible GPU (for inference)

## Dependencies

The package automatically installs the following dependencies:

- `torch==2.4.1`
- `triton==3.0.0`
- `transformers==4.46.3`
- `safetensors==0.4.5`

## Verifying Installation

After installation, verify that the package is correctly installed:

```python
import inference
from inference import ModelArgs, Transformer

print("DeepSeek-V3 inference module imported successfully!")
print(f"Available components: {', '.join([x for x in dir(inference) if not x.startswith('_')])}")
```

## Using in Your Repository

Once installed, you can use the DeepSeek-V3 inference components in your own code:

```python
import json
from inference import ModelArgs, Transformer

# Load configuration
with open('/path/to/config.json') as f:
    config = json.load(f)

# Create model instance
model_args = ModelArgs(**config)
model = Transformer(model_args)

# Use the model for inference
# ... (see main README.md for detailed usage)
```

## Troubleshooting

### Import Errors

If you encounter import errors, ensure:
1. You're using Python 3.10 or higher
2. All dependencies are properly installed
3. You're not in the repository root directory when importing (use a different working directory)

### CUDA Issues

If you have CUDA-related issues:
1. Ensure you have a compatible NVIDIA GPU
2. Verify CUDA toolkit is properly installed
3. Check that torch is installed with CUDA support: `python -c "import torch; print(torch.cuda.is_available())"`

## Development Installation

For development purposes, install with optional development dependencies:

```bash
pip install -e ".[dev]"
```

This includes additional tools like `pytest`, `black`, and `flake8` for testing and code formatting.

## Uninstallation

To remove the package:

```bash
pip uninstall deepseek-v3-inference
```

## Additional Resources

- [Main README](README.md) - General information about DeepSeek-V3
- [Model Weights Guide](README_WEIGHTS.md) - Information about model weights
- [License Information](LICENSE-CODE) - Code license details
