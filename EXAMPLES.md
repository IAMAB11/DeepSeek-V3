# Usage Examples

This document provides examples of how to use the DeepSeek-V3 package in your own repositories after installation.

## Basic Import and Setup

```python
import json
from inference import ModelArgs, Transformer, act_quant, weight_dequant, fp8_gemm

# Load model configuration
config_path = "path/to/config_671B.json"
with open(config_path, 'r') as f:
    config = json.load(f)

# Initialize model arguments
model_args = ModelArgs(**config)
print(f"Model configuration loaded: {model_args.n_layers} layers, {model_args.dim} dimensions")
```

## Loading a Model

```python
import torch
from inference import ModelArgs, Transformer
from safetensors.torch import load_model

# Create model instance
model_args = ModelArgs(
    max_batch_size=1,
    max_seq_len=4096,
    dtype="bf16",
    vocab_size=102400,
    dim=2048,
    # ... other parameters
)

model = Transformer(model_args)

# Load weights
checkpoint_path = "/path/to/model/checkpoint"
load_model(model, checkpoint_path)

model.eval()  # Set to evaluation mode
```

## Using in Another Repository

Here's how you might use DeepSeek-V3 as a dependency in your own project:

### 1. Add to requirements.txt

```
deepseek-v3-inference @ git+https://github.com/deepseek-ai/DeepSeek-V3.git
```

### 2. Create a wrapper class

```python
# my_project/models/deepseek_wrapper.py
import json
from pathlib import Path
from inference import ModelArgs, Transformer

class DeepSeekV3Model:
    def __init__(self, config_path, checkpoint_path):
        """Initialize DeepSeek-V3 model wrapper."""
        self.config_path = Path(config_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load model configuration and weights."""
        # Load configuration
        with open(self.config_path) as f:
            config = json.load(f)
        
        # Create model
        model_args = ModelArgs(**config)
        self.model = Transformer(model_args)
        
        # Load weights (implementation depends on your checkpoint format)
        # load_model(self.model, self.checkpoint_path)
        
        self.model.eval()
    
    def generate(self, input_ids, max_new_tokens=100):
        """Generate text from input tokens."""
        # Implement generation logic
        pass
```

### 3. Use in your application

```python
from my_project.models.deepseek_wrapper import DeepSeekV3Model

# Initialize model
model = DeepSeekV3Model(
    config_path="configs/config_671B.json",
    checkpoint_path="checkpoints/DeepSeek-V3"
)

# Use for inference
# output = model.generate(input_ids)
```

## Working with Configurations

The package includes several pre-configured model sizes:

```python
import json
from pathlib import Path

# Available configurations (if installed from source)
config_files = [
    "inference/configs/config_16B.json",   # 16B parameter model
    "inference/configs/config_236B.json",  # 236B parameter model
    "inference/configs/config_671B.json",  # 671B parameter model
    "inference/configs/config_v3.1.json",  # V3.1 variant
]

# Load a specific configuration
with open("inference/configs/config_16B.json") as f:
    config = json.load(f)
    print(f"Config keys: {list(config.keys())}")
```

## FP8 to BF16 Conversion

If you need to convert FP8 weights to BF16:

```python
from inference.fp8_cast_bf16 import main as fp8_to_bf16

# Convert weights
fp8_to_bf16(
    fp8_path="/path/to/fp8_weights",
    bf16_path="/path/to/output_bf16_weights"
)
```

## Integration Example: FastAPI Server

```python
from fastapi import FastAPI
from pydantic import BaseModel
from inference import ModelArgs, Transformer
import json

app = FastAPI()

# Global model instance
model = None

@app.on_event("startup")
async def load_model():
    global model
    with open("config_671B.json") as f:
        config = json.load(f)
    model_args = ModelArgs(**config)
    model = Transformer(model_args)
    # Load weights here
    model.eval()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.post("/generate")
async def generate(request: GenerateRequest):
    # Implement generation logic
    # result = model.generate(...)
    return {"generated_text": "..."}
```

## Integration Example: Batch Processing Script

```python
import json
from pathlib import Path
from inference import ModelArgs, Transformer

def process_batch(input_file, output_file, config_path):
    """Process a batch of inputs using DeepSeek-V3."""
    # Load model
    with open(config_path) as f:
        config = json.load(f)
    
    model_args = ModelArgs(**config)
    model = Transformer(model_args)
    model.eval()
    
    # Process inputs
    with open(input_file) as f:
        inputs = [line.strip() for line in f]
    
    results = []
    for inp in inputs:
        # Process each input
        # result = model.generate(inp)
        results.append(result)
    
    # Save results
    with open(output_file, 'w') as f:
        for result in results:
            f.write(f"{result}\n")

if __name__ == "__main__":
    process_batch(
        "inputs.txt",
        "outputs.txt",
        "config_671B.json"
    )
```

## Best Practices

1. **Memory Management**: DeepSeek-V3 is a large model. Monitor GPU memory usage and adjust batch sizes accordingly.

2. **Configuration**: Keep model configurations in separate JSON files for easy management.

3. **Error Handling**: Wrap model calls in try-except blocks for production use.

4. **Caching**: Cache loaded models to avoid reloading for multiple requests.

5. **Distributed Inference**: For large models, consider using torch.distributed for multi-GPU inference.

## Additional Resources

- [Installation Guide](INSTALL.md) - How to install the package
- [Main README](README.md) - General information and official inference examples
- [Model Weights](README_WEIGHTS.md) - Information about downloading and using model weights
