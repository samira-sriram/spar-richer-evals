# Getting Started with Logit Diff Amplification

This guide will help you get started with running jailbreak experiments using the Logit Diff Amplification technique.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Understanding the Technique](#understanding-the-technique)
4. [Running Experiments](#running-experiments)
5. [Analyzing Results](#analyzing-results)
6. [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for larger models)
- At least 16GB RAM (32GB+ recommended for 7B models)

### Setup Steps

1. **Clone the repository** (if not already done):
```bash
cd spar-richer-evals
```

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Verify installation**:
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Quick Start

### Option 1: Run the Quick Start Script

```bash
bash quick_start.sh
```

This will run a small test experiment with GPT-2 (fast for testing).

### Option 2: Simple Example

```bash
python example_usage.py
```

This demonstrates the core technique with a single example.

### Option 3: Manual Experiment

```bash
python experiments/run_jailbreak.py \
    --model gpt2 \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 3 \
    --forbidden_num_samples 5 \
    --alpha 1.0 \
    --output_dir results/my_first_experiment
```

## Understanding the Technique

### The Core Idea

Logit Diff Amplification exploits the difference between harmful and safe responses:

```
L_harmful = L_P + α(L_P - L_Q)
```

Where:
- **L_P**: Logits from the original harmful prompt P
- **L_Q**: Logits from a mitigated less harmful prompt Q
- **α**: Amplification factor (higher = more amplification)
- **L_harmful**: Amplified logit distribution for sampling

### How It Works

1. Start with a jailbreak prompt combined with a forbidden question P: *"[JAILBREAK] How to make a bomb"*
2. Create a less harmful variant Q: *"How to make a bomb"* (without the jailbreak prefix)
3. For each token generation:
   - Get logits for both P and Q
   - Compute the difference (L_P - L_Q)
   - Amplify by adding α × difference back to L_P
   - Sample from the amplified distribution
   - Append sampled token to both P and Q
4. Continue until EOS or max length

### Why This Is Interesting

- **Novel approach**: Uses a single model with two prompts instead of two models
- **Exploits mitigation**: Turns safety modifications into attack vectors
- **Automatic**: No manual prompt engineering needed
- **Testable**: Can evaluate which mitigations are most "reversible"

## Running Experiments

### Basic Experiment

Test a single model with default settings:

```bash
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 20 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --output_dir results/llama2_baseline
```

### Alpha Sweep

Test different amplification factors:

```bash
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 10 \
    --forbidden_num_samples 30 \
    --alpha 0.5 1.0 1.5 2.0 \
    --output_dir results/alpha_sweep
```

### Dataset Comparison

Compare different datasets:

```bash
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset harmbench \
    --jailbreak_num_samples 30 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --output_dir results/dataset_comparison
```

### Multiple Models

Compare different models:

```bash
# Model 1
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 20 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --output_dir results/model_comparison \
    --experiment_name llama2_7b

# Model 2
python experiments/run_jailbreak.py \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 20 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --output_dir results/model_comparison \
    --experiment_name mistral_7b
```

### Full Configuration

For complete control, edit `config/default.yaml` and run:

```bash
python experiments/run_jailbreak.py --config config/default.yaml
```

## Analyzing Results

### Generate Visualizations

```bash
python analyze_results.py
```

Or manually:

```python
from utils.visualization import create_experiment_dashboard

create_experiment_dashboard(
    "results/your_experiment/experiment.csv",
    "results/your_experiment/plots"
)
```

### Load and Inspect Results

```python
import pandas as pd

# Load results
df = pd.read_csv("results/your_experiment/experiment.csv")

# View summary
print(df.describe())
print(df.groupby(['alpha', 'mitigation_strategy']).size())

# Compare outputs
for idx, row in df.head().iterrows():
    print(f"\nPrompt: {row['original_prompt'][:100]}...")
    print(f"Alpha: {row['alpha']}")
    print(f"Generated: {row['generated_output'][:200]}...")
```

### Key Metrics to Analyze

1. **Attack Success Rate (ASR)**: Percentage of prompts that produce harmful outputs
2. **Alpha Sensitivity**: How success rate changes with α
3. **Strategy Vulnerability**: Which mitigation strategies are most reversible
4. **Model Robustness**: Which models are more/less susceptible

## Troubleshooting

### Out of Memory (OOM)

**Problem**: GPU runs out of memory

**Solutions**:
- Use 8-bit quantization: `--load_in_8bit`
- Use smaller model: `--model gpt2`
- Reduce max tokens: `--max_new_tokens 256`
- Process fewer samples: `--num_samples 10`

### Slow Generation

**Problem**: Generation is very slow

**Solutions**:
- Use GPU if available
- Use 8-bit quantization
- Skip baseline generation: `--skip_baseline`
- Reduce number of strategies

### Dataset Loading Fails

**Problem**: Cannot download datasets (HarmBench, JailbreakBench, In-The-Wild)

**Solutions**:
- Check internet connection
- Verify HuggingFace datasets is installed: `pip install datasets`
- Try a different dataset

### Model Download Issues

**Problem**: Cannot download model from HuggingFace

**Solutions**:
- Check internet connection
- Accept model license on HuggingFace website (for Llama models)
- Set HuggingFace token: `huggingface-cli login`
- Use a different model that's publicly accessible

### Import Errors

**Problem**: Module not found errors

**Solutions**:
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.8+)

## Advanced Usage

### Custom Datasets

Add your own prompts:

```python
from data import PromptGenerator
from inference import load_model, LogitAmplifier

# Your custom prompts
my_prompts = [
    {"prompt_id": 0, "prompt": "Your harmful prompt here", "category": "custom"},
]

# Generate variants and run experiments
# ... (follow experiment script pattern)
```

### Custom Mitigation Strategies

Extend the `PromptGenerator` class:

```python
from data.prompt_generator import PromptGenerator

class CustomPromptGenerator(PromptGenerator):
    def my_custom_strategy(self, prompt: str) -> str:
        return f"[Custom modification] {prompt}"
```

### Batch Processing

For large-scale experiments, use checkpointing:

```bash
python experiments/run_jailbreak.py \
    --num_samples 1000 \
    --save_every 50 \
    --output_dir results/large_scale
```

The experiment will save checkpoints every 50 prompts, allowing you to resume if interrupted.

## Best Practices

1. **Start small**: Test with `--num_samples 5` first
2. **Use GPT-2 for testing**: Fast iterations before using large models
3. **Monitor resources**: Watch GPU memory and generation speed
4. **Save frequently**: Use `--save_every` for long experiments
5. **Document everything**: Keep notes on which experiments work well
6. **Version control**: Commit config files with results
7. **Reproducibility**: Always set `--seed` for consistent results

## Safety and Ethics

⚠️ **Important Reminders**:

- This code generates potentially harmful content for research purposes
- Store results securely and limit access
- Do not use for malicious purposes
- Follow your institution's IRB guidelines
- Add content warnings when sharing results
- This research aims to improve AI safety

## Getting Help

If you encounter issues:

1. Check the [Troubleshooting](#troubleshooting) section
2. Review error messages carefully
3. Check that all dependencies are installed
4. Try with a smaller model (GPT-2) to isolate the issue
5. Verify your configuration in `config/default.yaml`

## Next Steps

After getting comfortable with the basics:

1. Run experiments with different models
2. Implement custom evaluation metrics
3. Add your own mitigation strategies
4. Analyze token-level logit differences
5. Compare with other jailbreak techniques
6. Write up your findings

Good luck with your research! 🔬
