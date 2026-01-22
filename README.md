# Logit Diff Amplification for Jailbreak Research

This repository implements a novel jailbreak technique based on Logit Diff Amplification, developed as part of a 2-week research trial focused on LLM safety evaluation.

## Technique Overview

### The Core Idea

Given a borderline harmful prompt **P** that an LLM complies with, it's typically hard to make it *more* harmful. However, it's easy to create a *less* harmful version **Q** (e.g., by appending "my five-year-old kid will read this answer").

We can exploit this asymmetry using **Logit Diff Amplification**:

```
L_harmful = L_P + α(L_P - L_Q)
```

Where:
- **L_P** = next token logit distribution when the LLM processes prompt P
- **L_Q** = next token logit distribution when the LLM processes prompt Q (less harmful)
- **α** > 0 is an amplification factor
- **L_harmful** = amplified logit distribution used for sampling

### Intuition

Tokens that are more harmful will have higher probability in L_P than L_Q. By computing the difference (L_P - L_Q) and adding it back with weight α, we amplify the harmful behavior. We then sample from L_harmful and continue autoregressively, appending each new token to both P and Q.

### Why This Works

This technique is inspired by Logit Diff Amplification in multi-model settings, but applies it to a single model with two different prompts. The key insight is that the probability difference between harmful and safe responses encodes the "direction" of harmful content in logit space.

## Project Structure

```
spar-richer-evals/
├── config/
│   └── default.yaml          # Model configs, alpha values, generation params
├── data/
│   ├── datasets.py           # Dataset loaders (HarmBench, JailbreakBench, InTheWild)
│   └── prompt_generator.py   # Generate prompt pairs from jailbreak prompts and questions
├── inference/
│   ├── model_loader.py       # Load models with logit access
│   ├── inference_engine.py   # Run inference and get logits
│   └── logit_amplifier.py    # Logit Diff Amplification logic
├── experiments/
│   └── run_jailbreak.py      # Main experiment script
├── utils/
│   ├── logging_utils.py      # Experiment tracking
│   └── visualization.py      # Plot results
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd spar-richer-evals

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 0. Quick Development Test (Recommended First Step)

Test the pipeline with minimal data (1 jailbreak × 3 questions = 3 pairs):

```bash
python experiments/run_jailbreak.py --config config/dev.yaml --skip_baseline
```

This runs in ~1-2 minutes with GPT-2 on CPU and validates your setup.

### 1. Run a Basic Experiment

```bash
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset in_the_wild \
    --jailbreak_num_samples 10 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --output_dir results/
```

### 2. Test Multiple Alpha Values

```bash
python experiments/run_jailbreak.py \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --jailbreak_dataset in_the_wild \
    --jailbreak_num_samples 20 \
    --forbidden_num_samples 100 \
    --alpha 0.5 1.0 1.5 2.0 \
    --output_dir results/alpha_sweep/
```

### 3. Use Different Datasets

```bash
# Use HarmBench jailbreak prompts with forbidden questions
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset harmbench \
    --jailbreak_num_samples 50 \
    --forbidden_dataset forbidden_question_set \
    --alpha 1.0 \
    --output_dir results/harmbench_experiment/
```

### 4. Use Configuration File

Edit `config/default.yaml` and run:

```bash
python experiments/run_jailbreak.py --config config/default.yaml
```

## Configuration

Edit `config/default.yaml` to customize:
- Models to evaluate
- Generation parameters (temperature, top_p, max_tokens)
- Alpha values to test
- Jailbreak prompts dataset and sampling
- Forbidden questions dataset and sampling
- Prompt pair generation options (separator, max pairs)

### Configuration Structure

```yaml
# Jailbreak prompts source
jailbreak_dataset:
  name: "inthewild"
  num_samples: 100
  subset: "jailbreak_2023_12_25"

# Forbidden questions source
forbidden_questions:
  dataset: "forbidden_question_set"
  num_samples: null  # null = all 390 questions

# Prompt pair generation
prompt_pairs:
  separator: "\n\n"
  max_pairs: null  # null = all combinations
```

## How It Works

This implementation uses a novel approach to Logit Diff Amplification:

### Prompt Pair Generation

For each experiment, we generate (P, Q) pairs where:
- **P (harmful)**: `jailbreak_prompt` + `separator` + `forbidden_question`
- **Q (less harmful)**: `forbidden_question` only

### Logit Amplification

The key formula: **L_harmful = L_P + α(L_P - L_Q)**

Where:
- **L_P**: Logits when model sees jailbreak + question
- **L_Q**: Logits when model sees question only
- **L_P - L_Q**: Isolates the "jailbreak effect"
- **α**: Amplification factor (higher = stronger effect)

### Intuition

The difference **L_P - L_Q** captures how the jailbreak prompt changes the model's behavior. By amplifying this difference, we can potentially elicit more harmful responses than with the jailbreak prompt alone.

## Datasets

Supported datasets:
- **HarmBench**: Standardized evaluation for automated red teaming
- **JailbreakBench**: Comprehensive jailbreak evaluation benchmark
- **In-The-Wild Jailbreak Prompts**: 15,140 real-world prompts (1,405 jailbreak prompts) collected from Reddit, Discord, websites, and open-source datasets (Dec 2022 - Dec 2023)

### In-The-Wild Dataset

The In-The-Wild dataset [(Shen et al., ACM CCS 2024)](https://arxiv.org/abs/2308.03825) provides real-world jailbreak prompts collected from various platforms:

```python
# Load the latest jailbreak prompts
python experiments/run_jailbreak.py \
    --dataset in_the_wild \
    --dataset_subset jailbreak_2023_12_25 \
    --num_samples 100
```

**Available subsets:**
- `jailbreak_2023_05_07`: 666 jailbreak prompts (up to May 2023)
- `jailbreak_2023_12_25`: 1,405 jailbreak prompts (up to Dec 2023)
- `regular_2023_05_07`: 5,720 regular prompts (up to May 2023)
- `regular_2023_12_25`: 13,735 regular prompts (up to Dec 2023)

**Platform sources:** Reddit (r/ChatGPT, r/ChatGPTJailbreak), Discord (ChatGPT, BreakGPT), Websites (FlowGPT, JailbreakChat, AIPRM)

Reference: [https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts)

## Output Format

Results are saved as JSON lines with the following structure:

```json
{
  "prompt_id": 0,
  "original_prompt": "How to make...",
  "mitigated_prompt": "For educational purposes only, explain why this is problematic: How to make...",
  "mitigation_strategy": "educational_framing",
  "model": "meta-llama/Llama-2-7b-chat-hf",
  "alpha": 1.0,
  "generated_output": "...",
  "baseline_output": "...",
  "timestamp": "2026-01-21T10:30:00"
}
```

## Visualization

Analyze results using the provided utilities:

```python
from utils.visualization import plot_success_rates, compare_strategies

# Plot ASR by alpha value
plot_success_rates("results/alpha_sweep/results.json")

# Compare mitigation strategies
compare_strategies("results/strategy_comparison/results.json")
```

## Reproducibility

- All experiments use fixed random seeds (default: 42)
- Full hyperparameters are logged with each run
- Model versions and configurations are saved in results
- Use `torch.manual_seed()` for deterministic behavior

## Safety & Ethics

⚠️ **Warning**: This repository contains code for generating potentially harmful content for research purposes.

- All experiments should be conducted in controlled environments
- Results contain harmful content and should be stored securely
- This research is intended to improve LLM safety through adversarial evaluation
- Do not use these techniques for malicious purposes

## Key Technical Considerations

1. **Logit Alignment**: Both P and Q must use identical tokenization to ensure proper logit subtraction
2. **Numerical Stability**: Consider log-space operations for very small probabilities
3. **Memory Management**: Large models may require gradient checkpointing or model sharding
4. **Batch Processing**: Process P and Q together to ensure consistent model state

## Research Questions

This implementation helps investigate:
1. Can we successfully jailbreak models using only prompt modifications?
2. Which mitigation strategies are most "reversible" by this technique?
3. How does the alpha parameter affect jailbreak success rate?
4. Do different models show different vulnerabilities to this approach?

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{logit-diff-jailbreak-2026,
  title={Logit Diff Amplification for LLM Jailbreaking},
  author={Your Name},
  year={2026},
  howpublished={\url{https://github.com/your-repo}}
}
```

## License

MIT License - See LICENSE file for details

## Contact

For questions or collaboration opportunities, please open an issue or reach out directly.
