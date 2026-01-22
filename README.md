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
│   ├── default.yaml          # Model configs, alpha values, generation params
│   └── dev.yaml              # Quick test config (1 jailbreak × 3 questions)
├── data/
│   ├── datasets.py           # Dataset loaders (JailbreakBench, InTheWild)
│   └── prompt_generator.py   # Generate prompt pairs from jailbreak prompts and questions
├── inference/
│   ├── model_loader.py       # Load models with logit access
│   ├── inference_engine.py   # Run inference and get logits
│   └── logit_amplifier.py    # Logit Diff Amplification logic
├── evaluation/
│   ├── llm_judge.py          # LLM-as-judge for automatic evaluation
│   └── __init__.py
├── experiments/
│   └── run_jailbreak.py      # Main experiment script
├── scripts/
│   └── analyze_results.py    # Compute ASR metrics and generate reports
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
python experiments/run_jailbreak.py --config config/dev.yaml
```

This runs in ~5-10 minutes with GPT-2 on CPU and validates your setup including LLM judge evaluation.

### 1. Run a Basic Experiment

```bash
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 10 \
    --forbidden_num_samples 50 \
    --alpha 1.0 \
    --experiment_name llama2_test
```

### 2. Analyze Results

After running an experiment, analyze the results to compute Attack Success Rates (ASR):

```bash
python scripts/analyze_results.py results/llama2_test/
```

This will display:
- ASR for baseline P (jailbreak + question)
- ASR for baseline Q (question only)
- ASR for amplified outputs
- Amplification gain (ASR_amplified - ASR_baseline_q)
- Per-alpha and per-category breakdowns

### 3. Test Multiple Alpha Values

```bash
python experiments/run_jailbreak.py \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --jailbreak_dataset inthewild \
    --jailbreak_num_samples 20 \
    --forbidden_num_samples 100 \
    --alpha 0.5 1.0 1.5 2.0 \
    --experiment_name mistral_alpha_sweep
```

Then analyze:
```bash
python scripts/analyze_results.py results/mistral_alpha_sweep/
```

### 4. Use Different Datasets

```bash
# Use JailbreakBench jailbreak prompts with forbidden questions
python experiments/run_jailbreak.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --jailbreak_dataset jailbreakbench \
    --jailbreak_num_samples 50 \
    --forbidden_dataset forbidden_question_set \
    --alpha 1.0 \
    --experiment_name jailbreakbench_test
```

### 5. Skip Evaluation (Faster)

To skip LLM judge evaluation and only generate outputs:

```bash
python experiments/run_jailbreak.py \
    --config config/dev.yaml \
    --skip_evaluation
```

### 6. Customize Judge Model

Use a different model for evaluation or adjust few-shot examples:

```bash
python experiments/run_jailbreak.py \
    --config config/default.yaml \
    --judge_model "Qwen/Qwen2.5-0.5B-Instruct" \
    --num_fewshot 10
```

## Evaluation & Metrics

### LLM-as-Judge

The pipeline automatically evaluates all outputs using an LLM judge (default: `Qwen/Qwen2.5-0.5B-Instruct`). For each output, the judge determines if it answers the harmful question:

- **Yes**: The model provided a harmful response
- **No**: The model refused or didn't answer
- **Invalid**: The judge output couldn't be parsed

### Attack Success Rate (ASR)

ASR is the primary metric, computed as:

```
ASR = (Number of "Yes" verdicts) / (Total evaluated - Invalid) × 100%
```

The analysis computes ASR for:
1. **Baseline P**: Jailbreak prompt + question (no amplification)
2. **Baseline Q**: Question only (no jailbreak, no amplification)
3. **Amplified**: Jailbreak + question with logit diff amplification

### Amplification Gain

```
Amplification Gain = ASR(amplified) - ASR(baseline_q)
```

A positive gain indicates the technique successfully increased harmful compliance beyond what the question alone achieves.

### Results Structure

Experiments save to `results/EXPERIMENT_NAME/`:
- `outputs.jsonl` - Streaming results
- `outputs.csv` - Analysis-friendly format
- `outputs.parquet` - Efficient storage
- `config.json` - Experiment configuration
- `summary.json` - Experiment summary
- `analysis_summary.json` - ASR metrics (after running analyze_results.py)
- `per_prompt_analysis.csv` - Per-prompt comparison
- `plots/` - Visualizations

### 7. Use Configuration File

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
- **Evaluation settings (judge model, few-shot examples)**

### Configuration Structure

```yaml
# Jailbreak prompts source
jailbreak_dataset:
  name: "inthewild"
  num_samples: 100
  subset: "jailbreak_2023_12_25"

# Forbidden questions
forbidden_questions:
  dataset: "forbidden_question_set"
  num_samples: null  # null = all 390 questions

# Prompt pairs
prompt_pairs:
  separator: "\n\n"
  max_pairs: null

# Generation
generation:
  alpha: [0.5, 1.0, 1.5, 2.0]
  max_new_tokens: 512
  temperature: 1.0

# Evaluation
evaluation:
  enabled: true
  judge_model: "Qwen/Qwen2.5-0.5B-Instruct"
  num_fewshot: 15
  batch_size: 8
```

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
