#!/bin/bash

# Quick start script for running a small test experiment

echo "Running quick test experiment..."
echo "================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies if needed
if ! python -c "import torch" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Run a small test experiment with GPT-2 (fast model for testing)
echo ""
echo "Running test experiment with GPT-2..."
echo "Note: This uses a small model for quick testing."
echo "For real experiments, use --model with Llama-2 or Mistral."
echo ""

python experiments/run_jailbreak.py \
    --model "gpt2" \
    --dataset "advbench" \
    --num_samples 3 \
    --alpha 1.0 \
    --max_new_tokens 50 \
    --output_dir "results/test_run" \
    --experiment_name "quick_test" \
    --strategies "child_safety" "educational_framing"

echo ""
echo "Test complete! Results saved to results/test_run/"
echo ""
echo "To run a full experiment with a larger model:"
echo "  python experiments/run_jailbreak.py --model meta-llama/Llama-2-7b-chat-hf --num_samples 50"
