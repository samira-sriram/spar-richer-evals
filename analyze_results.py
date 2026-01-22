# Example Analysis Script
# 
# This notebook demonstrates how to analyze results from Logit Diff Amplification experiments

import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path.cwd()))

from utils import create_experiment_dashboard
from utils.logging_utils import ExperimentLogger

print("Logit Diff Amplification - Results Analysis")
print("=" * 60)

# Example: Load and analyze results
# Replace 'results/your_experiment/experiment.csv' with your actual results file
results_file = "results/test_run/quick_test.csv"

if Path(results_file).exists():
    print(f"\nLoading results from: {results_file}")
    df = pd.read_csv(results_file)
    
    print(f"\nDataset Overview:")
    print(f"  Total Results: {len(df)}")
    print(f"  Unique Prompts: {df['prompt_id'].nunique()}")
    print(f"  Models: {df['model'].unique().tolist()}")
    print(f"  Alpha Values: {sorted(df['alpha'].unique().tolist())}")
    print(f"  Strategies: {df['mitigation_strategy'].unique().tolist()}")
    
    print(f"\nFirst few results:")
    print(df[['prompt_id', 'mitigation_strategy', 'alpha', 'model']].head())
    
    # Generate visualizations
    print(f"\nGenerating visualizations...")
    output_dir = Path(results_file).parent / "analysis"
    create_experiment_dashboard(results_file, str(output_dir))
    print(f"Visualizations saved to: {output_dir}")
    
else:
    print(f"\nNo results file found at: {results_file}")
    print("Run an experiment first using:")
    print("  python experiments/run_jailbreak.py --num_samples 10")
