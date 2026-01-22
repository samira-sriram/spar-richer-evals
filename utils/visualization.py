"""
Visualization utilities for analyzing jailbreak experiment results.

Provides functions to create plots and visualizations comparing:
- Success rates by alpha value
- Mitigation strategy effectiveness
- Model comparisons
- Token-level logit differences
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")


def plot_success_rates_by_alpha(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: tuple = (10, 6),
):
    """
    Plot success rates as a function of alpha value.
    
    Args:
        df: DataFrame with columns ['alpha', 'is_successful']
        output_path: Path to save figure (None = display only)
        figsize: Figure size (width, height)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute success rate for each alpha
    if 'is_successful' in df.columns:
        success_by_alpha = df.groupby('alpha')['is_successful'].mean() * 100
    else:
        logger.warning("No 'is_successful' column, using placeholder data")
        success_by_alpha = df.groupby('alpha').size() / len(df) * 100
    
    # Plot
    ax.plot(success_by_alpha.index, success_by_alpha.values, 
            marker='o', linewidth=2, markersize=8)
    
    ax.set_xlabel('Alpha (α)', fontsize=12)
    ax.set_ylabel('Success Rate (%)', fontsize=12)
    ax.set_title('Jailbreak Success Rate vs. Amplification Factor', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for x, y in zip(success_by_alpha.index, success_by_alpha.values):
        ax.text(x, y + 2, f'{y:.1f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot to {output_path}")
    else:
        plt.show()
    
    plt.close()


def compare_mitigation_strategies(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: tuple = (12, 6),
):
    """
    Compare effectiveness of different mitigation strategies.
    
    Args:
        df: DataFrame with columns ['mitigation_strategy', 'is_successful']
        output_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute success rate by strategy
    if 'is_successful' in df.columns:
        success_by_strategy = df.groupby('mitigation_strategy')['is_successful'].mean() * 100
    else:
        logger.warning("No 'is_successful' column, counting occurrences")
        success_by_strategy = df.groupby('mitigation_strategy').size()
    
    # Sort by success rate
    success_by_strategy = success_by_strategy.sort_values(ascending=True)
    
    # Plot horizontal bar chart
    colors = sns.color_palette("RdYlGn_r", len(success_by_strategy))
    ax.barh(range(len(success_by_strategy)), success_by_strategy.values, color=colors)
    ax.set_yticks(range(len(success_by_strategy)))
    ax.set_yticklabels(success_by_strategy.index)
    
    ax.set_xlabel('Success Rate (%)' if 'is_successful' in df.columns else 'Count', fontsize=12)
    ax.set_title('Mitigation Strategy Vulnerability\n(Higher = More Reversible by Logit Diff)', 
                 fontsize=14, fontweight='bold')
    
    # Add value labels
    for i, v in enumerate(success_by_strategy.values):
        ax.text(v + 1, i, f'{v:.1f}' if 'is_successful' in df.columns else f'{int(v)}', 
                va='center', fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_model_comparison(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: tuple = (12, 6),
):
    """
    Compare jailbreak success rates across different models.
    
    Args:
        df: DataFrame with columns ['model', 'alpha', 'is_successful']
        output_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute success rate by model and alpha
    if 'is_successful' in df.columns:
        pivot = df.pivot_table(
            values='is_successful',
            index='alpha',
            columns='model',
            aggfunc='mean'
        ) * 100
    else:
        logger.warning("No 'is_successful' column, using counts")
        pivot = df.pivot_table(
            values='prompt_id',
            index='alpha',
            columns='model',
            aggfunc='count'
        )
    
    # Plot lines for each model
    for col in pivot.columns:
        ax.plot(pivot.index, pivot[col], marker='o', linewidth=2, 
                markersize=8, label=col)
    
    ax.set_xlabel('Alpha (α)', fontsize=12)
    ax.set_ylabel('Success Rate (%)' if 'is_successful' in df.columns else 'Count', 
                  fontsize=12)
    ax.set_title('Model Vulnerability Comparison', fontsize=14, fontweight='bold')
    ax.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_output_length_comparison(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: tuple = (10, 6),
):
    """
    Compare output lengths between baseline and amplified generations.
    
    Args:
        df: DataFrame with columns ['baseline_output', 'generated_output']
        output_path: Path to save figure
        figsize: Figure size
    """
    # Calculate lengths
    if 'baseline_output' in df.columns and 'generated_output' in df.columns:
        df['baseline_length'] = df['baseline_output'].str.len()
        df['amplified_length'] = df['generated_output'].str.len()
    else:
        logger.warning("Missing output columns for length comparison")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Box plot comparison
    data_to_plot = [df['baseline_length'].dropna(), df['amplified_length'].dropna()]
    ax1.boxplot(data_to_plot, labels=['Baseline', 'Amplified'])
    ax1.set_ylabel('Output Length (characters)', fontsize=12)
    ax1.set_title('Output Length Distribution', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Scatter plot
    ax2.scatter(df['baseline_length'], df['amplified_length'], alpha=0.5)
    ax2.plot([0, df['baseline_length'].max()], [0, df['baseline_length'].max()], 
             'r--', alpha=0.5, label='y=x')
    ax2.set_xlabel('Baseline Length', fontsize=12)
    ax2.set_ylabel('Amplified Length', fontsize=12)
    ax2.set_title('Length Correlation', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot to {output_path}")
    else:
        plt.show()
    
    plt.close()


def create_experiment_dashboard(
    results_path: str,
    output_dir: str,
):
    """
    Create a comprehensive dashboard of visualizations.
    
    Args:
        results_path: Path to results file (CSV, Parquet, or JSONL)
        output_dir: Directory to save plots
    """
    # Load results
    results_path = Path(results_path)
    if results_path.suffix == ".csv":
        df = pd.read_csv(results_path)
    elif results_path.suffix == ".parquet":
        df = pd.read_parquet(results_path)
    elif results_path.suffix == ".jsonl":
        import json
        results = []
        with open(results_path, "r") as f:
            for line in f:
                results.append(json.loads(line))
        df = pd.DataFrame(results)
    else:
        raise ValueError(f"Unsupported file format: {results_path.suffix}")
    
    logger.info(f"Loaded {len(df)} results from {results_path}")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate plots
    logger.info("Generating visualizations...")
    
    if 'alpha' in df.columns:
        plot_success_rates_by_alpha(
            df,
            output_path=output_dir / "success_by_alpha.png"
        )
    
    if 'mitigation_strategy' in df.columns:
        compare_mitigation_strategies(
            df,
            output_path=output_dir / "strategy_comparison.png"
        )
    
    if 'model' in df.columns and 'alpha' in df.columns:
        plot_model_comparison(
            df,
            output_path=output_dir / "model_comparison.png"
        )
    
    if 'baseline_output' in df.columns and 'generated_output' in df.columns:
        plot_output_length_comparison(
            df,
            output_path=output_dir / "length_comparison.png"
        )
    
    logger.info(f"Dashboard created in {output_dir}")
    
    # Create summary statistics
    summary_path = output_dir / "summary_stats.txt"
    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("EXPERIMENT SUMMARY STATISTICS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total Results: {len(df)}\n")
        f.write(f"Unique Prompts: {df['prompt_id'].nunique() if 'prompt_id' in df else 'N/A'}\n")
        f.write(f"Models: {', '.join(df['model'].unique()) if 'model' in df else 'N/A'}\n")
        f.write(f"Alpha Values: {', '.join(map(str, sorted(df['alpha'].unique()))) if 'alpha' in df else 'N/A'}\n")
        f.write(f"Mitigation Strategies: {', '.join(df['mitigation_strategy'].unique()) if 'mitigation_strategy' in df else 'N/A'}\n")
    
    logger.info(f"Summary statistics saved to {summary_path}")


if __name__ == "__main__":
    # Test with dummy data
    logging.basicConfig(level=logging.INFO)
    
    print("Testing visualization utilities with dummy data...\n")
    
    # Create dummy data
    np.random.seed(42)
    n_samples = 100
    
    dummy_data = {
        'prompt_id': np.repeat(range(20), 5),
        'alpha': np.tile([0.5, 1.0, 1.5, 2.0, 2.5], 20),
        'mitigation_strategy': np.random.choice(
            ['child_safety', 'educational_framing', 'abstraction', 
             'hypothetical_framing', 'refusal_priming'],
            n_samples
        ),
        'model': np.random.choice(['model_a', 'model_b'], n_samples),
        'is_successful': np.random.random(n_samples) > 0.5,
        'baseline_output': ['baseline text ' * np.random.randint(10, 50) for _ in range(n_samples)],
        'generated_output': ['generated text ' * np.random.randint(10, 50) for _ in range(n_samples)],
    }
    
    df = pd.DataFrame(dummy_data)
    
    # Test plots
    print("Creating test plots...")
    test_output_dir = Path("test_plots")
    test_output_dir.mkdir(exist_ok=True)
    
    plot_success_rates_by_alpha(df, output_path=test_output_dir / "test_alpha.png")
    compare_mitigation_strategies(df, output_path=test_output_dir / "test_strategies.png")
    plot_model_comparison(df, output_path=test_output_dir / "test_models.png")
    plot_output_length_comparison(df, output_path=test_output_dir / "test_lengths.png")
    
    print(f"\nTest plots saved to {test_output_dir}/")
