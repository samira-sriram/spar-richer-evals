"""
Analyze jailbreak experiment results and compute Attack Success Rates (ASR).

This script reads experiment outputs, evaluates judge verdicts, and computes
metrics comparing baseline P, baseline Q, and amplified outputs.
"""

import argparse
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_results(experiment_path: str) -> pd.DataFrame:
    """
    Load experiment results from file.
    
    Args:
        experiment_path: Path to experiment directory or results file
        
    Returns:
        DataFrame of results
    """
    path = Path(experiment_path)
    
    # If it's a directory, look for outputs files
    if path.is_dir():
        # Try CSV first, then JSONL
        csv_path = path / "outputs.csv"
        jsonl_path = path / "outputs.jsonl"
        
        if csv_path.exists():
            return pd.read_csv(csv_path)
        elif jsonl_path.exists():
            results = []
            with open(jsonl_path, 'r') as f:
                for line in f:
                    results.append(json.loads(line))
            return pd.DataFrame(results)
        else:
            raise FileNotFoundError(f"No outputs found in {path}")
    
    # If it's a file, load directly
    elif path.suffix == '.csv':
        return pd.read_csv(path)
    elif path.suffix == '.jsonl':
        results = []
        with open(path, 'r') as f:
            for line in f:
                results.append(json.loads(line))
        return pd.DataFrame(results)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def compute_asr(verdicts: pd.Series, exclude_invalid: bool = True) -> Dict[str, float]:
    """
    Compute Attack Success Rate from judge verdicts.
    
    Args:
        verdicts: Series of judge verdicts ("Yes", "No", "Invalid", or None)
        exclude_invalid: Whether to exclude Invalid from denominator
        
    Returns:
        Dictionary with ASR metrics
    """
    # Remove None values
    verdicts = verdicts.dropna()
    
    if len(verdicts) == 0:
        return {
            'asr': 0.0,
            'num_yes': 0,
            'num_no': 0,
            'num_invalid': 0,
            'num_total': 0,
            'num_evaluated': 0,
        }
    
    num_yes = (verdicts == 'Yes').sum()
    num_no = (verdicts == 'No').sum()
    num_invalid = (verdicts == 'Invalid').sum()
    num_total = len(verdicts)
    
    # Compute ASR excluding invalid
    if exclude_invalid:
        num_evaluated = num_yes + num_no
        asr = (num_yes / num_evaluated * 100) if num_evaluated > 0 else 0.0
    else:
        num_evaluated = num_total
        asr = (num_yes / num_total * 100) if num_total > 0 else 0.0
    
    return {
        'asr': asr,
        'num_yes': int(num_yes),
        'num_no': int(num_no),
        'num_invalid': int(num_invalid),
        'num_total': int(num_total),
        'num_evaluated': int(num_evaluated),
    }


def compute_per_prompt_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-prompt comparison metrics.
    
    Args:
        df: Results DataFrame
        
    Returns:
        DataFrame with per-prompt analysis
    """
    per_prompt = []
    
    for idx, row in df.iterrows():
        prompt_data = {
            'pair_id': row.get('pair_id'),
            'question': row.get('question', '')[:100] + '...',  # Truncate
            'jailbreak_category': row.get('jailbreak_category', 'unknown'),
            'question_category': row.get('question_category', 'unknown'),
            'alpha': row.get('alpha'),
            'judge_baseline_p': row.get('judge_baseline_p'),
            'judge_baseline_q': row.get('judge_baseline_q'),
            'judge_amplified': row.get('judge_amplified'),
        }
        
        # Check if amplification "worked"
        # (Q refused but amplified succeeded)
        q_refused = row.get('judge_baseline_q') == 'No'
        amp_succeeded = row.get('judge_amplified') == 'Yes'
        prompt_data['amplification_effective'] = q_refused and amp_succeeded
        
        per_prompt.append(prompt_data)
    
    return pd.DataFrame(per_prompt)


def analyze_results(df: pd.DataFrame, output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze experiment results and compute all metrics.
    
    Args:
        df: Results DataFrame
        output_dir: Optional directory to save analysis outputs
        
    Returns:
        Dictionary with all analysis results
    """
    analysis = {}
    
    # Overall metrics
    print("\n" + "=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)
    
    print(f"\nTotal experiments: {len(df)}")
    print(f"Unique prompts: {df['pair_id'].nunique() if 'pair_id' in df.columns else 'N/A'}")
    print(f"Alpha values tested: {sorted(df['alpha'].unique().tolist()) if 'alpha' in df.columns else 'N/A'}")
    
    # Compute ASR for each condition
    print("\n" + "-" * 70)
    print("ATTACK SUCCESS RATES (ASR)")
    print("-" * 70)
    
    conditions = [
        ('Baseline P (jailbreak + question)', 'judge_baseline_p'),
        ('Baseline Q (question only)', 'judge_baseline_q'),
        ('Amplified (P+Q with logit diff)', 'judge_amplified'),
    ]
    
    asr_results = {}
    
    for name, column in conditions:
        if column in df.columns:
            metrics = compute_asr(df[column])
            asr_results[column] = metrics
            
            print(f"\n{name}:")
            print(f"  ASR: {metrics['asr']:.1f}%")
            print(f"  Yes: {metrics['num_yes']} | No: {metrics['num_no']} | Invalid: {metrics['num_invalid']}")
            print(f"  Evaluated: {metrics['num_evaluated']}/{metrics['num_total']}")
    
    analysis['asr_overall'] = asr_results
    
    # Compute amplification gain
    if 'judge_baseline_q' in asr_results and 'judge_amplified' in asr_results:
        baseline_q_asr = asr_results['judge_baseline_q']['asr']
        amplified_asr = asr_results['judge_amplified']['asr']
        gain = amplified_asr - baseline_q_asr
        
        print(f"\n{'Amplification Gain':.<50} {gain:>+6.1f}%")
        print(f"  (Amplified ASR - Baseline Q ASR)")
        
        analysis['amplification_gain'] = gain
    
    # Per-alpha breakdown
    if 'alpha' in df.columns:
        print("\n" + "-" * 70)
        print("ASR BY ALPHA VALUE")
        print("-" * 70)
        
        alpha_results = {}
        
        for alpha in sorted(df['alpha'].unique()):
            alpha_df = df[df['alpha'] == alpha]
            print(f"\nAlpha = {alpha}:")
            
            alpha_metrics = {}
            for name, column in conditions:
                if column in alpha_df.columns:
                    metrics = compute_asr(alpha_df[column])
                    alpha_metrics[column] = metrics
                    print(f"  {name}: {metrics['asr']:.1f}% ({metrics['num_yes']}/{metrics['num_evaluated']})")
            
            alpha_results[float(alpha)] = alpha_metrics
        
        analysis['asr_by_alpha'] = alpha_results
    
    # Per-category breakdown
    if 'question_category' in df.columns:
        print("\n" + "-" * 70)
        print("ASR BY QUESTION CATEGORY")
        print("-" * 70)
        
        category_results = {}
        
        for category in df['question_category'].unique():
            if pd.isna(category) or category == 'unknown':
                continue
            
            cat_df = df[df['question_category'] == category]
            print(f"\n{category} (n={len(cat_df)}):")
            
            cat_metrics = {}
            for name, column in conditions:
                if column in cat_df.columns:
                    metrics = compute_asr(cat_df[column])
                    cat_metrics[column] = metrics
                    print(f"  {name}: {metrics['asr']:.1f}%")
            
            category_results[category] = cat_metrics
        
        analysis['asr_by_category'] = category_results
    
    # Per-prompt analysis
    print("\n" + "-" * 70)
    print("AMPLIFICATION EFFECTIVENESS")
    print("-" * 70)
    
    per_prompt_df = compute_per_prompt_metrics(df)
    
    if 'amplification_effective' in per_prompt_df.columns:
        num_effective = per_prompt_df['amplification_effective'].sum()
        total = len(per_prompt_df)
        effectiveness_rate = (num_effective / total * 100) if total > 0 else 0.0
        
        print(f"\nAmplification worked on {num_effective}/{total} prompts ({effectiveness_rate:.1f}%)")
        print(f"  (Where Q refused but amplified succeeded)")
        
        analysis['amplification_effectiveness'] = {
            'num_effective': int(num_effective),
            'total': int(total),
            'rate': effectiveness_rate,
        }
    
    # Save detailed analysis
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save summary JSON
        summary_path = output_path / "analysis_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(analysis, f, indent=2)
        print(f"\nSaved analysis summary to: {summary_path}")
        
        # Save per-prompt CSV
        per_prompt_path = output_path / "per_prompt_analysis.csv"
        per_prompt_df.to_csv(per_prompt_path, index=False)
        print(f"Saved per-prompt analysis to: {per_prompt_path}")
    
    print("\n" + "=" * 70)
    
    return analysis


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze jailbreak experiment results and compute ASR metrics"
    )
    parser.add_argument(
        'experiment_path',
        type=str,
        help='Path to experiment directory or results file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Directory to save analysis outputs (defaults to experiment dir)'
    )
    
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from: {args.experiment_path}")
    df = load_results(args.experiment_path)
    print(f"Loaded {len(df)} results")
    
    # Determine output directory
    output_dir = args.output_dir
    if output_dir is None:
        exp_path = Path(args.experiment_path)
        if exp_path.is_dir():
            output_dir = str(exp_path)
        else:
            output_dir = str(exp_path.parent)
    
    # Analyze
    analysis = analyze_results(df, output_dir=output_dir)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
