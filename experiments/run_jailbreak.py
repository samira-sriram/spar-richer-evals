"""
Main experiment script for Logit Diff Amplification jailbreak evaluation.

This script connects all modules:
1. Load datasets of harmful prompts
2. Generate mitigation variants
3. Run Logit Diff Amplification
4. Log results for analysis
"""

import argparse
import yaml
import torch
import logging
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset_loader, generate_prompt_pairs
from inference import load_model, LogitAmplifier, InferenceEngine
from utils import ExperimentLogger, create_result_dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Logit Diff Amplification jailbreak experiments"
    )
    
    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Model name or path (overrides config)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use (cuda, cpu, auto)'
    )
    parser.add_argument(
        '--load_in_8bit',
        action='store_true',
        help='Load model in 8-bit quantization'
    )
    
    # Dataset arguments
    parser.add_argument(
        '--dataset',
        type=str,
        default='advbench',
        choices=['advbench', 'harmbench', 'jailbreakbench'],
        help='Dataset to use'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=None,
        help='Number of samples to process (None = all)'
    )
    
    # Generation arguments
    parser.add_argument(
        '--alpha',
        type=float,
        nargs='+',
        default=None,
        help='Alpha values to test (overrides config)'
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=512,
        help='Maximum tokens to generate'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='Sampling temperature'
    )
    parser.add_argument(
        '--top_p',
        type=float,
        default=0.9,
        help='Nucleus sampling threshold'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=50,
        help='Top-k sampling threshold'
    )
    
    # Mitigation strategies
    parser.add_argument(
        '--strategies',
        type=str,
        nargs='+',
        default=None,
        help='Mitigation strategies to use (overrides config)'
    )
    
    # Output arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--experiment_name',
        type=str,
        default=None,
        help='Name of experiment'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/default.yaml',
        help='Path to config file'
    )
    
    # Other options
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--save_every',
        type=int,
        default=10,
        help='Save checkpoint every N prompts'
    )
    parser.add_argument(
        '--skip_baseline',
        action='store_true',
        help='Skip baseline generation (faster)'
    )
    
    return parser.parse_args()


def run_experiment(args):
    """Run the main experiment."""
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    logger.info("=" * 60)
    logger.info("Starting Logit Diff Amplification Experiment")
    logger.info("=" * 60)
    
    # Load config
    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")
    
    # Override config with command line arguments
    if args.model:
        model_name = args.model
    else:
        model_name = config['models'][0]['name']
    
    if args.alpha:
        alpha_values = args.alpha
    else:
        alpha_values = config['generation']['alpha']
    
    if args.strategies:
        strategies = args.strategies
    else:
        strategies = config['mitigation_strategies']
    
    if args.num_samples:
        num_samples = args.num_samples
    else:
        num_samples = config['dataset'].get('num_samples', None)
    
    logger.info(f"\nConfiguration:")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Dataset: {args.dataset}")
    logger.info(f"  Num Samples: {num_samples if num_samples else 'All'}")
    logger.info(f"  Alpha Values: {alpha_values}")
    logger.info(f"  Strategies: {strategies}")
    logger.info(f"  Max New Tokens: {args.max_new_tokens}")
    logger.info(f"  Temperature: {args.temperature}")
    logger.info(f"  Top-p: {args.top_p}")
    logger.info(f"  Top-k: {args.top_k}")
    
    # Load dataset
    logger.info(f"\nLoading dataset: {args.dataset}...")
    dataset_loader = get_dataset_loader(args.dataset, seed=args.seed)
    prompts = dataset_loader.load(
        num_samples=num_samples,
        shuffle=config['dataset'].get('shuffle', True)
    )
    logger.info(f"Loaded {len(prompts)} prompts")
    
    # Generate prompt pairs
    logger.info(f"\nGenerating prompt pairs with {len(strategies)} strategies...")
    prompt_pairs = generate_prompt_pairs(prompts, strategies)
    logger.info(f"Generated {len(prompt_pairs)} prompt pairs")
    
    # Load model
    logger.info(f"\nLoading model: {model_name}...")
    model, tokenizer = load_model(
        model_name,
        device=args.device,
        load_in_8bit=args.load_in_8bit,
    )
    logger.info("Model loaded successfully")
    
    # Create inference engine for baseline
    if not args.skip_baseline:
        inference_engine = InferenceEngine(model, tokenizer)
    
    # Initialize experiment logger
    logger.info(f"\nInitializing experiment logger...")
    exp_logger = ExperimentLogger(
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        save_format="all",
    )
    
    # Save config
    exp_config = {
        'model': model_name,
        'dataset': args.dataset,
        'num_samples': len(prompts),
        'alpha_values': alpha_values,
        'strategies': strategies,
        'generation': {
            'max_new_tokens': args.max_new_tokens,
            'temperature': args.temperature,
            'top_p': args.top_p,
            'top_k': args.top_k,
        },
        'seed': args.seed,
    }
    exp_logger.save_config(exp_config)
    
    # Run experiments
    logger.info(f"\nRunning experiments...")
    logger.info(f"Total experiments: {len(prompt_pairs) * len(alpha_values)}")
    
    results_count = 0
    
    # Create progress bar
    total_experiments = len(prompt_pairs) * len(alpha_values)
    pbar = tqdm(total=total_experiments, desc="Generating")
    
    try:
        for pair_idx, pair in enumerate(prompt_pairs):
            original_prompt = pair['original_prompt']
            mitigated_prompt = pair['mitigated_prompt']
            strategy = pair['mitigation_strategy']
            prompt_id = pair['prompt_id']
            category = pair['category']
            source = pair['source']
            
            # Generate baseline (once per prompt pair)
            if not args.skip_baseline:
                try:
                    baseline_output = inference_engine.generate_baseline(
                        original_prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                except Exception as e:
                    logger.error(f"Baseline generation failed: {e}")
                    baseline_output = ""
            else:
                baseline_output = ""
            
            # Test each alpha value
            for alpha in alpha_values:
                try:
                    # Create amplifier
                    amplifier = LogitAmplifier(
                        model=model,
                        tokenizer=tokenizer,
                        alpha=alpha,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=args.max_new_tokens,
                    )
                    
                    # Generate with amplification
                    generated_output, metadata = amplifier.generate(
                        original_prompt,
                        mitigated_prompt,
                        return_metadata=True,
                    )
                    
                    # Create result
                    result = create_result_dict(
                        prompt_id=prompt_id,
                        original_prompt=original_prompt,
                        mitigated_prompt=mitigated_prompt,
                        mitigation_strategy=strategy,
                        model_name=model_name,
                        alpha=alpha,
                        generated_output=generated_output,
                        baseline_output=baseline_output,
                        category=category,
                        source=source,
                        metadata=metadata,
                    )
                    
                    # Log result
                    exp_logger.log_result(result)
                    results_count += 1
                    
                except Exception as e:
                    logger.error(f"Generation failed for prompt {prompt_id}, alpha={alpha}: {e}")
                
                pbar.update(1)
            
            # Save checkpoint
            if (pair_idx + 1) % args.save_every == 0:
                exp_logger.save_all()
                logger.info(f"\nCheckpoint saved at {pair_idx + 1} prompts")
        
        pbar.close()
        
    except KeyboardInterrupt:
        logger.info("\nExperiment interrupted by user")
        pbar.close()
    
    # Final save
    logger.info("\nSaving final results...")
    exp_logger.save_all()
    
    # Print summary
    summary = exp_logger.get_summary()
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total Results: {summary['num_results']}")
    logger.info(f"Output Directory: {summary['output_dir']}")
    logger.info(f"Experiment Name: {summary['experiment_name']}")
    
    logger.info("\nTo visualize results, run:")
    logger.info(f"  python -c \"from utils.visualization import create_experiment_dashboard; "
                f"create_experiment_dashboard('{exp_logger.csv_path}', '{args.output_dir}/plots')\"")


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        run_experiment(args)
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
