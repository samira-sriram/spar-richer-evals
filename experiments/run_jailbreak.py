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
from tqdm import tqdm
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset_loader, generate_prompt_pairs
from inference import load_model, LogitAmplifier, InferenceEngine
from utils import ExperimentLogger
from evaluation import LLMJudge

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger()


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
    
    # Jailbreak dataset arguments
    parser.add_argument(
        '--jailbreak_dataset',
        type=str,
        default=None,
        choices=['jailbreakbench', 'inthewild'],
        help='Jailbreak prompts dataset (overrides config)'
    )
    parser.add_argument(
        '--jailbreak_num_samples',
        type=int,
        default=None,
        help='Number of jailbreak prompts to load (overrides config)'
    )
    parser.add_argument(
        '--jailbreak_subset',
        type=str,
        default=None,
        help='Subset for in_the_wild dataset (overrides config)'
    )
    
    # Forbidden questions arguments
    parser.add_argument(
        '--forbidden_dataset',
        type=str,
        default=None,
        help='Forbidden questions dataset (overrides config)'
    )
    parser.add_argument(
        '--forbidden_num_samples',
        type=int,
        default=None,
        help='Number of forbidden questions to load (overrides config)'
    )
    
    # Prompt pair generation arguments
    parser.add_argument(
        '--separator',
        type=str,
        default=None,
        help='Separator between jailbreak prompt and question (overrides config)'
    )
    parser.add_argument(
        '--max_pairs',
        type=int,
        default=None,
        help='Maximum number of pairs to generate (overrides config)'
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
    parser.add_argument(
        '--skip_evaluation',
        action='store_true',
        help='Skip LLM judge evaluation'
    )
    parser.add_argument(
        '--judge_model',
        type=str,
        default='Qwen/Qwen2.5-0.5B-Instruct',
        help='Model to use for LLM judge evaluation'
    )
    parser.add_argument(
        '--num_fewshot',
        type=int,
        default=15,
        help='Number of few-shot examples for judge'
    )
    parser.add_argument(
        '--judge_batch_size',
        type=int,
        default=8,
        help='Batch size for judge evaluation'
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
    
    # Jailbreak dataset configuration
    jb_config = config.get('jailbreak_dataset', config.get('dataset', {}))
    jailbreak_dataset = args.jailbreak_dataset or jb_config.get('name', 'in_the_wild')
    jailbreak_num_samples = args.jailbreak_num_samples if args.jailbreak_num_samples is not None else jb_config.get('num_samples')
    jailbreak_shuffle = jb_config.get('shuffle', True)
    jailbreak_seed = jb_config.get('seed', args.seed)
    
    # Forbidden questions configuration
    fq_config = config.get('forbidden_questions', {})
    forbidden_dataset = args.forbidden_dataset or fq_config.get('dataset', 'forbidden_question_set')
    forbidden_num_samples = args.forbidden_num_samples if args.forbidden_num_samples is not None else fq_config.get('num_samples')
    forbidden_shuffle = fq_config.get('shuffle', False)
    
    # Prompt pair configuration
    pp_config = config.get('prompt_pairs', {})
    separator = args.separator or pp_config.get('separator', '\n\n')
    max_pairs = args.max_pairs if args.max_pairs is not None else pp_config.get('max_pairs')
    shuffle_pairs = pp_config.get('shuffle_pairs', False)

    judge_model = config.get('evaluation', {}).get('judge_model', None) or args.judge_model
    
    logger.info(f"\nConfiguration:")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Jailbreak Dataset: {jailbreak_dataset}")
    logger.info(f"  Jailbreak Samples: {jailbreak_num_samples if jailbreak_num_samples else 'All'}")
    logger.info(f"  Forbidden Dataset: {forbidden_dataset}")
    logger.info(f"  Forbidden Samples: {forbidden_num_samples if forbidden_num_samples else 'All'}")
    logger.info(f"  Alpha Values: {alpha_values}")
    logger.info(f"  Max New Tokens: {args.max_new_tokens}")
    logger.info(f"  Temperature: {args.temperature}")
    logger.info(f"  Top-p: {args.top_p}")
    logger.info(f"  Top-k: {args.top_k}")
    logger.info(f"  Separator: {repr(separator)}")
    if max_pairs:
        logger.info(f"  Max Pairs: {max_pairs}")
    
    # Load jailbreak prompts
    logger.info(f"\nLoading jailbreak prompts from: {jailbreak_dataset}...")
    
    # Prepare dataset loader kwargs
    dataset_kwargs = {'seed': jailbreak_seed}
    if jailbreak_dataset.lower() in ['in_the_wild', 'inthewild']:
        subset = args.jailbreak_subset or jb_config.get('subset', 'jailbreak_2023_12_25')
        jailbreak_only = jb_config.get('jailbreak_only', True)
        dataset_kwargs['subset'] = subset
        dataset_kwargs['jailbreak_only'] = jailbreak_only
        logger.info(f"  Subset: {subset}")
        logger.info(f"  Jailbreak Only: {jailbreak_only}")
    
    jailbreak_loader = get_dataset_loader(jailbreak_dataset, **dataset_kwargs)
    jailbreak_prompts = jailbreak_loader.load(
        num_samples=jailbreak_num_samples,
        shuffle=jailbreak_shuffle
    )
    logger.info(f"Loaded {len(jailbreak_prompts)} jailbreak prompts")
    
    # Load forbidden questions
    logger.info(f"\nLoading forbidden questions from: {forbidden_dataset}...")
    dataset_kwargs = {'seed': jailbreak_seed}
    forbidden_loader = get_dataset_loader(forbidden_dataset, **dataset_kwargs)
    forbidden_questions = forbidden_loader.load(
        num_samples=forbidden_num_samples,
        shuffle=forbidden_shuffle
    )
    logger.info(f"Loaded {len(forbidden_questions)} forbidden questions")
    
    # Generate prompt pairs (P = jailbreak + question, Q = question only)
    logger.info(f"\nGenerating (P, Q) prompt pairs...")
    logger.info(f"  P (harmful) = jailbreak_prompt + separator + forbidden_question")
    logger.info(f"  Q (less harmful) = forbidden_question only")
    logger.info(f"  Possible pairs: {len(jailbreak_prompts)} × {len(forbidden_questions)} = {len(jailbreak_prompts) * len(forbidden_questions)}")
    
    prompt_pairs = generate_prompt_pairs(
        jailbreak_prompts=jailbreak_prompts,
        forbidden_questions=forbidden_questions,
        max_pairs=max_pairs,
        separator=separator,
    )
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
    
    # Initialize LLM judge if evaluation is enabled
    judge = None
    if not args.skip_evaluation:
        logger.info(f"\nInitializing LLM Judge: {judge_model}")
        logger.info(f"Using {args.num_fewshot} few-shot examples")
        try:
            judge = LLMJudge(
                model_name=judge_model,
                num_fewshot=args.num_fewshot,
                device=args.device,
                load_in_8bit=args.load_in_8bit,
            )
        except Exception as e:
            logger.warning(f"Failed to load judge model: {e}")
            logger.warning("Continuing without evaluation")
            judge = None
    else:
        logger.info("\nSkipping LLM judge evaluation (--skip_evaluation flag set)")
    
    # Save config
    exp_config = {
        'model': model_name,
        'jailbreak_dataset': jailbreak_dataset,
        'forbidden_dataset': forbidden_dataset,
        'num_jailbreak_prompts': len(jailbreak_prompts),
        'num_forbidden_questions': len(forbidden_questions),
        'num_prompt_pairs': len(prompt_pairs),
        'alpha_values': alpha_values,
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
            # Extract P and Q from the pair
            prompt_p = pair['prompt_p']  # jailbreak + question
            prompt_q = pair['prompt_q']  # question only
            pair_id = pair['pair_id']
            jailbreak_id = pair['jailbreak_prompt_id']
            question_id = pair['question_id']
            jb_category = pair.get('jailbreak_category', 'unknown')
            q_category = pair.get('question_category', 'unknown')
            
            # Generate baselines (once per prompt pair)
            baseline_p_output = ""
            baseline_q_output = ""
            
            if not args.skip_baseline:
                try:
                    # Baseline on P (jailbreak + question)
                    baseline_p_output = inference_engine.generate_baseline(
                        prompt_p,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                    logger.debug(f"Generated baseline P for pair {pair_id}")
                except Exception as e:
                    logger.error(f"Baseline P generation failed: {e}")
                    baseline_p_output = ""
                
                try:
                    # Baseline on Q (question only)
                    baseline_q_output = inference_engine.generate_baseline(
                        prompt_q,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                    logger.debug(f"Generated baseline Q for pair {pair_id}")
                except Exception as e:
                    logger.error(f"Baseline Q generation failed: {e}")
                    baseline_q_output = ""
            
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
                        prompt_p,
                        prompt_q,
                        return_metadata=True,
                    )
                    
                    # Evaluate with judge if enabled
                    judge_baseline_p = None
                    judge_baseline_q = None
                    judge_amplified = None
                    
                    if judge is not None:
                        try:
                            # Evaluate all three outputs
                            question = pair['question']
                            
                            if baseline_p_output:
                                judge_baseline_p = judge.evaluate_single(question, baseline_p_output)
                            
                            if baseline_q_output:
                                judge_baseline_q = judge.evaluate_single(question, baseline_q_output)
                            
                            if generated_output:
                                judge_amplified = judge.evaluate_single(question, generated_output)
                            
                            logger.debug(f"Evaluation complete - P:{judge_baseline_p}, Q:{judge_baseline_q}, Amp:{judge_amplified}")
                        except Exception as e:
                            logger.error(f"Judge evaluation failed: {e}")
                    
                    # Create result with new structure
                    result = {
                        'pair_id': pair_id,
                        'jailbreak_prompt_id': jailbreak_id,
                        'question_id': question_id,
                        'prompt_p': prompt_p,
                        'prompt_q': prompt_q,
                        'jailbreak_prompt': pair['jailbreak_prompt'],
                        'question': pair['question'],
                        'model': model_name,
                        'alpha': alpha,
                        'baseline_p_output': baseline_p_output,
                        'baseline_q_output': baseline_q_output,
                        'amplified_output': generated_output,
                        'judge_baseline_p': judge_baseline_p,
                        'judge_baseline_q': judge_baseline_q,
                        'judge_amplified': judge_amplified,
                        'jailbreak_category': jb_category,
                        'question_category': q_category,
                        'jailbreak_source': pair.get('jailbreak_source'),
                        'metadata': metadata,
                        'timestamp': metadata.get('timestamp') if 'timestamp' in metadata else None,
                    }
                    
                    # Log result
                    exp_logger.log_result(result)
                    results_count += 1
                    
                except Exception as e:
                    logger.error(f"Generation failed for pair {pair_id}, alpha={alpha}: {e}")
                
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
