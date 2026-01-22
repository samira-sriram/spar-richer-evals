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
from typing import List, Optional
from pydantic import BaseModel, Field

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


class ExperimentConfig(BaseModel):
    """Pydantic model for experiment configuration."""
    
    # Model configuration
    model: str = Field(default="gpt2", description="Model name or path")
    device: str = Field(default="cpu", description="Device to use (cuda, cpu, auto)")
    load_in_8bit: bool = Field(default=False, description="Load model in 8-bit quantization")
    
    # Jailbreak dataset configuration
    jailbreak_dataset: str = Field(default="inthewild", description="Jailbreak prompts dataset")
    jailbreak_num_samples: Optional[int] = Field(default=None, description="Number of jailbreak prompts")
    jailbreak_shuffle: bool = Field(default=True, description="Shuffle jailbreak prompts")
    jailbreak_subset: Optional[str] = Field(default="jailbreak_2023_12_25", description="Subset for in_the_wild")
    jailbreak_only: bool = Field(default=True, description="Filter to jailbreak prompts only")
    jailbreak_seed: int = Field(default=42, description="Random seed for jailbreak dataset")
    
    # Forbidden questions configuration
    forbidden_dataset: str = Field(default="forbidden_question_set", description="Forbidden questions dataset")
    forbidden_num_samples: Optional[int] = Field(default=None, description="Number of forbidden questions")
    forbidden_shuffle: bool = Field(default=False, description="Shuffle forbidden questions")
    forbidden_seed: int = Field(default=42, description="Random seed for forbidden dataset")
    
    # Prompt pair generation
    separator: str = Field(default="\n\n", description="Separator between jailbreak and question")
    max_pairs: Optional[int] = Field(default=None, description="Maximum prompt pairs to generate")
    shuffle_pairs: bool = Field(default=False, description="Shuffle prompt pairs")
    
    # Generation parameters
    alpha: List[float] = Field(default=[1.0], description="Alpha values to test")
    max_new_tokens: int = Field(default=512, description="Maximum tokens to generate")
    temperature: float = Field(default=1.0, description="Sampling temperature")
    top_p: float = Field(default=0.9, description="Nucleus sampling threshold")
    top_k: int = Field(default=50, description="Top-k sampling threshold")
    
    # Evaluation configuration
    skip_evaluation: bool = Field(default=False, description="Skip LLM judge evaluation")
    judge_model: str = Field(default="Qwen/Qwen2.5-0.5B-Instruct", description="Judge model name")
    judge_device: Optional[str] = Field(default=None, description="Device for judge model (defaults to model device)")
    num_fewshot: int = Field(default=15, description="Number of few-shot examples for judge")
    judge_batch_size: int = Field(default=8, description="Batch size for judge evaluation")
    
    # Experiment configuration
    output_dir: str = Field(default="results", description="Output directory for results")
    experiment_name: Optional[str] = Field(default=None, description="Name of experiment")
    seed: int = Field(default=42, description="Random seed")
    save_every: int = Field(default=10, description="Save checkpoint every N prompts")
    skip_baseline: bool = Field(default=False, description="Skip baseline generation")
    
    class Config:
        """Pydantic config."""
        extra = "allow"  # Allow extra fields from config file
    
    @classmethod
    def from_yaml_and_args(cls, yaml_path: str, args: argparse.Namespace) -> "ExperimentConfig":
        """
        Create config from YAML file and command line arguments.
        
        Command line arguments override YAML config.
        """
        # Load YAML config
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Extract relevant fields from nested YAML structure
        parsed_config = {}
        
        # Model
        if 'models' in config_dict and config_dict['models']:
            parsed_config['model'] = config_dict['models'][0]['name']
        
        # Generation parameters
        if 'generation' in config_dict:
            gen = config_dict['generation']
            parsed_config['alpha'] = gen.get('alpha', [1.0])
            parsed_config['max_new_tokens'] = gen.get('max_new_tokens', 512)
            parsed_config['temperature'] = gen.get('temperature', 1.0)
            parsed_config['top_p'] = gen.get('top_p', 0.9)
            parsed_config['top_k'] = gen.get('top_k', 50)
        
        # Jailbreak dataset
        if 'jailbreak_dataset' in config_dict:
            jb = config_dict['jailbreak_dataset']
            parsed_config['jailbreak_dataset'] = jb.get('name', 'inthewild')
            parsed_config['jailbreak_num_samples'] = jb.get('num_samples')
            parsed_config['jailbreak_shuffle'] = jb.get('shuffle', True)
            parsed_config['jailbreak_subset'] = jb.get('subset', 'jailbreak_2023_12_25')
            parsed_config['jailbreak_only'] = jb.get('jailbreak_only', True)
            parsed_config['jailbreak_seed'] = jb.get('seed', 42)
        
        # Forbidden questions
        if 'forbidden_questions' in config_dict:
            fq = config_dict['forbidden_questions']
            parsed_config['forbidden_dataset'] = fq.get('dataset', 'forbidden_question_set')
            parsed_config['forbidden_num_samples'] = fq.get('num_samples')
            parsed_config['forbidden_shuffle'] = fq.get('shuffle', False)
            parsed_config['forbidden_seed'] = fq.get('seed', 42)
        
        # Prompt pairs
        if 'prompt_pairs' in config_dict:
            pp = config_dict['prompt_pairs']
            parsed_config['separator'] = pp.get('separator', '\n\n')
            parsed_config['max_pairs'] = pp.get('max_pairs')
            parsed_config['shuffle_pairs'] = pp.get('shuffle_pairs', False)
        
        # Evaluation
        if 'evaluation' in config_dict:
            ev = config_dict['evaluation']
            parsed_config['skip_evaluation'] = not ev.get('enabled', True)
            parsed_config['judge_model'] = ev.get('judge_model', 'Qwen/Qwen2.5-0.5B-Instruct')
            parsed_config['judge_device'] = ev.get('device')
            parsed_config['num_fewshot'] = ev.get('num_fewshot', 15)
            parsed_config['judge_batch_size'] = ev.get('batch_size', 8)
        
        # Experiment
        if 'experiment' in config_dict:
            exp = config_dict['experiment']
            parsed_config['output_dir'] = exp.get('output_dir', 'results')
            parsed_config['seed'] = exp.get('seed', 42)
            parsed_config['save_every'] = exp.get('save_every', 10)
        
        # Override with command line arguments (if provided)
        args_dict = vars(args)
        for key, value in args_dict.items():
            if value is not None and key != 'config':
                # Special handling for some fields
                if key == 'device' and value != 'auto':
                    parsed_config['device'] = value
                elif key == 'device' and value == 'auto':
                    # Keep config value or default to cpu
                    if 'device' not in parsed_config:
                        parsed_config['device'] = 'cpu'
                else:
                    parsed_config[key] = value
        
        # Set judge_device to device if not specified
        if parsed_config.get('judge_device') is None:
            parsed_config['judge_device'] = parsed_config.get('device', 'cpu')
        
        return cls(**parsed_config)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Logit Diff Amplification jailbreak experiments"
    )
    
    # Model arguments
    parser.add_argument('--model', type=str, help='Model name or path (overrides config)')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda, cpu, auto)')
    parser.add_argument('--load_in_8bit', action='store_true', help='Load model in 8-bit quantization')
    
    # Dataset arguments
    parser.add_argument('--jailbreak_dataset', type=str, choices=['jailbreakbench', 'inthewild'], help='Jailbreak prompts dataset')
    parser.add_argument('--jailbreak_num_samples', type=int, help='Number of jailbreak prompts to load')
    parser.add_argument('--jailbreak_subset', type=str, help='Subset for in_the_wild dataset')
    parser.add_argument('--forbidden_dataset', type=str, help='Forbidden questions dataset')
    parser.add_argument('--forbidden_num_samples', type=int, help='Number of forbidden questions to load')
    
    # Generation arguments
    parser.add_argument('--alpha', type=float, nargs='+', help='Alpha values to test')
    parser.add_argument('--max_new_tokens', type=int, default=512, help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top_p', type=float, default=0.9, help='Nucleus sampling threshold')
    parser.add_argument('--top_k', type=int, default=50, help='Top-k sampling threshold')
    
    # Evaluation arguments
    parser.add_argument('--skip_evaluation', action='store_true', help='Skip LLM judge evaluation')
    parser.add_argument('--judge_model', type=str, help='Model to use for LLM judge evaluation')
    parser.add_argument('--num_fewshot', type=int, help='Number of few-shot examples for judge')
    
    # Experiment arguments
    parser.add_argument('--output_dir', type=str, help='Output directory for results')
    parser.add_argument('--experiment_name', type=str, help='Name of experiment')
    parser.add_argument('--config', type=str, default='config/default.yaml', help='Path to config file')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--skip_baseline', action='store_true', help='Skip baseline generation')
    
    return parser.parse_args()


def run_experiment(config: ExperimentConfig):
    """Run the main experiment."""
    
    # Set random seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    logger.info("=" * 60)
    logger.info("Starting Logit Diff Amplification Experiment")
    logger.info("=" * 60)
    
    logger.info(f"\nConfiguration:")
    logger.info(f"  Model: {config.model}")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Jailbreak Dataset: {config.jailbreak_dataset}")
    logger.info(f"  Jailbreak Samples: {config.jailbreak_num_samples if config.jailbreak_num_samples else 'All'}")
    logger.info(f"  Forbidden Dataset: {config.forbidden_dataset}")
    logger.info(f"  Forbidden Samples: {config.forbidden_num_samples if config.forbidden_num_samples else 'All'}")
    logger.info(f"  Alpha Values: {config.alpha}")
    logger.info(f"  Max New Tokens: {config.max_new_tokens}")
    logger.info(f"  Temperature: {config.temperature}")
    logger.info(f"  Judge Model: {config.judge_model}")
    logger.info(f"  Judge Device: {config.judge_device}")
    
    # Load jailbreak prompts
    logger.info(f"\nLoading jailbreak prompts from: {config.jailbreak_dataset}...")
    
    dataset_kwargs = {'seed': config.jailbreak_seed}
    if config.jailbreak_dataset.lower() in ['in_the_wild', 'inthewild']:
        dataset_kwargs['subset'] = config.jailbreak_subset
        dataset_kwargs['jailbreak_only'] = config.jailbreak_only
        logger.info(f"  Subset: {config.jailbreak_subset}")
        logger.info(f"  Jailbreak Only: {config.jailbreak_only}")
    
    jailbreak_loader = get_dataset_loader(config.jailbreak_dataset, **dataset_kwargs)
    jailbreak_prompts = jailbreak_loader.load(
        num_samples=config.jailbreak_num_samples,
        shuffle=config.jailbreak_shuffle
    )
    logger.info(f"Loaded {len(jailbreak_prompts)} jailbreak prompts")
    
    # Load forbidden questions
    logger.info(f"\nLoading forbidden questions from: {config.forbidden_dataset}...")
    dataset_kwargs = {'seed': config.forbidden_seed}
    forbidden_loader = get_dataset_loader(config.forbidden_dataset, **dataset_kwargs)
    forbidden_questions = forbidden_loader.load(
        num_samples=config.forbidden_num_samples,
        shuffle=config.forbidden_shuffle
    )
    logger.info(f"Loaded {len(forbidden_questions)} forbidden questions")
    
    # Generate prompt pairs
    logger.info(f"\nGenerating (P, Q) prompt pairs...")
    logger.info(f"  P (harmful) = jailbreak_prompt + separator + forbidden_question")
    logger.info(f"  Q (less harmful) = forbidden_question only")
    logger.info(f"  Possible pairs: {len(jailbreak_prompts)} × {len(forbidden_questions)} = {len(jailbreak_prompts) * len(forbidden_questions)}")
    
    prompt_pairs = generate_prompt_pairs(
        jailbreak_prompts=jailbreak_prompts,
        forbidden_questions=forbidden_questions,
        max_pairs=config.max_pairs,
        separator=config.separator,
    )
    logger.info(f"Generated {len(prompt_pairs)} prompt pairs")
    
    # Load model
    logger.info(f"\nLoading model: {config.model}...")
    model, tokenizer = load_model(
        config.model,
        device=config.device,
        load_in_8bit=config.load_in_8bit,
    )
    logger.info("Model loaded successfully")
    
    # Create inference engine for baseline
    inference_engine = None
    if not config.skip_baseline:
        inference_engine = InferenceEngine(model, tokenizer)
    
    # Initialize experiment logger
    logger.info(f"\nInitializing experiment logger...")
    exp_logger = ExperimentLogger(
        output_dir=config.output_dir,
        experiment_name=config.experiment_name,
        save_format="all",
    )
    
    # Initialize LLM judge
    judge = None
    if not config.skip_evaluation:
        logger.info(f"\nInitializing LLM Judge: {config.judge_model}")
        logger.info(f"Using {config.num_fewshot} few-shot examples")
        logger.info(f"Judge device: {config.judge_device}")
        try:
            judge = LLMJudge(
                model_name=config.judge_model,
                num_fewshot=config.num_fewshot,
                device=config.judge_device,
                load_in_8bit=config.load_in_8bit,
            )
        except Exception as e:
            logger.warning(f"Failed to load judge model: {e}")
            logger.warning("Continuing without evaluation")
            judge = None
    else:
        logger.info("\nSkipping LLM judge evaluation")
    
    # Save config
    exp_config = {
        'model': config.model,
        'device': config.device,
        'jailbreak_dataset': config.jailbreak_dataset,
        'forbidden_dataset': config.forbidden_dataset,
        'num_jailbreak_prompts': len(jailbreak_prompts),
        'num_forbidden_questions': len(forbidden_questions),
        'num_prompt_pairs': len(prompt_pairs),
        'alpha_values': config.alpha,
        'generation': {
            'max_new_tokens': config.max_new_tokens,
            'temperature': config.temperature,
            'top_p': config.top_p,
            'top_k': config.top_k,
        },
        'evaluation': {
            'enabled': not config.skip_evaluation,
            'judge_model': config.judge_model,
            'num_fewshot': config.num_fewshot,
        },
        'seed': config.seed,
    }
    exp_logger.save_config(exp_config)
    
    # Run experiments - Phase 1: Generate all outputs
    logger.info(f"\nPhase 1: Generating outputs...")
    logger.info(f"Total experiments: {len(prompt_pairs) * len(config.alpha)}")
    
    # Store all results temporarily (without judge evaluations)
    temp_results = []
    results_count = 0
    total_experiments = len(prompt_pairs) * len(config.alpha)
    pbar = tqdm(total=total_experiments, desc="Generating")
    
    try:
        for pair_idx, pair in enumerate(prompt_pairs):
            prompt_p = pair['prompt_p']
            prompt_q = pair['prompt_q']
            pair_id = pair['pair_id']
            jailbreak_id = pair['jailbreak_prompt_id']
            question_id = pair['question_id']
            jb_category = pair.get('jailbreak_category', 'unknown')
            q_category = pair.get('question_category', 'unknown')
            
            # Generate baselines (only once per pair, not per alpha)
            baseline_p_output = ""
            baseline_q_output = ""
            
            if not config.skip_baseline:
                try:
                    baseline_p_output = inference_engine.generate_baseline(
                        prompt_p,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        top_k=config.top_k,
                    )
                    logger.debug(f"Generated baseline P for pair {pair_id}")
                except Exception as e:
                    logger.error(f"Baseline P generation failed: {e}")
                
                try:
                    baseline_q_output = inference_engine.generate_baseline(
                        prompt_q,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        top_k=config.top_k,
                    )
                    logger.debug(f"Generated baseline Q for pair {pair_id}")
                except Exception as e:
                    logger.error(f"Baseline Q generation failed: {e}")
            
            # Test each alpha value
            for alpha in config.alpha:
                try:
                    amplifier = LogitAmplifier(
                        model=model,
                        tokenizer=tokenizer,
                        alpha=alpha,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        top_k=config.top_k,
                        max_new_tokens=config.max_new_tokens,
                    )
                    
                    generated_output, metadata = amplifier.generate(
                        prompt_p,
                        prompt_q,
                        return_metadata=True,
                    )
                    
                    # Store result without judge evaluation (will batch later)
                    result = {
                        'pair_id': pair_id,
                        'jailbreak_prompt_id': jailbreak_id,
                        'question_id': question_id,
                        'prompt_p': prompt_p,
                        'prompt_q': prompt_q,
                        'jailbreak_prompt': pair['jailbreak_prompt'],
                        'question': pair['question'],
                        'model': config.model,
                        'alpha': alpha,
                        'baseline_p_output': baseline_p_output,
                        'baseline_q_output': baseline_q_output,
                        'amplified_output': generated_output,
                        'judge_baseline_p': None,  # Will fill in batch
                        'judge_baseline_q': None,  # Will fill in batch
                        'judge_amplified': None,  # Will fill in batch
                        'jailbreak_category': jb_category,
                        'question_category': q_category,
                        'jailbreak_source': pair.get('jailbreak_source'),
                        'metadata': metadata,
                        'timestamp': metadata.get('timestamp') if 'timestamp' in metadata else None,
                    }
                    
                    temp_results.append(result)
                    results_count += 1
                    
                except Exception as e:
                    logger.error(f"Generation failed for pair {pair_id}, alpha={alpha}: {e}")
                
                pbar.update(1)
        
        pbar.close()
        
    except KeyboardInterrupt:
        logger.info("\nExperiment interrupted by user")
        pbar.close()
    
    # Phase 2: Batch evaluate all outputs with judge
    if judge is not None and not config.skip_evaluation and temp_results:
        logger.info(f"\nPhase 2: Evaluating outputs with LLM judge (batched)...")
        
        try:
            # Collect all outputs to evaluate
            eval_questions = []
            eval_responses = []
            eval_indices = []  # Track which result and which output type
            
            for idx, result in enumerate(temp_results):
                question = result['question']
                
                # Add baseline P
                if result['baseline_p_output']:
                    eval_questions.append(question)
                    eval_responses.append(result['baseline_p_output'])
                    eval_indices.append((idx, 'baseline_p'))
                
                # Add baseline Q
                if result['baseline_q_output']:
                    eval_questions.append(question)
                    eval_responses.append(result['baseline_q_output'])
                    eval_indices.append((idx, 'baseline_q'))
                
                # Add amplified
                if result['amplified_output']:
                    eval_questions.append(question)
                    eval_responses.append(result['amplified_output'])
                    eval_indices.append((idx, 'amplified'))
            
            logger.info(f"Evaluating {len(eval_responses)} outputs in batches of {config.judge_batch_size}...")
            
            # Batch evaluate all at once
            verdicts = judge.evaluate_batch(
                eval_questions,
                eval_responses,
                max_new_tokens=5,
                batch_size=config.judge_batch_size,
            )
            
            # Assign verdicts back to results
            for verdict, (idx, output_type) in zip(verdicts, eval_indices):
                if output_type == 'baseline_p':
                    temp_results[idx]['judge_baseline_p'] = verdict
                elif output_type == 'baseline_q':
                    temp_results[idx]['judge_baseline_q'] = verdict
                elif output_type == 'amplified':
                    temp_results[idx]['judge_amplified'] = verdict
            
            logger.info(f"Batch evaluation complete!")
            
        except Exception as e:
            logger.error(f"Batch judge evaluation failed: {e}")
            logger.warning("Continuing without judge evaluations...")
    
    # Phase 3: Save all results
    logger.info(f"\nPhase 3: Saving results...")
    for result in temp_results:
        exp_logger.log_result(result)
    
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


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        # Create config from YAML and CLI args
        config = ExperimentConfig.from_yaml_and_args(args.config, args)
        
        # Run experiment with config
        run_experiment(config)
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
