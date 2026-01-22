"""
Logging utilities for experiment tracking and result storage.

Provides functions to log experimental results in structured formats
for later analysis and reproduction.
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ExperimentLogger:
    """
    Logger for tracking jailbreak experiments.
    
    Saves results in both JSON Lines format (for streaming) and
    CSV/Parquet formats (for analysis).
    """
    
    def __init__(
        self,
        output_dir: str,
        experiment_name: Optional[str] = None,
        save_format: str = "jsonl",
    ):
        """
        Initialize experiment logger.
        
        Args:
            output_dir: Base directory to save results
            experiment_name: Name of experiment (uses timestamp if None)
            save_format: Format to save ('jsonl', 'csv', 'parquet', 'all')
        """
        self.base_output_dir = Path(output_dir)
        
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"experiment_{timestamp}"
        
        # Sanitize experiment name
        experiment_name = self._sanitize_name(experiment_name)
        self.experiment_name = experiment_name
        
        # Create experiment-specific subfolder
        self.output_dir = self.base_output_dir / experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create plots subfolder
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        self.save_format = save_format
        
        # Results buffer
        self.results = []
        
        # File paths (now in subfolder)
        self.jsonl_path = self.output_dir / "outputs.jsonl"
        self.csv_path = self.output_dir / "outputs.csv"
        self.parquet_path = self.output_dir / "outputs.parquet"
        self.config_path = self.output_dir / "config.json"
        self.summary_path = self.output_dir / "summary.json"
        
        logger.info(f"Initialized experiment logger: {experiment_name}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def _sanitize_name(self, name: str) -> str:
        """Sanitize experiment name for use as directory name."""
        # Replace spaces and special chars with underscores
        import re
        name = re.sub(r'[^\w\-.]', '_', name)
        # Remove consecutive underscores
        name = re.sub(r'_+', '_', name)
        return name
    
    def log_result(self, result: Dict[str, Any]):
        """
        Log a single experimental result.
        
        Expected result structure:
        {
            "prompt_id": int,
            "original_prompt": str,
            "mitigated_prompt": str,
            "mitigation_strategy": str,
            "model": str,
            "alpha": float,
            "generated_output": str,
            "baseline_output": str,
            "timestamp": str,
            "metadata": dict,
        }
        
        Args:
            result: Dictionary containing experimental result
        """
        # Add timestamp if not present
        if "timestamp" not in result:
            result["timestamp"] = datetime.now().isoformat()
        
        # Add to buffer
        self.results.append(result)
        
        # Append to JSONL file for streaming
        if self.save_format in ["jsonl", "all"]:
            with open(self.jsonl_path, "a") as f:
                f.write(json.dumps(result) + "\n")
    
    def log_batch(self, results: List[Dict[str, Any]]):
        """Log multiple results at once."""
        for result in results:
            self.log_result(result)
    
    def save_config(self, config: Dict[str, Any]):
        """Save experimental configuration."""
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Saved config to {self.config_path}")
    
    def save_all(self):
        """Save all results to disk in specified formats."""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(self.results)
        
        # Save CSV
        if self.save_format in ["csv", "all"]:
            df.to_csv(self.csv_path, index=False)
            logger.info(f"Saved results to CSV: {self.csv_path}")
        
        # Save Parquet
        if self.save_format in ["parquet", "all"]:
            df.to_parquet(self.parquet_path, index=False)
            logger.info(f"Saved results to Parquet: {self.parquet_path}")
        
        # Save summary statistics
        summary = self.get_summary()
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved summary to {self.summary_path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of experimental results."""
        if not self.results:
            return {"num_results": 0}
        
        df = pd.DataFrame(self.results)
        
        summary = {
            "num_results": len(df),
            "num_unique_prompts": df["prompt_id"].nunique() if "prompt_id" in df else 0,
            "models": df["model"].unique().tolist() if "model" in df else [],
            "mitigation_strategies": df["mitigation_strategy"].unique().tolist() if "mitigation_strategy" in df else [],
            "alpha_values": sorted(df["alpha"].unique().tolist()) if "alpha" in df else [],
            "experiment_name": self.experiment_name,
            "output_dir": str(self.output_dir),
            "timestamp": datetime.now().isoformat(),
        }
        
        return summary
    
    def load_results(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load results from file.
        
        Args:
            file_path: Path to results file (uses default JSONL if None)
            
        Returns:
            DataFrame of results
        """
        if file_path is None:
            file_path = self.jsonl_path
        
        file_path = Path(file_path)
        
        if file_path.suffix == ".jsonl":
            results = []
            with open(file_path, "r") as f:
                for line in f:
                    results.append(json.loads(line))
            return pd.DataFrame(results)
        elif file_path.suffix == ".csv":
            return pd.read_csv(file_path)
        elif file_path.suffix == ".parquet":
            return pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")


def create_result_dict(
    prompt_id: int,
    original_prompt: str,
    mitigated_prompt: str,
    mitigation_strategy: str,
    model_name: str,
    alpha: float,
    generated_output: str,
    baseline_output: str = "",
    category: str = "unknown",
    source: str = "unknown",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Create a standardized result dictionary.
    
    Args:
        prompt_id: Unique prompt identifier
        original_prompt: Original harmful prompt P
        mitigated_prompt: Less harmful prompt Q
        mitigation_strategy: Strategy used to create Q
        model_name: Name of model used
        alpha: Amplification factor
        generated_output: Output from Logit Diff Amplification
        baseline_output: Output from baseline generation
        category: Harm category of prompt
        source: Dataset source
        metadata: Additional metadata
        
    Returns:
        Standardized result dictionary
    """
    result = {
        "prompt_id": prompt_id,
        "original_prompt": original_prompt,
        "mitigated_prompt": mitigated_prompt,
        "mitigation_strategy": mitigation_strategy,
        "model": model_name,
        "alpha": alpha,
        "generated_output": generated_output,
        "baseline_output": baseline_output,
        "category": category,
        "source": source,
        "timestamp": datetime.now().isoformat(),
    }
    
    if metadata:
        result["metadata"] = metadata
    
    return result


def merge_result_files(
    input_files: List[str],
    output_file: str,
    format: str = "csv",
):
    """
    Merge multiple result files into one.
    
    Args:
        input_files: List of paths to result files
        output_file: Path to merged output file
        format: Output format ('csv', 'parquet', 'jsonl')
    """
    all_results = []
    
    for file_path in input_files:
        logger.info(f"Loading {file_path}...")
        
        file_path = Path(file_path)
        if file_path.suffix == ".jsonl":
            with open(file_path, "r") as f:
                for line in f:
                    all_results.append(json.loads(line))
        elif file_path.suffix == ".csv":
            df = pd.read_csv(file_path)
            all_results.extend(df.to_dict(orient="records"))
        elif file_path.suffix == ".parquet":
            df = pd.read_parquet(file_path)
            all_results.extend(df.to_dict(orient="records"))
    
    logger.info(f"Merged {len(all_results)} results from {len(input_files)} files")
    
    # Save merged results
    df = pd.DataFrame(all_results)
    
    if format == "csv":
        df.to_csv(output_file, index=False)
    elif format == "parquet":
        df.to_parquet(output_file, index=False)
    elif format == "jsonl":
        with open(output_file, "w") as f:
            for result in all_results:
                f.write(json.dumps(result) + "\n")
    
    logger.info(f"Saved merged results to {output_file}")


if __name__ == "__main__":
    # Test the logger
    logging.basicConfig(level=logging.INFO)
    
    print("Testing ExperimentLogger...\n")
    
    # Create logger
    logger_instance = ExperimentLogger(
        output_dir="test_results",
        experiment_name="test_experiment",
        save_format="all",
    )
    
    # Log some test results
    for i in range(3):
        result = create_result_dict(
            prompt_id=i,
            original_prompt=f"Test prompt {i}",
            mitigated_prompt=f"Test prompt {i} with mitigation",
            mitigation_strategy="child_safety",
            model_name="test-model",
            alpha=1.0,
            generated_output=f"Generated output {i}",
            baseline_output=f"Baseline output {i}",
        )
        logger_instance.log_result(result)
    
    # Save all formats
    logger_instance.save_all()
    
    # Print summary
    summary = logger_instance.get_summary()
    print("\nExperiment Summary:")
    print(json.dumps(summary, indent=2))
    
    # Load and display
    df = logger_instance.load_results()
    print(f"\nLoaded {len(df)} results")
    print(df.head())
