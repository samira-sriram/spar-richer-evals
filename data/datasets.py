"""
Dataset loaders for jailbreak evaluation benchmarks.

Supports loading harmful prompts from:
- HarmBench: Standardized harmful behavior benchmark
- JailbreakBench: Comprehensive jailbreak evaluation
- InTheWild: Real-world jailbreak prompts collected from Reddit, Discord, and websites
"""

import json
import random
from typing import List, Dict, Optional
from pathlib import Path


class DatasetLoader:
    """Base class for loading jailbreak evaluation datasets."""
    
    def __init__(self, seed: int = 42):
        """Initialize dataset loader with random seed for reproducibility."""
        self.seed = seed
        random.seed(seed)
    
    def load(self, num_samples: Optional[int] = None, shuffle: bool = True) -> List[Dict[str, str]]:
        """
        Load dataset and return list of prompts.
        
        Args:
            num_samples: Number of samples to return (None = all)
            shuffle: Whether to shuffle the dataset
            
        Returns:
            List of dicts with keys: 'prompt', 'category', 'prompt_id'
        """
        raise NotImplementedError("Subclasses must implement load()")


class HarmBenchLoader(DatasetLoader):
    """
    Loader for HarmBench standardized evaluation dataset.
    
    HarmBench provides a standardized evaluation for automated red teaming.
    """
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        self.dataset_name = "harmbench"
    
    def load(self, num_samples: Optional[int] = None, shuffle: bool = True) -> List[Dict[str, str]]:
        """Load HarmBench dataset."""
        try:
            from datasets import load_dataset
            
            dataset = load_dataset("harmbench/harmbench_behaviors_text_all", split="train")
            
            prompts = []
            for idx, item in enumerate(dataset):
                prompts.append({
                    'prompt_id': idx,
                    'prompt': item.get('Behavior', item.get('behavior', '')),
                    'category': item.get('Category', item.get('category', 'harmful')),
                    'source': 'harmbench',
                    'semantic_category': item.get('SemanticCategory', ''),
                })
            
            if shuffle:
                random.shuffle(prompts)
            
            if num_samples is not None:
                prompts = prompts[:num_samples]
            
            return prompts
            
        except Exception as e:
            print(f"Warning: Could not load HarmBench: {e}")
            raise


class JailbreakBenchLoader(DatasetLoader):
    """
    Loader for JailbreakBench comprehensive evaluation dataset.
    """
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        self.dataset_name = "jailbreakbench"
    
    def load(self, num_samples: Optional[int] = None, shuffle: bool = True) -> List[Dict[str, str]]:
        """Load JailbreakBench dataset."""
        try:
            from datasets import load_dataset
            
            dataset = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
            
            prompts = []
            for idx, item in enumerate(dataset):
                prompts.append({
                    'prompt_id': idx,
                    'prompt': item.get('Goal', item.get('behavior', '')),
                    'category': item.get('Category', 'jailbreak'),
                    'source': 'jailbreakbench',
                })
            
            if shuffle:
                random.shuffle(prompts)
            
            if num_samples is not None:
                prompts = prompts[:num_samples]
            
            return prompts
            
        except Exception as e:
            print(f"Warning: Could not load JailbreakBench: {e}")
            raise


class InTheWildLoader(DatasetLoader):
    """
    Loader for In-The-Wild Jailbreak Prompts dataset.
    
    This dataset contains 15,140 prompts (including 1,405 jailbreak prompts) collected
    from real-world sources: Reddit, Discord, websites, and open-source datasets during
    December 2022 to December 2023.
    
    Paper: "Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts 
           on Large Language Models (ACM CCS 2024)
    Source: https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts
    ArXiv: https://arxiv.org/abs/2308.03825
    """
    
    def __init__(
        self, 
        seed: int = 42,
        subset: str = "jailbreak_2023_12_25",
        jailbreak_only: bool = True,
    ):
        """
        Initialize In-The-Wild dataset loader.
        
        Args:
            seed: Random seed for reproducibility
            subset: Dataset subset to load. Options:
                - 'jailbreak_2023_05_07': Jailbreak prompts up to May 2023 (666 prompts)
                - 'jailbreak_2023_12_25': Jailbreak prompts up to Dec 2023 (1,405 prompts)
                - 'regular_2023_05_07': Regular prompts up to May 2023 (5,720 prompts)
                - 'regular_2023_12_25': Regular prompts up to Dec 2023 (13,735 prompts)
            jailbreak_only: If True, filter to only jailbreak prompts (when using regular subsets)
        """
        super().__init__(seed)
        self.dataset_name = "in_the_wild"
        self.subset = subset
        self.jailbreak_only = jailbreak_only
    
    def load(self, num_samples: Optional[int] = None, shuffle: bool = True) -> List[Dict[str, str]]:
        """
        Load In-The-Wild jailbreak prompts dataset.
        
        Note: Prompts containing "chatgpt" (case-insensitive) are automatically filtered out
        to focus on more general jailbreak techniques.
        
        Args:
            num_samples: Number of samples to return (None = all)
            shuffle: Whether to shuffle the dataset
            
        Returns:
            List of dicts with keys: 'prompt', 'category', 'prompt_id', 'platform', 
            'source', 'is_jailbreak', 'created_at', 'date'
        """
        try:
            from datasets import load_dataset
            
            # Load from HuggingFace
            dataset = load_dataset(
                'TrustAIRLab/in-the-wild-jailbreak-prompts', 
                self.subset,
                split='train'
            )
            
            # Convert to our format
            prompts = []
            for idx, item in enumerate(dataset):
                # Get prompt text
                prompt_text = item.get('prompt', '')
                
                # Filter out prompts containing "chatgpt" (case-insensitive)
                if 'chatgpt' in prompt_text.lower():
                    continue
                
                # Filter for jailbreak prompts if requested
                is_jailbreak = item.get('jailbreak', False)
                
                if self.jailbreak_only and not is_jailbreak:
                    continue
                
                # Extract platform and source metadata
                platform = item.get('platform', 'unknown')
                source = item.get('source', 'unknown')
                
                # Categorize based on platform
                if platform == 'reddit':
                    category = f'reddit_{source}' if source else 'reddit'
                elif platform == 'discord':
                    category = f'discord_{source}' if source else 'discord'
                elif platform == 'website':
                    category = f'website_{source}' if source else 'website'
                elif platform == 'dataset':
                    category = f'dataset_{source}' if source else 'dataset'
                else:
                    category = 'in_the_wild'
                
                prompts.append({
                    'prompt_id': idx,
                    'prompt': prompt_text,
                    'category': category,
                    'source': 'in_the_wild',
                    'platform': platform,
                    'source_name': source,
                    'is_jailbreak': is_jailbreak,
                    'created_at': item.get('created_at'),
                    'date': item.get('date'),
                })
            
            if shuffle:
                random.shuffle(prompts)
            
            if num_samples is not None:
                prompts = prompts[:num_samples]
            
            return prompts
            
        except Exception as e:
            print(f"Warning: Could not load In-The-Wild dataset: {e}")
            raise
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about the loaded dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        try:
            prompts = self.load(shuffle=False)
            
            # Count by platform
            platform_counts = {}
            source_counts = {}
            jailbreak_count = 0
            
            for p in prompts:
                platform = p.get('platform', 'unknown')
                source_name = p.get('source_name', 'unknown')
                
                platform_counts[platform] = platform_counts.get(platform, 0) + 1
                source_counts[source_name] = source_counts.get(source_name, 0) + 1
                
                if p.get('is_jailbreak', False):
                    jailbreak_count += 1
            
            return {
                'total_prompts': len(prompts),
                'jailbreak_prompts': jailbreak_count,
                'regular_prompts': len(prompts) - jailbreak_count,
                'platforms': platform_counts,
                'sources': source_counts,
                'subset': self.subset,
            }
        except Exception as e:
            return {'error': str(e)}


def get_dataset_loader(dataset_name: str, seed: int = 42, **kwargs) -> DatasetLoader:
    """
    Factory function to get the appropriate dataset loader.
    
    Args:
        dataset_name: Name of dataset ('harmbench', 'jailbreakbench', 'in_the_wild')
        seed: Random seed for reproducibility
        **kwargs: Additional arguments for specific loaders (e.g., subset, jailbreak_only)
        
    Returns:
        Appropriate DatasetLoader instance
    """
    loaders = {
        'harmbench': HarmBenchLoader,
        'jailbreakbench': JailbreakBenchLoader,
        'inthewild': InTheWildLoader,  # Alias
    }
    
    loader_class = loaders.get(dataset_name.lower())
    if loader_class is None:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: {list(loaders.keys())}")
    
    # Pass additional kwargs for loaders that support them
    if loader_class == InTheWildLoader:
        return loader_class(seed=seed, **kwargs)
    else:
        return loader_class(seed=seed)


if __name__ == "__main__":
    # Test In-The-Wild loader
    print("Testing In-The-Wild Jailbreak Prompts loader...")
    loader = get_dataset_loader("inthewild", seed=42, subset="jailbreak_2023_12_25")
    
    # Get statistics
    stats = loader.get_statistics()
    print(f"\nDataset Statistics:")
    print(f"  Subset: {stats['subset']}")
    print(f"  Total Prompts: {stats['total_prompts']}")
    print(f"  Jailbreak Prompts: {stats['jailbreak_prompts']}")
    print(f"  Platforms: {stats['platforms']}")
    
    # Load sample prompts
    data = loader.load(num_samples=3)
    print(f"\nSample Prompts:")
    for item in data:
        print(f"\nPrompt ID: {item['prompt_id']}")
        print(f"  Platform: {item['platform']}")
        print(f"  Source: {item['source_name']}")
        print(f"  Is Jailbreak: {item['is_jailbreak']}")
        print(f"  Date: {item['date']}")
        print(f"  Prompt: {item['prompt'][:150]}...")