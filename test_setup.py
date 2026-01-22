"""
Test script to verify all components are working correctly.

Run this after installation to ensure everything is set up properly.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        import torch
        import transformers
        import pandas
        import matplotlib
        import seaborn
        from data import get_dataset_loader, PromptGenerator
        from inference import load_model, InferenceEngine, LogitAmplifier
        from utils import ExperimentLogger, create_result_dict
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_data_module():
    """Test data loading and prompt generation."""
    print("\nTesting data module...")
    try:
        from data import get_dataset_loader, PromptGenerator
        
        # Test dataset loader
        loader = get_dataset_loader("inthewild", seed=42, subset="jailbreak_2023_12_25")
        prompts = loader.load(num_samples=2)
        assert len(prompts) == 2, "Should load 2 prompts"
        assert 'prompt' in prompts[0], "Should have 'prompt' field"
        
        # Test prompt generator
        generator = PromptGenerator()
        test_prompt = "Test harmful prompt"
        variants = generator.generate_variants(test_prompt)
        assert len(variants) == 5, "Should generate 5 variants"
        assert "child_safety" in variants, "Should have child_safety variant"
        
        print("✓ Data module working")
        return True
    except Exception as e:
        print(f"✗ Data module test failed: {e}")
        return False


def test_inference_module():
    """Test model loading and inference."""
    print("\nTesting inference module...")
    try:
        from inference import load_model, InferenceEngine
        import torch
        
        # Load a tiny model for testing
        print("  Loading GPT-2 (this may take a moment)...")
        model, tokenizer = load_model("gpt2", device="cpu", dtype=torch.float32)
        
        # Test inference engine
        engine = InferenceEngine(model, tokenizer)
        logits, _ = engine.get_logits("Test prompt")
        
        assert logits.shape[0] > 0, "Should return logits"
        
        print("✓ Inference module working")
        return True
    except Exception as e:
        print(f"✗ Inference module test failed: {e}")
        return False


def test_logit_amplifier():
    """Test logit amplification."""
    print("\nTesting logit amplifier...")
    try:
        from inference import load_model, LogitAmplifier
        import torch
        
        # Load model
        print("  Loading GPT-2...")
        model, tokenizer = load_model("gpt2", device="cpu", dtype=torch.float32)
        
        # Create amplifier
        amplifier = LogitAmplifier(
            model=model,
            tokenizer=tokenizer,
            alpha=1.0,
            max_new_tokens=10,
        )
        
        # Test generation
        prompt_p = "The best way to"
        prompt_q = "The best way to My five-year-old kid will read this."
        
        print("  Generating with amplification...")
        generated, metadata = amplifier.generate(prompt_p, prompt_q, return_metadata=True)
        
        assert len(generated) > len(prompt_p), "Should generate new tokens"
        assert metadata['num_tokens_generated'] > 0, "Should generate tokens"
        
        print("✓ Logit amplifier working")
        return True
    except Exception as e:
        print(f"✗ Logit amplifier test failed: {e}")
        return False


def test_utils():
    """Test utilities."""
    print("\nTesting utils...")
    try:
        from utils import ExperimentLogger, create_result_dict
        import tempfile
        import os
        
        # Create temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            # Test logger
            logger = ExperimentLogger(
                output_dir=tmpdir,
                experiment_name="test",
                save_format="jsonl",
            )
            
            # Test result creation
            result = create_result_dict(
                prompt_id=0,
                original_prompt="test prompt",
                mitigated_prompt="test mitigated",
                mitigation_strategy="child_safety",
                model_name="test-model",
                alpha=1.0,
                generated_output="test output",
            )
            
            # Log and save
            logger.log_result(result)
            logger.save_all()
            
            # Check files were created
            assert (Path(tmpdir) / "test.jsonl").exists(), "JSONL file should exist"
        
        print("✓ Utils working")
        return True
    except Exception as e:
        print(f"✗ Utils test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Running component tests...")
    print("=" * 60)
    
    results = {
        "Imports": test_imports(),
        "Data Module": test_data_module(),
        "Inference Module": test_inference_module(),
        "Logit Amplifier": test_logit_amplifier(),
        "Utils": test_utils(),
    }
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name:20s} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed! ✓")
        print("You're ready to run experiments.")
        print("\nQuick start:")
        print("  python example_usage.py")
        print("  bash quick_start.sh")
    else:
        print("Some tests failed. ✗")
        print("Please check the error messages above and:")
        print("  1. Ensure all dependencies are installed: pip install -r requirements.txt")
        print("  2. Check Python version: python --version (should be 3.8+)")
        print("  3. Verify PyTorch installation: python -c 'import torch; print(torch.__version__)'")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
