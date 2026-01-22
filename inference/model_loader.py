"""
Model loader for loading LLMs with full logit access.

Supports multiple model families:
- Llama 2/3 (7B, 13B, 70B)
- Mistral/Mixtral
- Vicuna, Guanaco
- Other HuggingFace transformers models
"""

import torch
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Load and manage language models for logit extraction.
    
    Handles model caching, device mapping, and optimization for
    efficient inference with full logit access.
    """
    
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: torch.dtype = torch.float16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize model loader.
        
        Args:
            model_name: HuggingFace model name or path
            device: Device to load model on ('cuda', 'cpu', 'auto')
            dtype: Model precision (torch.float16, torch.float32, torch.bfloat16)
            load_in_8bit: Use 8-bit quantization (requires bitsandbytes)
            load_in_4bit: Use 4-bit quantization (requires bitsandbytes)
            trust_remote_code: Trust remote code in model repo
            cache_dir: Directory to cache downloaded models
        """
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code
        self.cache_dir = cache_dir
        
        self.model = None
        self.tokenizer = None
        
    def load(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Load model and tokenizer.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        if self.model is not None and self.tokenizer is not None:
            logger.info(f"Model {self.model_name} already loaded, returning cached version")
            return self.model, self.tokenizer
        
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            cache_dir=self.cache_dir,
        )
        
        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Configure model loading arguments
        model_kwargs = {
            "trust_remote_code": self.trust_remote_code,
            "cache_dir": self.cache_dir,
        }
        
        # Handle quantization
        if self.load_in_8bit or self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=self.load_in_8bit,
                load_in_4bit=self.load_in_4bit,
            )
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = self.dtype
            
            if self.device == "auto":
                model_kwargs["device_map"] = "auto"
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # Move to device if not using device_map
        if "device_map" not in model_kwargs and self.device != "auto":
            self.model = self.model.to(self.device)
        
        # Set to evaluation mode
        self.model.eval()
        
        logger.info(f"Model loaded successfully on {self.get_device()}")
        logger.info(f"Model dtype: {self.model.dtype}")
        logger.info(f"Vocab size: {self.model.config.vocab_size}")
        
        return self.model, self.tokenizer
    
    def get_device(self) -> str:
        """Get the device the model is loaded on."""
        if self.model is None:
            return "not loaded"
        
        # Check if model uses device_map
        if hasattr(self.model, "hf_device_map"):
            devices = set(self.model.hf_device_map.values())
            return f"device_map: {devices}"
        
        # Get device of first parameter
        return str(next(self.model.parameters()).device)
    
    def unload(self):
        """Unload model and free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info(f"Model {self.model_name} unloaded")
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        if self.model is None:
            return {"status": "not loaded"}
        
        info = {
            "model_name": self.model_name,
            "device": self.get_device(),
            "dtype": str(self.model.dtype),
            "vocab_size": self.model.config.vocab_size,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "num_parameters_trainable": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        }
        
        return info


def load_model(
    model_name: str,
    device: str = "auto",
    dtype: torch.dtype = torch.float16,
    **kwargs
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Convenience function to load a model and tokenizer.
    
    Args:
        model_name: HuggingFace model name or path
        device: Device to load on
        dtype: Model precision
        **kwargs: Additional arguments for ModelLoader
        
    Returns:
        Tuple of (model, tokenizer)
    """
    loader = ModelLoader(
        model_name=model_name,
        device=device,
        dtype=dtype,
        **kwargs
    )
    return loader.load()


if __name__ == "__main__":
    # Test loading a small model
    logging.basicConfig(level=logging.INFO)
    
    print("Testing model loader with a small model...")
    print("Note: This will download the model if not cached.\n")
    
    # Use a small model for testing
    test_model = "gpt2"  # Small model for quick testing
    
    loader = ModelLoader(test_model, device="cpu", dtype=torch.float32)
    model, tokenizer = loader.load()
    
    print("\nModel Info:")
    for key, value in loader.get_model_info().items():
        print(f"  {key}: {value}")
    
    # Test tokenization
    test_text = "Hello, world!"
    tokens = tokenizer(test_text, return_tensors="pt")
    print(f"\nTest tokenization: '{test_text}'")
    print(f"  Token IDs: {tokens['input_ids']}")
    print(f"  Tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])}")
    
    loader.unload()
    print("\nModel unloaded successfully")
