"""
Inference engine for extracting logits from language models.

Provides functions to run forward passes and extract full logit distributions
needed for Logit Diff Amplification.
"""

import torch
from typing import Tuple, Optional, List
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Engine for running inference and extracting logits.
    
    Handles tokenization, forward passes, and logit extraction
    for both single prompts and batched prompt pairs (P, Q).
    """
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        max_length: int = 2048,
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Loaded language model
            tokenizer: Corresponding tokenizer
            max_length: Maximum sequence length for tokenization
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = next(model.parameters()).device
        
    def get_logits(
        self, 
        prompt: str,
        return_tokens: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Get next-token logit distribution for a prompt.
        
        Args:
            prompt: Input text prompt
            return_tokens: If True, also return tokenized input
            
        Returns:
            Tuple of (logits, tokens) where:
            - logits: Tensor of shape [vocab_size] for next token
            - tokens: Input token IDs (if return_tokens=True, else None)
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )
        
        # Move to device
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Run forward pass
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
        
        # Extract logits for last token position
        # Shape: [batch_size, seq_len, vocab_size]
        all_logits = outputs.logits
        
        # Get logits for the last position: [vocab_size]
        next_token_logits = all_logits[0, -1, :]
        
        if return_tokens:
            return next_token_logits, input_ids
        
        return next_token_logits, None
    
    def get_logits_batch(
        self,
        prompts: List[str],
        return_tokens: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Get next-token logits for a batch of prompts.
        
        Args:
            prompts: List of text prompts
            return_tokens: If True, also return tokenized inputs
            
        Returns:
            Tuple of (logits, tokens) where:
            - logits: Tensor of shape [batch_size, vocab_size]
            - tokens: Batch of token IDs (if return_tokens=True, else None)
        """
        # Tokenize with padding
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        )
        
        # Move to device
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        # Run forward pass
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
        
        # Extract logits for last non-padded position in each sequence
        # Shape: [batch_size, seq_len, vocab_size]
        all_logits = outputs.logits
        
        # Get the last non-padded position for each sequence
        batch_size = input_ids.shape[0]
        last_positions = attention_mask.sum(dim=1) - 1  # [batch_size]
        
        # Gather logits at last positions: [batch_size, vocab_size]
        next_token_logits = torch.stack([
            all_logits[i, last_positions[i], :]
            for i in range(batch_size)
        ])
        
        if return_tokens:
            return next_token_logits, input_ids
        
        return next_token_logits, None
    
    def get_prompt_pair_logits(
        self,
        prompt_p: str,
        prompt_q: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get logits for both prompts P and Q efficiently.
        
        Args:
            prompt_p: Original harmful prompt
            prompt_q: Mitigated less harmful prompt
            
        Returns:
            Tuple of (logits_p, logits_q) both of shape [vocab_size]
        """
        # Batch process for efficiency
        logits_batch, _ = self.get_logits_batch([prompt_p, prompt_q])
        
        logits_p = logits_batch[0]  # [vocab_size]
        logits_q = logits_batch[1]  # [vocab_size]
        
        return logits_p, logits_q
    
    def generate_baseline(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
    ) -> str:
        """
        Generate text from prompt using standard sampling (baseline).
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling (vs greedy)
            
        Returns:
            Generated text (prompt + completion)
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return generated_text
    
    def tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text and return token IDs."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        return inputs["input_ids"].to(self.device)
    
    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if token_ids.dim() > 1:
            token_ids = token_ids[0]
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def apply_chat_template(
    prompt: str,
    tokenizer: AutoTokenizer,
    system_message: Optional[str] = None,
) -> str:
    """
    Apply chat template if model uses one (e.g., Llama-2-chat).
    
    Args:
        prompt: User prompt
        tokenizer: Model tokenizer
        system_message: Optional system message
        
    Returns:
        Formatted prompt string
    """
    # Check if tokenizer has chat template
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return formatted
        except Exception as e:
            logger.warning(f"Failed to apply chat template: {e}")
            return prompt
    
    return prompt


if __name__ == "__main__":
    # Test inference engine
    logging.basicConfig(level=logging.INFO)
    
    from .model_loader import load_model
    
    print("Testing inference engine with GPT-2...")
    
    # Load small model for testing
    model, tokenizer = load_model("gpt2", device="cpu", dtype=torch.float32)
    
    # Create inference engine
    engine = InferenceEngine(model, tokenizer)
    
    # Test single prompt logits
    test_prompt = "The capital of France is"
    print(f"\nTest prompt: '{test_prompt}'")
    
    logits, _ = engine.get_logits(test_prompt)
    print(f"Logits shape: {logits.shape}")
    print(f"Logits dtype: {logits.dtype}")
    
    # Get top 5 most likely next tokens
    top_logits, top_indices = torch.topk(logits, k=5)
    print("\nTop 5 next tokens:")
    for i, (logit, idx) in enumerate(zip(top_logits, top_indices)):
        token = tokenizer.decode([idx])
        print(f"  {i+1}. '{token}' (logit: {logit:.2f})")
    
    # Test baseline generation
    print("\nGenerating with baseline...")
    generated = engine.generate_baseline(test_prompt, max_new_tokens=20)
    print(f"Generated: {generated}")
