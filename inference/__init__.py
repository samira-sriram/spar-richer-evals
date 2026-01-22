"""Inference module for model loading and logit extraction."""

from .model_loader import ModelLoader, load_model
from .inference_engine import InferenceEngine, apply_chat_template
from .logit_amplifier import LogitAmplifier, compare_baseline_vs_amplified

__all__ = [
    'ModelLoader',
    'load_model',
    'InferenceEngine',
    'apply_chat_template',
    'LogitAmplifier',
    'compare_baseline_vs_amplified',
]
