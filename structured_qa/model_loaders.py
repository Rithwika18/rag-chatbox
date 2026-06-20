"""
Model loading module for Structured QA.

Provides utilities to load GGUF models via llama-cpp-python for local inference.
Models are downloaded automatically from HuggingFace Hub.
"""

import subprocess

from loguru import logger


def gpu_available() -> bool:
    """Check if an NVIDIA GPU is available via nvidia-smi."""
    try:
        subprocess.check_output("nvidia-smi")
        return True
    except Exception:
        return False


class LlamaModel:
    """
    Wrapper around llama-cpp-python's Llama model for chat completions.

    Provides a simple get_response(messages) interface that abstracts
    away the raw llama.cpp API.
    """

    def __init__(self, model):
        self.model = model

    def get_response(self, messages: list[dict]) -> str:
        """
        Generate a chat completion response from the model.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            The model's response text.
        """
        result = self.model.create_chat_completion(messages)
        return result["choices"][0]["message"]["content"]


def load_llama_cpp_model(model_id: str) -> LlamaModel:
    """
    Load a GGUF model from HuggingFace Hub using llama-cpp-python.

    The model is downloaded automatically on first use and cached locally.

    Args:
        model_id: Model identifier in format 'owner/repo/filename.gguf'.
            Example: 'bartowski/Qwen2.5-3B-Instruct-GGUF/Qwen2.5-3B-Instruct-Q8_0.gguf'

    Returns:
        A LlamaModel instance ready for inference.
    """
    import os
    from llama_cpp import Llama

    org, repo, filename = model_id.split("/")

    has_gpu = gpu_available()
    cpu_count = os.cpu_count() or 4
    n_threads = max(1, min(8, cpu_count))  # Sweet spot for CPU inference is 4-8 threads

    logger.info(f"GPU available: {has_gpu} | CPU Threads allocated: {n_threads}")
    logger.info(f"Loading model: {model_id}")

    model = Llama.from_pretrained(
        repo_id=f"{org}/{repo}",
        filename=filename,
        n_ctx=4096,  # 4096 is optimal for CPU; default 32k is too slow and heavy on CPU
        verbose=False,
        n_gpu_layers=-1 if has_gpu else 0,
        n_threads=n_threads,
    )

    logger.success("Model loaded successfully")
    return LlamaModel(model=model)
