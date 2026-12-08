"""Local vision-language model (Qwen3-VL via llama.cpp `llama-server`)."""

from .client import VLM, VLMError, get_vlm, image_part, stop_vlm

__all__ = ["VLM", "VLMError", "get_vlm", "image_part", "stop_vlm"]
