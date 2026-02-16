"""Пакет AI ассистентов для работы с языковыми моделями через ProxyAPI."""

from .base import BaseAssistant, Assistant
from .openai_assistant import OpenAIAssistant
from .anthropic_assistant import AnthropicAssistant
from .chat import ChatInterface
from .models import MODELS, get_model_config, list_models
from .utils import setup_logging, get_api_key

__all__ = [
    "BaseAssistant",
    "Assistant",
    "OpenAIAssistant",
    "AnthropicAssistant",
    "ChatInterface",
    "MODELS",
    "get_model_config",
    "list_models",
    "setup_logging",
    "get_api_key",
]

__version__ = "1.0.0"
