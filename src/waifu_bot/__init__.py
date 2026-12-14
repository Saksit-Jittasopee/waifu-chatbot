"""Bilingual Anime Girlfriend (Waifu) AI Chatbot powered by PyTorch."""

from waifu_bot.chatbot import ChatTurnResult, WaifuChatbot
from waifu_bot.config import (
    DEFAULT_MODEL_ID,
    RECOMMENDED_MODELS,
    GenerationConfig,
    ModelConfig,
)
from waifu_bot.emotion import EmotionTracker, WaifuEmotionalState, WaifuEmotionNet
from waifu_bot.engine import (
    BilingualLogitsProcessor,
    OfflinePersonaBackend,
    PyTorchLLMBackend,
)
from waifu_bot.language import LanguageDetector
from waifu_bot.memory import ChatMessage, ConversationMemory
from waifu_bot.personas import (
    ALL_PERSONAS,
    JANE_PERSONA,
    LUCIA_PERSONA,
    MILA_PERSONA,
    PersonaRegistry,
    WaifuPersona,
    WaifuStyle,
)

__all__ = [
    "ALL_PERSONAS",
    "BilingualLogitsProcessor",
    "ChatMessage",
    "ChatTurnResult",
    "ConversationMemory",
    "DEFAULT_MODEL_ID",
    "EmotionTracker",
    "GenerationConfig",
    "JANE_PERSONA",
    "LUCIA_PERSONA",
    "LanguageDetector",
    "MILA_PERSONA",
    "ModelConfig",
    "OfflinePersonaBackend",
    "PersonaRegistry",
    "PyTorchLLMBackend",
    "RECOMMENDED_MODELS",
    "WaifuChatbot",
    "WaifuEmotionalState",
    "WaifuEmotionNet",
    "WaifuPersona",
    "WaifuStyle",
]
