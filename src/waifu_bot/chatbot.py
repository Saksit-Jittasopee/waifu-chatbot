"""High-level WaifuChatbot service orchestrating personas, emotion, memory, and PyTorch LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List

from waifu_bot.config import GenerationConfig, ModelConfig
from waifu_bot.emotion import EmotionTracker, WaifuEmotionalState
from waifu_bot.engine import ChatBackend, OfflinePersonaBackend, PyTorchLLMBackend
from waifu_bot.language import LanguageDetector
from waifu_bot.memory import ChatMessage, ConversationMemory
from waifu_bot.personas import PersonaRegistry, WaifuPersona
from waifu_bot.security import (
    SlidingWindowRateLimiter,
    sanitize_assistant_output,
    sanitize_user_input,
)


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured response and live emotional snapshot from a single Q&A turn."""

    waifu_key: str
    waifu_name: str
    waifu_thai_name: str
    reply: str
    detected_language: str
    mood: str
    affection: int
    jealousy: int
    blush: int
    discipline: int


class WaifuChatbot:
    """Main interactive Q&A controller supporting 3 anime girlfriend personas in Thai & English."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        backend: ChatBackend | None = None,
        registry: PersonaRegistry | None = None,
        default_waifu: str = "jane",
        offline_demo: bool = False,
    ) -> None:
        self.config = config or ModelConfig()
        self.registry = registry or PersonaRegistry()
        self.language_detector = LanguageDetector()
        self.emotion_tracker = EmotionTracker(device=self.config.torch_device)
        self.memory = ConversationMemory(max_turns=self.config.max_history_turns)
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=self.config.security.max_requests_per_minute,
        )
        if backend is not None:
            self.backend: ChatBackend = backend
        elif offline_demo:
            self.backend = OfflinePersonaBackend()
        else:
            self.backend = PyTorchLLMBackend(self.config)

        self._active_persona: WaifuPersona = self.registry.get(default_waifu)

    @property
    def active_persona(self) -> WaifuPersona:
        """Currently selected Waifu persona."""
        return self._active_persona

    @property
    def is_model_loaded(self) -> bool:
        """Return True when the underlying generation backend is loaded in memory."""
        return self.backend.is_loaded

    def preload_model(self) -> None:
        """Eagerly load PyTorch weights and tokenizer into memory before the first turn."""
        self.backend.load()

    def list_personas(self) -> List[WaifuPersona]:
        """List all selectable Waifu personas (Jane, Lucia, Mila)."""
        return self.registry.list_all()

    def select_waifu(self, identifier: str) -> WaifuPersona:
        """Switch the active Waifu by key ('jane'), Thai name ('ลูเซีย'), or number ('1'..'3')."""
        self._active_persona = self.registry.get(identifier)
        return self._active_persona

    def get_emotional_state(self, waifu_key: str | None = None) -> WaifuEmotionalState:
        """Inspect current affection, jealousy, blush, discipline, and mood."""
        key = waifu_key or self._active_persona.key
        return self.emotion_tracker.get_state(key)

    def get_history(self, waifu_key: str | None = None) -> List[ChatMessage]:
        """Return recorded chat messages for the active or specified Waifu."""
        key = waifu_key or self._active_persona.key
        return self.memory.get_messages(key)

    def reset_conversation(self, waifu_key: str | None = None) -> None:
        """Clear chat history and reset emotional meters for one or all characters."""
        if waifu_key is None:
            self.memory.clear()
            self.emotion_tracker.reset()
            self.rate_limiter.reset()
        else:
            resolved = self.registry.get(waifu_key).key
            self.memory.clear(resolved)
            self.emotion_tracker.reset(resolved)

    def build_prompt_messages(
        self,
        user_message: str,
        *,
        persona: WaifuPersona,
        mood: str,
        language_directive: str,
    ) -> List[Dict[str, str]]:
        """Assemble the HuggingFace chat message list for the current turn."""
        system_prompt = persona.build_system_prompt(
            mood=mood,
            language_directive=language_directive,
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.memory.get_recent_hf_messages(persona.key))
        messages.append({"role": "user", "content": user_message})
        return messages

    def ask(
        self,
        user_message: str,
        *,
        generation_config: GenerationConfig | None = None,
    ) -> ChatTurnResult:
        """Validate, rate-limit, and send a Thai or English message to the active Waifu."""
        cleaned = sanitize_user_input(user_message, self.config.security)
        self.rate_limiter.check_and_record()

        persona = self._active_persona
        lang_analysis = self.language_detector.analyze(cleaned)
        directive = self.language_detector.build_directive(cleaned)
        state = self.emotion_tracker.update(persona.key, cleaned)

        prompt_messages = self.build_prompt_messages(
            cleaned,
            persona=persona,
            mood=state.mood,
            language_directive=directive,
        )
        raw_reply = self.backend.generate_reply(
            prompt_messages,
            generation_config=generation_config,
            persona_key=persona.key,
            mood=state.mood,
            language=lang_analysis.primary_language,
        )
        reply = sanitize_assistant_output(raw_reply, self.config.security) or "..."
        self.memory.add_turn(persona.key, cleaned, reply)

        return ChatTurnResult(
            waifu_key=persona.key,
            waifu_name=persona.name,
            waifu_thai_name=persona.thai_name,
            reply=reply,
            detected_language=lang_analysis.code,
            mood=state.mood,
            affection=state.affection,
            jealousy=state.jealousy,
            blush=state.blush,
            discipline=state.discipline,
        )

    def stream_ask(
        self,
        user_message: str,
        *,
        generation_config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """Validate input synchronously and return a live token chunk iterator."""
        cleaned = sanitize_user_input(user_message, self.config.security)
        self.rate_limiter.check_and_record()

        persona = self._active_persona
        lang_analysis = self.language_detector.analyze(cleaned)
        directive = self.language_detector.build_directive(cleaned)
        state = self.emotion_tracker.update(persona.key, cleaned)
        prompt_messages = self.build_prompt_messages(
            cleaned,
            persona=persona,
            mood=state.mood,
            language_directive=directive,
        )
        return self._iter_reply_stream(
            cleaned_user_text=cleaned,
            persona_key=persona.key,
            prompt_messages=prompt_messages,
            generation_config=generation_config,
            mood=state.mood,
            primary_language=lang_analysis.primary_language,
        )

    def _iter_reply_stream(
        self,
        *,
        cleaned_user_text: str,
        persona_key: str,
        prompt_messages: List[Dict[str, str]],
        generation_config: GenerationConfig | None,
        mood: str,
        primary_language: str,
    ) -> Iterator[str]:
        chunks: List[str] = []
        for raw_chunk in self.backend.generate_reply_stream(
            prompt_messages,
            generation_config=generation_config,
            persona_key=persona_key,
            mood=mood,
            language=primary_language,
        ):
            chunks.append(raw_chunk)
            yield raw_chunk

        full_reply = sanitize_assistant_output("".join(chunks), self.config.security) or "..."
        self.memory.add_turn(persona_key, cleaned_user_text, full_reply)
