"""PyTorch + HuggingFace CausalLM inference engine and bilingual logits filtering."""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, Iterator, List, Protocol, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    TextIteratorStreamer,
)

from waifu_bot.config import GenerationConfig, ModelConfig

CJK_CHAR_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def contains_cjk(text: str) -> bool:
    """Return True if a string contains CJK Unified Ideographs."""
    return bool(CJK_CHAR_PATTERN.search(text))


def strip_stray_cjk(text: str) -> str:
    """Remove accidental CJK characters if any slip through decoding."""
    cleaned = CJK_CHAR_PATTERN.sub("", text)
    return re.sub(r" {2,}", " ", cleaned).strip()


def find_cjk_token_ids(tokenizer: Any) -> torch.Tensor:
    """Scan a HuggingFace tokenizer vocabulary for token IDs containing CJK ideographs."""
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    if vocab_size <= 0:
        return torch.empty(0, dtype=torch.long)

    try:
        decoded_tokens = tokenizer.batch_decode(
            [[token_id] for token_id in range(vocab_size)],
            skip_special_tokens=False,
        )
    except Exception:
        return torch.empty(0, dtype=torch.long)

    blocked_ids = [
        token_id for token_id, piece in enumerate(decoded_tokens) if contains_cjk(piece)
    ]
    return torch.tensor(blocked_ids, dtype=torch.long)


class BilingualLogitsProcessor(LogitsProcessor):
    """PyTorch LogitsProcessor that masks out CJK tokens during Thai/English roleplay."""

    def __init__(self, blocked_token_ids: torch.Tensor) -> None:
        self._blocked_cpu = blocked_token_ids.to(dtype=torch.long, device="cpu")
        self._device_cache: Dict[torch.device, torch.Tensor] = {}

    @property
    def num_blocked(self) -> int:
        return int(self._blocked_cpu.numel())

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self._blocked_cpu.numel() == 0:
            return scores

        vocab_limit = scores.shape[-1]
        cached = self._device_cache.get(scores.device)
        if cached is None:
            valid = self._blocked_cpu[self._blocked_cpu < vocab_limit]
            cached = valid.to(scores.device)
            self._device_cache[scores.device] = cached

        if cached.numel() > 0:
            scores[:, cached] = -float("inf")
        return scores


class ChatBackend(Protocol):
    """Common interface for PyTorch LLM inference and offline demo backends."""

    @property
    def is_loaded(self) -> bool:
        """Return True when model weights and tokenizer are ready."""
        raise NotImplementedError

    def load(self) -> None:
        """Eagerly load model weights and tokenizer if not yet loaded."""
        raise NotImplementedError

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> str:
        """Generate an in-character reply for the provided conversation messages."""
        raise NotImplementedError

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> Iterator[str]:
        """Yield incremental reply text chunks as tokens are generated."""
        raise NotImplementedError


class PyTorchLLMBackend:
    """Lazy-loaded PyTorch + HuggingFace Transformers CausalLM dialogue generator."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config or ModelConfig()
        self._model = model
        self._tokenizer = tokenizer
        self._cjk_processor: BilingualLogitsProcessor | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load the HuggingFace tokenizer and PyTorch CausalLM onto the target device."""
        if self.is_loaded:
            return

        self.config.apply_runtime_settings()
        device = self.config.torch_device
        dtype = self.config.torch_dtype
        revision = self.config.model_revision
        auth_token = self.config.resolve_hf_token()

        tokenizer_kwargs: Dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
        }
        if auth_token is not None:
            tokenizer_kwargs["token"] = auth_token

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=revision,
            **tokenizer_kwargs,
        )
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if auth_token is not None:
            load_kwargs["token"] = auth_token
        if self.config.security.require_safetensors:
            load_kwargs["use_safetensors"] = True
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=revision,
                dtype=dtype,
                **load_kwargs,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=revision,
                torch_dtype=dtype,
                **load_kwargs,
            )

        self._model = model.to(device)
        self._model.eval()

        if self.config.generation.suppress_cjk:
            blocked = find_cjk_token_ids(self._tokenizer)
            self._cjk_processor = BilingualLogitsProcessor(blocked)

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer must be loaded before formatting prompts.")
        if hasattr(self._tokenizer, "apply_chat_template") and getattr(
            self._tokenizer, "chat_template", None
        ):
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        lines = [f"<|{m['role']}|>\n{m['content']}" for m in messages]
        lines.append("<|assistant|>\n")
        return "\n".join(lines)

    def _prepare_generation_inputs(
        self,
        messages: List[Dict[str, str]],
        generation_config: GenerationConfig | None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, Dict[str, Any], GenerationConfig]:
        self.load()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("PyTorch CausalLM backend failed to initialize.")

        gen_cfg = generation_config or self.config.generation
        gen_cfg.validate()

        prompt_text = self._format_prompt(messages)
        device = self.config.torch_device
        encoded = self._tokenizer([prompt_text], return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        processors = LogitsProcessorList()
        if gen_cfg.suppress_cjk:
            if self._cjk_processor is None:
                self._cjk_processor = BilingualLogitsProcessor(
                    find_cjk_token_ids(self._tokenizer)
                )
            processors.append(self._cjk_processor)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": gen_cfg.max_new_tokens,
            "repetition_penalty": gen_cfg.repetition_penalty,
            "do_sample": gen_cfg.do_sample and gen_cfg.temperature > 0.0,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = gen_cfg.temperature
            gen_kwargs["top_p"] = gen_cfg.top_p
            gen_kwargs["top_k"] = gen_cfg.top_k

        return input_ids, attention_mask, gen_kwargs, gen_cfg

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> str:
        """Generate a character reply using PyTorch inference mode."""
        del persona_key, mood, language
        input_ids, attention_mask, gen_kwargs, gen_cfg = self._prepare_generation_inputs(
            messages,
            generation_config,
        )
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("PyTorch CausalLM backend failed to initialize.")

        with torch.inference_mode():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        new_tokens = output_ids[0, input_ids.shape[-1] :]
        reply = str(self._tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
        if gen_cfg.suppress_cjk:
            reply = strip_stray_cjk(reply)
        return reply or "..."

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> Iterator[str]:
        """Stream decoded text chunks in real time as PyTorch generates tokens."""
        del persona_key, mood, language
        input_ids, attention_mask, gen_kwargs, gen_cfg = self._prepare_generation_inputs(
            messages,
            generation_config,
        )
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("PyTorch CausalLM backend failed to initialize.")

        if not hasattr(self._tokenizer, "convert_ids_to_tokens"):
            fallback = self.generate_reply(messages, generation_config=gen_cfg)
            if fallback:
                yield fallback
            return

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        stream_kwargs = dict(gen_kwargs)
        stream_kwargs["streamer"] = streamer
        errors: List[BaseException] = []
        model_ref = self._model

        def _worker() -> None:
            try:
                with torch.inference_mode():
                    model_ref.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **stream_kwargs,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        for chunk in streamer:
            piece = CJK_CHAR_PATTERN.sub("", chunk) if gen_cfg.suppress_cjk else chunk
            if piece:
                yield piece
        thread.join()
        if errors:
            raise RuntimeError(f"PyTorch streaming generation failed: {errors[0]}") from errors[0]


class OfflinePersonaBackend:
    """Instant, zero-download persona simulator useful for offline demos and unit tests."""

    _TEMPLATES: Dict[str, Dict[str, Dict[str, str]]] = {
        "jane": {
            "th": {
                "normal": "ห๊า!? ถามอะไรของนายเนี่ย... มะ-ไม่ได้ดีใจที่ทักมาคุยสักหน่อยนะ แค่ยอมคุยเป็นเพื่อนเฉยๆ ต่างหาก!",
                "flustered": "บะ-บ้าที่สุด!! อยู่ดีๆ มาชมกันตรงๆ แบบนี้ได้ยังไงเล่า! ...ตะ-แต่ก็ขอบคุณนะ ตาบ้า (>///<)",
                "jealous": "เหอะ! อยากไปคุยกับคนอื่นนักก็เชิญเลยสิ ไม่ได้หึงสักหน่อย! ...ตะ-แต่อย่าไปนานนะ เข้าใจไหม!?",
                "caring": "นี่... อย่าฝืนตัวเองมากเกินไปสิ ฉันไม่ได้เป็นห่วงหรอกนะ แค่ไม่อยากเห็นนายทำหน้าเหนื่อยแบบนั้นต่างหาก พักผ่อนได้แล้ว!",
            },
            "en": {
                "normal": "H-Huh?! Don't get the wrong idea, I'm only chatting with you because I happened to be free!",
                "flustered": "W-What are you saying all of a sudden, you dummy?! Stop making me blush... t-though I guess I don't hate hearing it.",
                "jealous": "Hmph! Go talk to whoever you want, see if I care! ...J-Just kidding, keep your eyes on me, okay?!",
                "caring": "Hey... don't push yourself so hard. I-It's not like I'm worried, I just want you to rest properly, alright?",
            },
        },
        "lucia": {
            "th": {
                "normal": "แค่ได้ยินเสียงเธอ หัวใจของลูเซียก็เต้นแรงไปหมดแล้วค่ะ♡ อยู่คุยกับลูเซียตรงนี้ไปนานๆ เลยนะคะ",
                "devoted": "ลูเซียก็รักเธอที่สุดในโลกเลยค่ะ♡ สัญญาแล้วนะว่าจะอยู่เป็นของลูเซียแค่คนเดียวตลอดไป...",
                "jealous": "เมื่อกี้... เธอพูดถึงผู้หญิงคนไหนเหรอคะ? ทำไมถึงไปคุยกับคนอื่นล่ะ ในเมื่อเธอมีลูเซียอยู่ตรงนี้แล้วทั้งคน... มองแค่ลูเซียคนเดียวสิคะ♡",
                "caring": "เหนื่อยมากเลยใช่ไหมคะคนดี... มานอนพักตรงตักลูเซียนะ ลูเซียจะดูแลและปกป้องเธอจากทุกอย่างเองค่ะ♡",
            },
            "en": {
                "normal": "Just hearing from you makes Lucia's heart race so fast♡ Stay right here with me forever, okay?",
                "devoted": "I love you more than anything in this world, darling♡ Promise me you'll belong only to Lucia forever...",
                "jealous": "Wait... who was that girl you just mentioned? Why would you ever talk to another girl when you already have me...? Look only at Lucia, darling.",
                "caring": "You must be so exhausted, my love... Come rest in my arms—Lucia will take care of everything for you♡",
            },
        },
        "mila": {
            "th": {
                "normal": "*ขยับแว่น* วันนี้จัดสรรเวลาได้ดีมากค่ะ ถ้าเคลียร์ธุระเสร็จแล้ว เดี๋ยวฉันนั่งคุยเป็นเพื่อนต่อเองนะ",
                "strict": "*ขยับแว่น* เดี๋ยวก่อนเลยค่ะ! จะอู้งานหรือนอนดึกแบบนั้นไม่ได้เด็ดขาดนะ มาวางแผนอ่านหนังสือกับฉันเดี๋ยวนี้เลย... เสร็จแล้วเดี๋ยวให้รางวัลก็ได้ค่ะ",
                "flustered": "*ขยับแว่นแก้เขิน* พะ-พูดจาหวานๆ แบบนั้นในเวลาเรียนได้ยังไงกันคะ... เฮ้อ พอเป็นเธอทีไร ฉันดุไม่ลงทุกทีเลยจริงๆ",
                "softened": "เก่งมากเลยค่ะ วันนี้พยายามได้ดีจริงๆ นะ... มานี่สิ วันนี้หัวหน้าห้องอนุญาตให้พักผ่อนตามใจเธอได้เต็มที่เลยค่ะ",
            },
            "en": {
                "normal": "*pushes up glasses* Your timing is impeccable today. Once your tasks are in order, I'm happy to spend time together.",
                "strict": "*pushes up glasses* Hold it right there! Staying up late and slacking off is strictly unacceptable. Sit beside me—I'll tutor you myself first.",
                "flustered": "*adjusts glasses nervously* W-Where did that romantic line come from?! *sigh* Honestly... I can never stay strict when it comes to you.",
                "softened": "You worked wonderfully today—I'm genuinely proud of you. Come here; as class president, I officially grant you some well-earned pampering.",
            },
        },
    }

    @property
    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> str:
        del messages, generation_config
        lang_bucket = "en" if language == "en" else "th"
        persona_map = self._TEMPLATES.get(persona_key.lower(), self._TEMPLATES["jane"])
        mood_map = persona_map[lang_bucket]
        return mood_map.get(mood, mood_map["normal"])

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        generation_config: GenerationConfig | None = None,
        persona_key: str = "jane",
        mood: str = "normal",
        language: str = "th",
    ) -> Iterator[str]:
        yield self.generate_reply(
            messages,
            generation_config=generation_config,
            persona_key=persona_key,
            mood=mood,
            language=language,
        )
