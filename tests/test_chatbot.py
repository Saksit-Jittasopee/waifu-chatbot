"""Unit tests for PyTorch BilingualLogitsProcessor, PyTorchLLMBackend, and WaifuChatbot."""

from typing import Dict, List

import pytest
import torch

from waifu_bot import WaifuChatbot
from waifu_bot.config import ModelConfig
from waifu_bot.engine import (
    BilingualLogitsProcessor,
    PyTorchLLMBackend,
    contains_cjk,
    find_cjk_token_ids,
    strip_stray_cjk,
)


class _DummyTokenizer:
    vocab_size = 5
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    _pieces = ["<pad>", "<eos>", "สวัสดี", "hello", "你好"]

    def batch_decode(
        self, sequences: List[List[int]], skip_special_tokens: bool = False
    ) -> List[str]:
        del skip_special_tokens
        return ["".join(self._pieces[idx] for idx in seq) for seq in sequences]

    def __call__(self, texts: List[str], return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        del texts, return_tensors
        return {
            "input_ids": torch.tensor([[2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
        }

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(self._pieces[int(i)] for i in token_ids.tolist())


class _DummyPyTorchModel:
    def to(self, device: torch.device) -> "_DummyPyTorchModel":
        del device
        return self

    def eval(self) -> "_DummyPyTorchModel":
        return self

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del attention_mask
        # Check that BilingualLogitsProcessor masks token 4 ("你好")
        processors = kwargs.get("logits_processor")
        scores = torch.zeros((1, 5), dtype=torch.float32)
        if processors is not None:
            for proc in processors:  # type: ignore[attr-defined]
                scores = proc(input_ids, scores)
        assert torch.isneginf(scores[0, 4])
        new_token = torch.tensor([[2, 3]], dtype=torch.long)
        return torch.cat([input_ids, new_token], dim=-1)


def test_cjk_detection_and_logits_processor_masking() -> None:
    assert contains_cjk("สวัสดี 你好")
    assert not contains_cjk("สวัสดีครับ Jane hello!")
    assert strip_stray_cjk("มะ-ไม่ได้เขินนะ 你好!") == "มะ-ไม่ได้เขินนะ !"

    tok = _DummyTokenizer()
    blocked = find_cjk_token_ids(tok)
    assert blocked.tolist() == [4]

    proc = BilingualLogitsProcessor(blocked)
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    masked = proc(torch.tensor([[2]], dtype=torch.long), logits.clone())
    assert torch.isneginf(masked[0, 4])
    assert masked[0, 2].item() == 3.0


def test_pytorch_llm_backend_with_injected_torch_stub() -> None:
    backend = PyTorchLLMBackend(
        ModelConfig(device_preference="cpu"),
        model=_DummyPyTorchModel(),
        tokenizer=_DummyTokenizer(),
    )
    assert backend.is_loaded
    reply = backend.generate_reply([{"role": "user", "content": "สวัสดี"}])
    assert reply == "สวัสดี hello"


def test_waifu_chatbot_switching_and_bilingual_qa() -> None:
    bot = WaifuChatbot(default_waifu="jane", offline_demo=True)
    assert bot.active_persona.key == "jane"
    assert len(bot.list_personas()) == 3

    # Chat with Jane in Thai (flirt -> flustered)
    res_jane = bot.ask("เจนวันนี้น่ารักมากเลย รักนะ!")
    assert res_jane.waifu_key == "jane"
    assert res_jane.detected_language == "th"
    assert res_jane.mood == "flustered"
    assert len(bot.get_history("jane")) == 2

    # Switch to Lucia and trigger yandere jealousy in English
    bot.select_waifu("lucia")
    res_lucia = bot.ask("I went out for coffee with another girl today.")
    assert res_lucia.waifu_key == "lucia"
    assert res_lucia.detected_language == "en"
    assert res_lucia.mood == "jealous"
    assert "girl" in res_lucia.reply.lower()

    # Switch to Mila by Thai name and trigger strict class-president lecture
    bot.select_waifu("มิล่า")
    res_mila = bot.ask("วันนี้ขี้เกียจอ่านหนังสือ ขอนอนดึกเล่นเกมทั้งคืนนะ")
    assert res_mila.waifu_key == "mila"
    assert res_mila.mood == "strict"
    assert "แว่น" in res_mila.reply

    # Histories stay isolated across all 3 waifus
    assert len(bot.get_history("jane")) == 2
    assert len(bot.get_history("lucia")) == 2
    assert len(bot.get_history("mila")) == 2

    with pytest.raises(ValueError, match="must not be empty"):
        bot.ask("   ")


def test_waifu_chatbot_real_time_streaming_records_memory() -> None:
    bot = WaifuChatbot(default_waifu="jane", offline_demo=True)
    bot.preload_model()
    assert bot.is_model_loaded

    chunks = list(bot.stream_ask("เจนวันนี้น่ารักจัง!"))
    joined = "".join(chunks)
    assert len(joined) > 0
    assert bot.get_emotional_state("jane").mood == "flustered"
    assert len(bot.get_history("jane")) == 2

    with pytest.raises(ValueError, match="must not be empty"):
        bot.stream_ask("   ")
