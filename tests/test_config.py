"""Unit tests for PyTorch device/dtype resolution and model configuration."""

import pytest
import torch

from waifu_bot.config import (
    DEFAULT_MODEL_ID,
    RECOMMENDED_MODELS,
    GenerationConfig,
    ModelConfig,
    resolve_torch_device,
    resolve_torch_dtype,
)


def test_default_model_is_qwen_instruct() -> None:
    cfg = ModelConfig()
    assert cfg.model_id == DEFAULT_MODEL_ID
    assert DEFAULT_MODEL_ID in RECOMMENDED_MODELS


def test_cpu_device_and_dtype_fallback() -> None:
    device = resolve_torch_device("cpu")
    assert device == torch.device("cpu")
    assert resolve_torch_dtype(device, "auto") == torch.float32
    # FP16 requested on CPU should safely fall back to FP32
    assert resolve_torch_dtype(device, "float16") == torch.float32


def test_unavailable_cuda_falls_back_to_cpu() -> None:
    if not torch.cuda.is_available():
        assert resolve_torch_device("cuda") == torch.device("cpu")


def test_generation_config_validation() -> None:
    valid = GenerationConfig(max_new_tokens=180, temperature=0.8, top_p=0.92)
    valid.validate()

    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=0).validate()

    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=3.5).validate()

    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0.0).validate()

    with pytest.raises(ValueError, match="repetition_penalty"):
        GenerationConfig(repetition_penalty=0.8).validate()
