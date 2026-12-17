"""Unit tests for PyTorch device/dtype resolution, HF Hub warning filters, and model configuration."""

import logging
import os
import warnings

import pytest
import torch

from waifu_bot.config import (
    DEFAULT_MODEL_ID,
    RECOMMENDED_MODELS,
    GenerationConfig,
    ModelConfig,
    UnauthenticatedHFHubWarningFilter,
    configure_hf_hub_warning_filter,
    detect_total_ram_gb,
    resolve_optimal_cpu_threads,
    resolve_torch_device,
    resolve_torch_dtype,
)
from waifu_bot.security import InputValidationError


def test_default_model_is_in_recommended_models() -> None:
    cfg = ModelConfig()
    assert cfg.model_id == DEFAULT_MODEL_ID
    assert DEFAULT_MODEL_ID in RECOMMENDED_MODELS
    assert detect_total_ram_gb() > 0.5
    assert resolve_optimal_cpu_threads() >= 1


def test_cpu_device_uses_memory_efficient_bfloat16() -> None:
    device = resolve_torch_device("cpu")
    assert device == torch.device("cpu")
    assert resolve_torch_dtype(device, "auto") == torch.bfloat16
    assert resolve_torch_dtype(device, "float16") == torch.bfloat16
    assert resolve_torch_dtype(device, "float32") == torch.float32


def test_unavailable_cuda_falls_back_to_cpu() -> None:
    if not torch.cuda.is_available():
        assert resolve_torch_device("cuda") == torch.device("cpu")


def test_generation_config_validation() -> None:
    valid = GenerationConfig(max_new_tokens=128, temperature=0.8, top_p=0.92)
    valid.validate()

    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=0).validate()

    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=3.5).validate()

    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0.0).validate()

    with pytest.raises(ValueError, match="repetition_penalty"):
        GenerationConfig(repetition_penalty=0.8).validate()


def test_hf_unauthenticated_and_windows_symlink_warnings_suppressed() -> None:
    assert os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"

    with warnings.catch_warnings(record=True) as caught:
        configure_hf_hub_warning_filter(suppress=True)
        warnings.warn(
            "`huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files"
        )
        assert len(caught) == 0

    log_filter = UnauthenticatedHFHubWarningFilter()
    noisy_record = logging.LogRecord(
        name="huggingface_hub.utils._http",
        level=logging.WARNING,
        pathname="__init__.py",
        lineno=1,
        msg=(
            "Warning: You are sending unauthenticated requests to the HF Hub. "
            "Please set a HF_TOKEN to enable higher rate limits and faster downloads."
        ),
        args=(),
        exc_info=None,
    )
    real_record = logging.LogRecord(
        name="huggingface_hub.utils._http",
        level=logging.WARNING,
        pathname="__init__.py",
        lineno=2,
        msg="HTTP 503 retrying request in 2s",
        args=(),
        exc_info=None,
    )
    assert log_filter.filter(noisy_record) is False
    assert log_filter.filter(real_record) is True


def test_hf_token_resolution_repr_hiding_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    empty_cfg = ModelConfig()
    assert empty_cfg.resolve_hf_token() is None

    sample_secret = "hf_" + "a" * 24
    monkeypatch.setenv("HF_TOKEN", f"  {sample_secret}  ")
    assert empty_cfg.resolve_hf_token() == sample_secret

    explicit_cfg = ModelConfig(hf_token=sample_secret)
    assert sample_secret not in repr(explicit_cfg)
    assert explicit_cfg.resolve_hf_token() == sample_secret

    bad_cfg = ModelConfig(hf_token="hf_bad\nheader")
    with pytest.raises(InputValidationError, match="HF_TOKEN"):
        bad_cfg.resolve_hf_token()
