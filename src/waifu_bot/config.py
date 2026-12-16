"""Model and text generation configuration powered by PyTorch."""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Tuple

import torch

from waifu_bot.security import InputValidationError, SecurityPolicy, validate_model_source

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover

    def load_dotenv() -> bool:
        return False

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

RECOMMENDED_MODELS: Tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "scb10x/typhoon2-qwen2.5-1.5b-instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)

_HF_UNAUTH_WARNING_SUBSTR = "unauthenticated requests to the HF Hub"

__all__ = [
    "DEFAULT_MODEL_ID",
    "RECOMMENDED_MODELS",
    "GenerationConfig",
    "ModelConfig",
    "UnauthenticatedHFHubWarningFilter",
    "configure_hf_hub_warning_filter",
    "resolve_torch_device",
    "resolve_torch_dtype",
]


class UnauthenticatedHFHubWarningFilter(logging.Filter):
    """Filter out noisy HuggingFace Hub X-HF-Warning logs when using public models without HF_TOKEN."""

    def filter(self, record: logging.LogRecord) -> bool:
        return _HF_UNAUTH_WARNING_SUBSTR not in record.getMessage()


_HF_WARNING_FILTER = UnauthenticatedHFHubWarningFilter()


def configure_hf_hub_warning_filter(*, suppress: bool = True) -> None:
    """Attach or detach the unauthenticated HF Hub warning filter across HF loggers."""
    logger_names = (
        "huggingface_hub",
        "huggingface_hub.utils._http",
        "transformers",
    )
    for name in logger_names:
        target_logger = logging.getLogger(name)
        if suppress:
            if _HF_WARNING_FILTER not in target_logger.filters:
                target_logger.addFilter(_HF_WARNING_FILTER)
            for handler in target_logger.handlers:
                if _HF_WARNING_FILTER not in handler.filters:
                    handler.addFilter(_HF_WARNING_FILTER)
        else:
            if _HF_WARNING_FILTER in target_logger.filters:
                target_logger.removeFilter(_HF_WARNING_FILTER)
            for handler in target_logger.handlers:
                if _HF_WARNING_FILTER in handler.filters:
                    handler.removeFilter(_HF_WARNING_FILTER)

    if suppress:
        warnings.filterwarnings(
            "ignore",
            message=r".*unauthenticated requests to the HF Hub.*",
        )


# Load optional local .env (e.g. HF_TOKEN) and silence unauthenticated HF Hub banner by default
load_dotenv()
configure_hf_hub_warning_filter(suppress=True)


def resolve_torch_device(preferred: str = "auto") -> torch.device:
    """Resolve the best available PyTorch device based on user preference and hardware."""
    normalized = preferred.strip().lower()
    if normalized != "auto":
        if normalized == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if normalized == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            return torch.device("cpu")
        return torch.device(normalized)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_torch_dtype(device: torch.device, preferred_dtype: str = "auto") -> torch.dtype:
    """Choose a safe and efficient PyTorch tensor dtype for the target device."""
    normalized = preferred_dtype.strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized in mapping:
        if device.type == "cpu" and mapping[normalized] == torch.float16:
            # FP16 matmul on CPU can be slow or unsupported on older instruction sets
            return torch.float32
        return mapping[normalized]

    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


@dataclass
class GenerationConfig:
    """Sampling hyperparameters for waifu dialogue generation."""

    max_new_tokens: int = 220
    temperature: float = 0.75
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.12
    do_sample: bool = True
    suppress_cjk: bool = True

    def validate(self) -> None:
        """Validate sampling parameter bounds."""
        if self.max_new_tokens < 1 or self.max_new_tokens > 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048.")
        if self.temperature < 0.0 or self.temperature > 2.5:
            raise ValueError("temperature must be between 0.0 and 2.5.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be within (0.0, 1.0].")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0.")


@dataclass
class ModelConfig:
    """Configuration for loading the PyTorch CausalLM model and tokenizer."""

    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = "main"
    device_preference: str = "auto"
    dtype_preference: str = "auto"
    max_history_turns: int = 8
    trust_remote_code: bool = False
    cpu_threads: int = 0
    hf_token: str | None = field(default=None, repr=False)
    suppress_hf_unauth_warning: bool = True
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    security: SecurityPolicy = field(default_factory=SecurityPolicy)

    @property
    def torch_device(self) -> torch.device:
        return resolve_torch_device(self.device_preference)

    @property
    def torch_dtype(self) -> torch.dtype:
        return resolve_torch_dtype(self.torch_device, self.dtype_preference)

    def resolve_hf_token(self) -> str | None:
        """Resolve an optional HuggingFace Hub token from config or environment safely."""
        raw = (
            self.hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        if raw is None:
            return None
        cleaned = raw.strip()
        if not cleaned:
            return None
        if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
            raise InputValidationError("HF_TOKEN must not contain control or newline characters.")
        return cleaned

    def apply_runtime_settings(self) -> None:
        """Validate model security constraints, HF logging rules, sampling bounds, and CPU threads."""
        load_dotenv()
        configure_hf_hub_warning_filter(suppress=self.suppress_hf_unauth_warning)
        validate_model_source(
            self.model_id,
            revision=self.model_revision,
            trust_remote_code=self.trust_remote_code,
            policy=self.security,
        )
        self.resolve_hf_token()
        self.generation.validate()
        if self.cpu_threads > 0:
            torch.set_num_threads(self.cpu_threads)
