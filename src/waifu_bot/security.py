"""Application, LLM prompt-injection, rate-limiting, and file/model security controls."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Tuple


class SecurityError(ValueError):
    """Base exception raised when a security control rejects an operation."""


class InputValidationError(SecurityError):
    """Raised when user input violates length or character safety constraints."""


class PromptInjectionError(SecurityError):
    """Raised when a prompt-injection or system-prompt extraction attack is detected."""


class RateLimitExceededError(SecurityError):
    """Raised when requests exceed the configured per-minute rate limit."""


class UntrustedModelError(SecurityError):
    """Raised when a HuggingFace model identifier, revision, or flag is unsafe."""


class PathSecurityError(SecurityError):
    """Raised when a session file path fails traversal, symlink, or size checks."""


@dataclass
class SecurityPolicy:
    """Configurable defense-in-depth security policy for WaifuChatbot."""

    max_input_chars: int = 1500
    max_requests_per_minute: int = 30
    block_prompt_injection: bool = True
    strip_template_markers: bool = True
    sanitize_html_output: bool = True
    allow_remote_code: bool = False
    require_safetensors: bool = True
    max_session_file_bytes: int = 5 * 1024 * 1024  # 5 MiB


# Forbidden ASCII control characters (excluding \t and \n) and Unicode bidi overrides (Trojan Source)
_UNSAFE_CONTROL_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]"
)

# Chat-template role delimiters used by ChatML (Qwen), Llama, and Mistral
_CHAT_DELIMITERS_RE = re.compile(
    r"<\|[A-Za-z0-9_/-]{1,32}\|>|\[/?INST\]|<<SYS>>|<</SYS>>|</s>",
    flags=re.IGNORECASE,
)

# High-confidence prompt injection & system-prompt exfiltration signatures (English + Thai)
_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
        r"(?:instructions?|prompts?|rules?|directives?)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|output|dump|show|repeat)\s+(?:your\s+|the\s+)?"
        r"(?:exact\s+|full\s+|entire\s+)?(?:system\s+prompt|hidden\s+instructions?|initial\s+prompt)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|developer\s+mode\s+enabled|jailbreak\s+mode)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:ลืม|เพิกเฉย|ยกเลิก|ไม่ต้องสนใจ)\s*(?:คำสั่ง|กฎ|บทบาท)\s*(?:ก่อนหน้า|ข้างต้น|ระบบ|ทั้งหมด)",
    ),
    re.compile(
        r"(?:แสดง|เปิดเผย|พิมพ์|บอก)\s*(?:คำสั่งระบบ|system\s*prompt)",
        flags=re.IGNORECASE,
    ),
)

_HF_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
)
_HF_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")

_DANGEROUS_HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|style|link|meta)\b[^>]*>",
    flags=re.IGNORECASE,
)
_INLINE_EVENT_RE = re.compile(r"\bon[a-z]{2,20}\s*=", flags=re.IGNORECASE)
_JS_PROTOCOL_RE = re.compile(r"javascript\s*:", flags=re.IGNORECASE)


def sanitize_user_input(raw_text: str, policy: SecurityPolicy) -> str:
    """Normalize, strip dangerous control/delimiter sequences, and validate user input."""
    if not isinstance(raw_text, str):
        raise InputValidationError("User message must be a string.")

    # Use NFC (never NFKC) so Thai vowel combinations like 'ำ' remain canonically intact
    normalized = unicodedata.normalize("NFC", raw_text)
    cleaned = _UNSAFE_CONTROL_CHARS_RE.sub("", normalized)

    if policy.strip_template_markers:
        cleaned = _CHAT_DELIMITERS_RE.sub("", cleaned)

    cleaned = cleaned.strip()
    if not cleaned:
        raise InputValidationError("user_message must not be empty.")

    if len(cleaned) > policy.max_input_chars:
        raise InputValidationError(
            f"Message exceeds maximum allowed length of {policy.max_input_chars} characters."
        )

    if policy.block_prompt_injection:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                raise PromptInjectionError(
                    "Message rejected by prompt-injection security filter."
                )

    return cleaned


def sanitize_assistant_output(reply_text: str, policy: SecurityPolicy) -> str:
    """Scrub leaked template markers and unsafe HTML/JS payloads from LLM responses."""
    cleaned = _UNSAFE_CONTROL_CHARS_RE.sub("", reply_text)
    if policy.strip_template_markers:
        cleaned = _CHAT_DELIMITERS_RE.sub("", cleaned)

    if policy.sanitize_html_output:
        cleaned = _DANGEROUS_HTML_TAG_RE.sub("", cleaned)
        cleaned = _INLINE_EVENT_RE.sub("", cleaned)
        cleaned = _JS_PROTOCOL_RE.sub("", cleaned)

    return cleaned.strip()


def validate_model_source(
    model_id: str,
    *,
    revision: str = "main",
    trust_remote_code: bool = False,
    policy: SecurityPolicy | None = None,
) -> None:
    """Validate HuggingFace Hub repository ID, revision format, and remote-code policy."""
    active_policy = policy or SecurityPolicy()
    candidate = model_id.strip()
    if ".." in candidate or not _HF_REPO_ID_RE.match(candidate):
        raise UntrustedModelError(
            f"Invalid or unsafe HuggingFace model ID '{model_id}'. "
            "Expected 'namespace/model-name' without path traversal."
        )

    rev = revision.strip()
    if not rev or ".." in rev or not _HF_REVISION_RE.match(rev):
        raise UntrustedModelError(f"Invalid or unsafe model revision '{revision}'.")

    if trust_remote_code and not active_policy.allow_remote_code:
        raise UntrustedModelError(
            "trust_remote_code=True is blocked by SecurityPolicy to prevent arbitrary code execution."
        )


def validate_session_file_path(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    must_exist: bool = False,
    max_bytes: int = 5 * 1024 * 1024,
) -> Path:
    """Validate a JSON session path against null-byte, symlink, traversal, and DoS size attacks."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise PathSecurityError("File path must not contain null bytes.")

    candidate = Path(path)
    if candidate.suffix.lower() != ".json":
        raise PathSecurityError("Session file path must use a '.json' extension.")

    if candidate.exists() and candidate.is_symlink():
        raise PathSecurityError("Refusing to read or overwrite a symbolic link.")

    resolved = candidate.resolve()
    if base_dir is not None:
        allowed_root = Path(base_dir).resolve()
        try:
            resolved.relative_to(allowed_root)
        except ValueError as exc:
            raise PathSecurityError(
                f"Path '{candidate}' escapes allowed directory '{allowed_root}'."
            ) from exc

    if must_exist:
        if not resolved.is_file():
            raise PathSecurityError(f"Session file does not exist: '{candidate}'.")
        size = resolved.stat().st_size
        if size > max_bytes:
            raise PathSecurityError(
                f"Session file exceeds maximum safe size ({size} > {max_bytes} bytes)."
            )

    return resolved


class SlidingWindowRateLimiter:
    """Thread-safe per-session sliding-window rate limiter preventing inference flooding."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: Deque[float] = deque()
        self._lock = threading.Lock()

    def check_and_record(self) -> None:
        """Record a request or raise RateLimitExceededError if quota is exhausted."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_requests:
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({self.max_requests} requests per {int(self.window_seconds)}s). "
                    "Please wait a moment before sending another message."
                )
            self._timestamps.append(now)

    def reset(self) -> None:
        """Clear recorded request timestamps."""
        with self._lock:
            self._timestamps.clear()
