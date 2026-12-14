"""Per-character conversation history manager with sliding context window."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from waifu_bot.security import PathSecurityError, validate_session_file_path


@dataclass
class ChatMessage:
    """Single conversational turn stored in memory."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def to_hf_dict(self) -> Dict[str, str]:
        """Convert to HuggingFace chat template dictionary format."""
        return {"role": self.role, "content": self.content}


class ConversationMemory:
    """Stores isolated multi-turn chat histories for each Waifu character."""

    def __init__(self, max_turns: int = 8) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")
        self.max_turns = max_turns
        self._histories: Dict[str, List[ChatMessage]] = {}

    def add_message(self, waifu_key: str, role: str, content: str) -> ChatMessage:
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported chat role: {role}")
        key = waifu_key.lower()
        msg = ChatMessage(role=role, content=content.strip())
        self._histories.setdefault(key, []).append(msg)
        return msg

    def add_turn(self, waifu_key: str, user_text: str, assistant_text: str) -> None:
        """Append a completed user + assistant Q&A exchange."""
        self.add_message(waifu_key, "user", user_text)
        self.add_message(waifu_key, "assistant", assistant_text)

    def get_messages(self, waifu_key: str) -> List[ChatMessage]:
        """Return full conversation history for a character."""
        return list(self._histories.get(waifu_key.lower(), []))

    def get_recent_hf_messages(self, waifu_key: str) -> List[Dict[str, str]]:
        """Return at most `max_turns` recent user/assistant exchanges for LLM prompting."""
        history = self._histories.get(waifu_key.lower(), [])
        window = history[-(self.max_turns * 2) :]
        return [m.to_hf_dict() for m in window]

    def clear(self, waifu_key: str | None = None) -> None:
        """Reset conversation history for one character or all characters."""
        if waifu_key is None:
            self._histories.clear()
        else:
            self._histories.pop(waifu_key.lower(), None)

    def save_json(
        self,
        path: str | Path,
        *,
        base_dir: str | Path | None = None,
    ) -> None:
        """Persist all characters' conversation histories safely to a UTF-8 JSON file."""
        target = validate_session_file_path(path, base_dir=base_dir, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            key: [asdict(msg) for msg in messages]
            for key, messages in self._histories.items()
        }
        target.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_json(
        self,
        path: str | Path,
        *,
        base_dir: str | Path | None = None,
        max_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        """Validate and load conversation histories from a JSON file."""
        target = validate_session_file_path(
            path,
            base_dir=base_dir,
            must_exist=True,
            max_bytes=max_bytes,
        )
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise PathSecurityError("Invalid session JSON structure: top-level object must be a dict.")

        loaded: Dict[str, List[ChatMessage]] = {}
        for key, items in raw.items():
            if not isinstance(key, str) or not isinstance(items, list):
                raise PathSecurityError("Invalid session JSON entry format.")
            parsed_msgs: List[ChatMessage] = []
            for item in items:
                if not isinstance(item, dict):
                    raise PathSecurityError("Each message entry in session JSON must be an object.")
                role = item.get("role")
                content = item.get("content")
                timestamp = item.get("timestamp", "")
                if role not in ("user", "assistant") or not isinstance(content, str):
                    raise PathSecurityError("Invalid message role or content in session JSON.")
                parsed_msgs.append(
                    ChatMessage(role=role, content=content, timestamp=str(timestamp))
                )
            loaded[key.lower()] = parsed_msgs
        self._histories = loaded
