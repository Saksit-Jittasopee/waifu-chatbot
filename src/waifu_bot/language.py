"""Thai and English language detection and response language guardrails."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageAnalysis:
    """Detected language breakdown for a user utterance."""

    code: str  # "th", "en", or "mixed"
    thai_chars: int
    latin_chars: int

    @property
    def primary_language(self) -> str:
        """Return 'th' or 'en' as the dominant response language."""
        if self.code == "en":
            return "en"
        return "th"


class LanguageDetector:
    """Lightweight Unicode script detector for Thai and English dialogue."""

    THAI_START = 0x0E00
    THAI_END = 0x0E7F

    def analyze(self, text: str) -> LanguageAnalysis:
        """Count Thai vs Latin characters and classify the input language."""
        thai_count = 0
        latin_count = 0
        for ch in text:
            codepoint = ord(ch)
            if self.THAI_START <= codepoint <= self.THAI_END:
                thai_count += 1
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                latin_count += 1

        if thai_count == 0 and latin_count == 0:
            return LanguageAnalysis(code="th", thai_chars=0, latin_chars=0)
        if thai_count > 0 and latin_count == 0:
            return LanguageAnalysis(code="th", thai_chars=thai_count, latin_chars=0)
        if latin_count > 0 and thai_count == 0:
            return LanguageAnalysis(code="en", thai_chars=0, latin_chars=latin_count)

        total = thai_count + latin_count
        thai_ratio = thai_count / total
        if thai_ratio >= 0.75:
            return LanguageAnalysis(code="th", thai_chars=thai_count, latin_chars=latin_count)
        if thai_ratio <= 0.2:
            return LanguageAnalysis(code="en", thai_chars=thai_count, latin_chars=latin_count)
        return LanguageAnalysis(code="mixed", thai_chars=thai_count, latin_chars=latin_count)

    def detect(self, text: str) -> str:
        """Return 'th', 'en', or 'mixed'."""
        return self.analyze(text).code

    def build_directive(self, text: str) -> str:
        """Build an explicit instruction ensuring the LLM responds in the user's language."""
        analysis = self.analyze(text)
        if analysis.code == "en":
            return (
                "[Language Rule] The user is writing in English. "
                "Reply naturally in fluent English only. Do NOT output Chinese characters."
            )
        if analysis.code == "mixed":
            return (
                "[Language Rule] The user is writing in Thai mixed with English terms. "
                "Reply naturally in Thai (keeping natural English loanwords if fitting). "
                "Do NOT output Chinese characters."
            )
        return (
            "[Language Rule] ผู้ใช้พิมพ์เป็นภาษาไทย กรุณาตอบกลับเป็นภาษาไทยที่เป็นธรรมชาติตามบุคลิกตัวละครเท่านั้น "
            "ห้ามพิมพ์ภาษาจีนปนเด็ดขาด"
        )
