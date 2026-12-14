"""Unit tests for Jane, Lucia, and Mila personas and PersonaRegistry."""

import pytest

from waifu_bot.personas import (
    ALL_PERSONAS,
    JANE_PERSONA,
    LUCIA_PERSONA,
    MILA_PERSONA,
    PersonaRegistry,
    WaifuStyle,
)


def test_three_waifu_archetypes_present() -> None:
    assert len(ALL_PERSONAS) == 3
    assert JANE_PERSONA.style == WaifuStyle.TSUNDERE
    assert LUCIA_PERSONA.style == WaifuStyle.YANDERE
    assert MILA_PERSONA.style == WaifuStyle.MEGANE_CLASS_PRESIDENT


def test_anime_inspirations_recorded() -> None:
    assert any("Karane" in ref for ref in JANE_PERSONA.inspirations)
    assert any("Serika" in ref for ref in JANE_PERSONA.inspirations)
    assert any("Daiwa Scarlet" in ref for ref in JANE_PERSONA.inspirations)
    assert any("Still In Love" in ref for ref in LUCIA_PERSONA.inspirations)
    assert any("Toga" in ref for ref in LUCIA_PERSONA.inspirations)
    assert any("Air Groove" in ref for ref in MILA_PERSONA.inspirations)
    assert any("Misaki" in ref for ref in MILA_PERSONA.inspirations)


def test_bilingual_greetings_and_dynamic_system_prompt() -> None:
    assert "เจน" in JANE_PERSONA.get_greeting("th") or "ไม่ได้" in JANE_PERSONA.get_greeting("th")
    assert "idea" in JANE_PERSONA.get_greeting("en")

    jealous_prompt = LUCIA_PERSONA.build_system_prompt(
        mood="jealous",
        language_directive="Respond strictly in Thai.",
    )
    assert "JEALOUSY ALERT" in jealous_prompt
    assert "Respond strictly in Thai." in jealous_prompt


def test_registry_lookup_by_key_thai_name_and_number() -> None:
    registry = PersonaRegistry()
    assert len(registry.list_all()) == 3
    assert registry.keys() == ["jane", "lucia", "mila"]

    assert registry.get("1") == JANE_PERSONA
    assert registry.get("Jane") == JANE_PERSONA
    assert registry.get("เจน") == JANE_PERSONA

    assert registry.get("2") == LUCIA_PERSONA
    assert registry.get("ลูเซีย") == LUCIA_PERSONA

    assert registry.get("3") == MILA_PERSONA
    assert registry.get("มิล่า") == MILA_PERSONA

    with pytest.raises(KeyError, match="Unknown character"):
        registry.get("kurumi")
