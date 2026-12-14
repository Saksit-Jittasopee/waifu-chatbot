"""Unit tests for Terminal CLI commands, Streamlit helpers, and Jupyter Notebook validity."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli import format_status_summary, handle_slash_command, parse_cli_args  # noqa: E402
from streamlit_app import format_mood_badge  # noqa: E402
from waifu_bot.chatbot import WaifuChatbot  # noqa: E402


def test_cli_argument_parsing_defaults_and_flags() -> None:
    default_args = parse_cli_args([])
    assert default_args.device == "auto"
    assert not default_args.offline_demo

    custom_args = parse_cli_args(
        ["--character", "lucia", "--device", "cpu", "--max-new-tokens", "128", "--offline-demo"]
    )
    assert custom_args.character == "lucia"
    assert custom_args.device == "cpu"
    assert custom_args.max_new_tokens == 128
    assert custom_args.offline_demo is True


def test_cli_slash_commands_switch_status_reset_and_quit() -> None:
    bot = WaifuChatbot(default_waifu="jane", offline_demo=True)

    sw_res = handle_slash_command(bot, "/switch 2")
    assert not sw_res.should_exit
    assert bot.active_persona.key == "lucia"
    assert "Lucia" in sw_res.message

    bot.ask("วันนี้แวะคุยกับเพื่อนผู้หญิงมาด้วย")
    status_text = format_status_summary(bot)
    assert "JEALOUS" in status_text

    status_cmd = handle_slash_command(bot, "/status")
    assert "Lucia" in status_cmd.message

    reset_cmd = handle_slash_command(bot, "/reset")
    assert "รีเซ็ต" in reset_cmd.message
    assert len(bot.get_history("lucia")) == 0

    help_cmd = handle_slash_command(bot, "/help")
    assert "/switch" in help_cmd.message

    quit_cmd = handle_slash_command(bot, "/quit")
    assert quit_cmd.should_exit is True


def test_streamlit_mood_badge_helper() -> None:
    assert "หึงหวง" in format_mood_badge("jealous")
    assert "เขิน" in format_mood_badge("flustered")
    assert "หัวหน้าห้อง" in format_mood_badge("strict")


def test_demo_jupyter_notebook_is_valid_nbformat() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "waifu_chatbot_demo.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 8
    joined_source = "\n".join(cell.source for cell in nb.cells)
    assert "WaifuChatbot" in joined_source
    assert "Jane" in joined_source and "Lucia" in joined_source and "Mila" in joined_source
