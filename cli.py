"""Rich interactive Terminal CLI for chatting with Jane, Lucia, and Mila in Thai or English."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from waifu_bot.chatbot import WaifuChatbot  # noqa: E402
from waifu_bot.config import DEFAULT_MODEL_ID, GenerationConfig, ModelConfig  # noqa: E402
from waifu_bot.security import SecurityError  # noqa: E402


@dataclass(frozen=True)
class CommandOutcome:
    """Result of handling a CLI slash command."""

    should_exit: bool
    message: str


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Waifu AI Chatbot — Chat with Jane, Lucia, or Mila in Thai or English (PyTorch)",
    )
    parser.add_argument(
        "-c",
        "--character",
        default="",
        help="Initial character to chat with: 1/jane/เจน, 2/lucia/ลูเซีย, or 3/mila/มิล่า",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"HuggingFace CausalLM model ID (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="PyTorch execution device (default: auto)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum generated tokens per reply (default: 128)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.75,
        help="Sampling temperature (default: 0.75)",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HuggingFace Hub token (or set HF_TOKEN in .env / environment)",
    )
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Use instant offline persona simulator without downloading HuggingFace weights",
    )
    return parser


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments from argv."""
    return build_arg_parser().parse_args(argv)


def format_status_summary(bot: WaifuChatbot) -> str:
    """Format live affection and mood meters for the active Waifu."""
    persona = bot.active_persona
    state = bot.get_emotional_state(persona.key)
    return (
        f"{persona.avatar_emoji} {persona.name} ({persona.thai_name}) | "
        f"Mood: {state.mood.upper()} | "
        f"❤️ Affection: {state.affection}/100 | "
        f"😳 Blush: {state.blush}/100 | "
        f"💢 Jealousy: {state.jealousy}/100 | "
        f"👓 Discipline: {state.discipline}/100"
    )


def handle_slash_command(bot: WaifuChatbot, raw_input: str) -> CommandOutcome:
    """Process slash commands (/switch, /status, /reset, /help, /quit)."""
    parts = raw_input.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/quit", "/exit", "/q"}:
        return CommandOutcome(should_exit=True, message="ไว้เจอกันใหม่นะ / See you next time!")

    if cmd == "/help":
        help_text = (
            "Available commands:\n"
            "  /switch <1|2|3|jane|lucia|mila>  สลับแฟนสาวที่ต้องการคุยด้วย (Switch Waifu)\n"
            "  /status                          ดูระดับความรักและอารมณ์ปัจจุบัน (View mood & meters)\n"
            "  /reset                           ล้างประวัติแชทของคนปัจจุบัน (Reset current chat)\n"
            "  /help                            แสดงคำสั่งทั้งหมด (Show commands)\n"
            "  /quit                            ออกจากโปรแกรม (Exit)"
        )
        return CommandOutcome(should_exit=False, message=help_text)

    if cmd == "/status":
        return CommandOutcome(should_exit=False, message=format_status_summary(bot))

    if cmd == "/reset":
        persona = bot.active_persona
        bot.reset_conversation(persona.key)
        return CommandOutcome(
            should_exit=False,
            message=f"รีเซ็ตบทสนทนาและค่าอารมณ์ของ {persona.name} ({persona.thai_name}) เรียบร้อยแล้ว",
        )

    if cmd == "/switch":
        if not arg:
            options = ", ".join(
                f"{idx}={p.name} ({p.thai_name})"
                for idx, p in enumerate(bot.list_personas(), start=1)
            )
            return CommandOutcome(
                should_exit=False,
                message=f"ระบุชื่อหรือหมายเลขที่ต้องการสลับ เช่น `/switch 2` ({options})",
            )
        try:
            switched = bot.select_waifu(arg)
        except KeyError as exc:
            return CommandOutcome(should_exit=False, message=str(exc))
        return CommandOutcome(
            should_exit=False,
            message=(
                f"สลับมาคุยกับ {switched.avatar_emoji} {switched.name} ({switched.thai_name})\n"
                f"{switched.greeting_th}\n({switched.greeting_en})"
            ),
        )

    return CommandOutcome(
        should_exit=False,
        message=f"ไม่รู้จักคำสั่ง '{cmd}' พิมพ์ /help เพื่อดูคำสั่งทั้งหมด",
    )


def render_character_table(console: Console, bot: WaifuChatbot) -> None:
    """Display the 3 selectable Waifu personas in a Rich table."""
    table = Table(title="💕 Choose Your Anime Girlfriend (Waifu) 💕", show_lines=True)
    table.add_column("#", justify="center", style="bold cyan", width=3)
    table.add_column("Character", style="bold magenta", width=18)
    table.add_column("Style / บุคลิก", width=44)
    table.add_column("Anime Inspirations", style="dim", width=34)

    for idx, persona in enumerate(bot.list_personas(), start=1):
        table.add_row(
            str(idx),
            f"{persona.avatar_emoji} {persona.name} ({persona.thai_name})",
            f"{persona.tagline_th}\n[italic]{persona.tagline_en}[/italic]",
            ", ".join(persona.inspirations),
        )
    console.print(table)


def run_interactive_cli(argv: Sequence[str] | None = None) -> int:
    """Launch the interactive terminal chat loop."""
    args = parse_cli_args(argv)
    console = Console()

    config = ModelConfig(
        model_id=args.model,
        device_preference=args.device,
        hf_token=args.hf_token,
        generation=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        ),
    )
    mode_label = (
        "Offline Persona Simulator"
        if args.offline_demo
        else f"PyTorch ({config.torch_device}) · {config.model_id}"
    )

    bot = WaifuChatbot(
        config=config,
        default_waifu="jane",
        offline_demo=args.offline_demo,
    )

    console.print(
        Panel.fit(
            f"[bold pink1]Waifu AI Chatbot (Thai / English)[/bold pink1]\n"
            f"[dim]Engine: {mode_label} | พิมพ์ /help เพื่อดูคำสั่งพิเศษ[/dim]",
            border_style="magenta",
        )
    )
    render_character_table(console, bot)

    initial_choice = args.character.strip()
    if not initial_choice:
        try:
            initial_choice = console.input(
                "\n[bold cyan]เลือกคนที่อยากคุยด้วย (1=Jane, 2=Lucia, 3=Mila) [ค่าเริ่มต้น 1]: [/bold cyan]"
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nออกจากโปรแกรมเรียบร้อยแล้ว")
            return 0

    if initial_choice:
        try:
            bot.select_waifu(initial_choice)
        except KeyError as exc:
            console.print(f"[yellow]{exc} -> ใช้ค่าเริ่มต้น Jane แทน[/yellow]")

    active = bot.active_persona
    if not bot.is_model_loaded:
        with console.status(
            f"[cyan]🔄 กำลังเตรียมโมเดล {config.model_id} ({config.torch_dtype}) เข้าสู่ RAM "
            f"(ครั้งแรกอาจใช้เวลาดาวน์โหลดสักครู่)...[/cyan]"
        ):
            bot.preload_model()

    console.print(
        Panel(
            f"[bold]{active.avatar_emoji} {active.name} ({active.thai_name})[/bold]\n"
            f"{active.greeting_th}\n[dim]{active.greeting_en}[/dim]",
            title="Greeting",
            border_style="bright_magenta",
        )
    )

    while True:
        active = bot.active_persona
        try:
            user_input = console.input(
                f"\n[bold green]You -> {active.name}[/bold green]: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nไว้เจอกันใหม่นะ! / Goodbye!")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            outcome = handle_slash_command(bot, user_input)
            console.print(Panel(outcome.message, border_style="cyan"))
            if outcome.should_exit:
                break
            continue

        try:
            token_stream = bot.stream_ask(user_input)
        except SecurityError as exc:
            console.print(Panel(f"[yellow]⚠️ Security Guard: {exc}[/yellow]", border_style="yellow"))
            continue

        state = bot.get_emotional_state(active.key)
        subtitle = (
            f"mood={state.mood} | ❤️{state.affection} | 😳{state.blush} | "
            f"💢{state.jealousy} | 👓{state.discipline}"
        )
        title = f"{active.avatar_emoji} {active.name} ({active.thai_name})"
        collected: list[str] = []
        with Live(
            Panel("...", title=title, subtitle=subtitle, border_style="magenta"),
            console=console,
            refresh_per_second=12,
        ) as live:
            for chunk in token_stream:
                collected.append(chunk)
                live.update(
                    Panel(
                        "".join(collected).strip() or "...",
                        title=title,
                        subtitle=subtitle,
                        border_style="magenta",
                    )
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(run_interactive_cli())
