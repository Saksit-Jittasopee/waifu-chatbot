"""Streamlit Web UI for chatting with Jane, Lucia, and Mila in Thai or English."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from waifu_bot.chatbot import WaifuChatbot  # noqa: E402
from waifu_bot.config import (  # noqa: E402
    DEFAULT_MODEL_ID,
    RECOMMENDED_MODELS,
    GenerationConfig,
    ModelConfig,
)
from waifu_bot.personas import WaifuPersona  # noqa: E402
from waifu_bot.security import SecurityError  # noqa: E402

MOOD_BADGES: Dict[str, str] = {
    "normal": "✨ Normal (ปกติ)",
    "flustered": "😳 Flustered (เขินหน้าแดง)",
    "jealous": "💢 Jealous (หึงหวง!)",
    "devoted": "🖤 Devoted (คลั่งรักสุดหัวใจ)",
    "strict": "👓 Strict (โหมดหัวหน้าห้องดุ!)",
    "softened": "💕 Softened (ใจอ่อนให้เธอ)",
    "caring": "🌸 Caring (เป็นห่วง/ปลอบโยน)",
}


def format_mood_badge(mood: str) -> str:
    """Return a human-friendly bilingual mood badge string."""
    return MOOD_BADGES.get(mood, f"✨ {mood.title()}")


def get_or_create_chatbot(
    model_id: str,
    offline_demo: bool,
    temperature: float,
    max_new_tokens: int,
    hf_auth: str | None = None,
) -> WaifuChatbot:
    """Initialize or retrieve the session-cached WaifuChatbot instance."""
    auth_digest = (
        hashlib.sha256(hf_auth.encode("utf-8")).hexdigest()[:12] if hf_auth else "none"
    )
    cache_key = f"{model_id}|offline={offline_demo}|auth={auth_digest}"
    if st.session_state.get("bot_cache_key") != cache_key or "chatbot" not in st.session_state:
        cfg = ModelConfig(
            model_id=model_id,
            device_preference="auto",
            hf_token=hf_auth,
            generation=GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            ),
        )
        st.session_state["chatbot"] = WaifuChatbot(
            config=cfg,
            default_waifu=st.session_state.get("selected_waifu_key", "jane"),
            offline_demo=offline_demo,
        )
        st.session_state["bot_cache_key"] = cache_key

    bot: WaifuChatbot = st.session_state["chatbot"]
    bot.config.generation.temperature = temperature
    bot.config.generation.max_new_tokens = max_new_tokens
    return bot


def render_sidebar(
    personas: list[WaifuPersona],
) -> tuple[str, str, bool, float, int, str | None, bool]:
    """Render character picker, model controls, and reset action in the sidebar."""
    with st.sidebar:
        st.title("💕 Waifu Selector")
        st.caption("เลือกแฟนสาวอนิเมะที่อยากคุยด้วย (พิมพ์ได้ทั้งไทยและอังกฤษ)")

        options = [p.key for p in personas]
        labels = {
            p.key: f"{p.avatar_emoji} {p.name} ({p.thai_name})"
            for p in personas
        }
        selected_key = st.radio(
            "Choose Character:",
            options=options,
            format_func=lambda k: labels[k],
            key="selected_waifu_key",
        )

        st.divider()
        st.subheader("⚙️ PyTorch & Model Settings")
        offline_demo = st.toggle(
            "⚡ Offline Instant Preview Mode",
            value=False,
            help="เปิดโหมดนี้เพื่อทดสอบระบบคาแรกเตอร์และอารมณ์ทันทีโดยไม่ต้องโหลดโมเดล HuggingFace",
        )
        model_options = [*RECOMMENDED_MODELS, "Custom..."]
        default_idx = (
            model_options.index(DEFAULT_MODEL_ID)
            if DEFAULT_MODEL_ID in model_options
            else 0
        )
        preset_choice = st.selectbox(
            "HuggingFace Model",
            options=model_options,
            index=default_idx,
            disabled=offline_demo,
            help="Qwen2.5-0.5B-Instruct is auto-selected on low-RAM CPUs (<12 GB) for fast swap-free replies",
        )
        if preset_choice == "Custom...":
            model_id = st.text_input("Custom HuggingFace Model ID", value=DEFAULT_MODEL_ID)
        else:
            model_id = preset_choice

        temperature = st.slider("Temperature", min_value=0.1, max_value=1.5, value=0.75, step=0.05)
        max_tokens = st.slider("Max New Tokens", min_value=64, max_value=512, value=128, step=16)
        raw_hf_input = st.text_input(
            "🔑 Optional HF_TOKEN",
            type="password",
            disabled=offline_demo,
            help="Optional HuggingFace read token (or set HF_TOKEN in .env) for higher Hub rate limits",
        )
        hf_auth = raw_hf_input.strip() or None

        reset_clicked = st.button("🔄 Reset Current Waifu Chat", use_container_width=True)

    return selected_key, model_id, offline_demo, temperature, max_tokens, hf_auth, reset_clicked


def main() -> None:
    st.set_page_config(
        page_title="Waifu AI Chatbot (Thai / English)",
        page_icon="💕",
        layout="wide",
    )

    # Bootstrap temporary persona list before session bot is created
    if "selected_waifu_key" not in st.session_state:
        st.session_state["selected_waifu_key"] = "jane"

    temp_bot = st.session_state.get("chatbot") or WaifuChatbot(offline_demo=True)
    personas = temp_bot.list_personas()

    (
        selected_key,
        model_id,
        offline_demo,
        temperature,
        max_tokens,
        hf_auth,
        reset_clicked,
    ) = render_sidebar(personas)
    bot = get_or_create_chatbot(
        model_id=model_id,
        offline_demo=offline_demo,
        temperature=temperature,
        max_new_tokens=max_tokens,
        hf_auth=hf_auth,
    )
    active = bot.select_waifu(selected_key)

    if reset_clicked:
        bot.reset_conversation(active.key)
        st.toast(f"รีเซ็ตบทสนทนาของ {active.name} ({active.thai_name}) แล้ว!")

    state = bot.get_emotional_state(active.key)

    # Header & Live Character Card
    col_info, col_meters = st.columns([3, 2])
    with col_info:
        st.markdown(f"## {active.avatar_emoji} {active.name} ({active.thai_name})")
        st.markdown(f"**{active.tagline_th}**  \n*{active.tagline_en}*")
        st.caption(f"🎬 Inspirations: {', '.join(active.inspirations)}")
        st.info(f"**Current Mood:** {format_mood_badge(state.mood)}")

    with col_meters:
        st.markdown("#### 📊 Live Emotional Meters (PyTorch)")
        st.progress(state.affection / 100.0, text=f"❤️ Affection: {state.affection}/100")
        st.progress(state.blush / 100.0, text=f"😳 Blush / Shyness: {state.blush}/100")
        st.progress(state.jealousy / 100.0, text=f"💢 Jealousy: {state.jealousy}/100")
        st.progress(state.discipline / 100.0, text=f"👓 Discipline: {state.discipline}/100")

    st.divider()

    # Quick Starter Prompts (Thai & English)
    st.caption("💡 ลองกดประโยคตัวอย่างเพื่อเริ่มคุย (หรือพิมพ์ถามด้านล่างได้ทั้งไทยและอังกฤษ):")
    queued_prompt: str | None = None
    all_starters = [*active.starter_prompts_th[:2], *active.starter_prompts_en[:2]]
    starter_cols = st.columns(len(all_starters))
    for idx, sample_text in enumerate(all_starters):
        if starter_cols[idx].button(sample_text, key=f"starter_{active.key}_{idx}", use_container_width=True):
            queued_prompt = sample_text

    # Render Greeting + Chat History
    with st.chat_message("assistant", avatar=active.avatar_emoji):
        st.markdown(f"{active.greeting_th}\n\n*{active.greeting_en}*")

    for msg in bot.get_history(active.key):
        avatar = "🧑" if msg.role == "user" else active.avatar_emoji
        with st.chat_message(msg.role, avatar=avatar):
            st.markdown(msg.content)

    typed_prompt = st.chat_input(
        f"พิมพ์คุยกับ {active.name} ({active.thai_name}) ได้ทั้งภาษาไทยและ English..."
    )
    final_prompt = queued_prompt or typed_prompt

    if final_prompt:
        try:
            if not bot.is_model_loaded:
                with st.spinner(
                    f"🔄 กำลังโหลดโมเดล {model_id} เข้าสู่ RAM (ครั้งแรกอาจใช้เวลาดาวน์โหลดสักครู่)..."
                ):
                    bot.preload_model()
            token_stream = bot.stream_ask(final_prompt)
        except SecurityError as exc:
            st.warning(f"⚠️ Security Guard: {exc}")
        else:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(final_prompt)
            with st.chat_message("assistant", avatar=active.avatar_emoji):
                st.write_stream(token_stream)
            st.rerun()


if __name__ == "__main__":
    main()
