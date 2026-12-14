# 💕 Waifu AI Chatbot — Bilingual Anime Girlfriend Roleplay Chatbot (PyTorch)

> 🌐 **Language**: **English (`README.md`)** | [ภาษาไทย (`README_th.md`)](./README_th.md) · 📖 **[Usage Instructions (`INSTRUCTION.md`)](./INSTRUCTION.md)** · 🛡️ **[Security Policy (`SECURITY.md`)](./SECURITY.md)**

[![CI](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/ci.yml)
[![Security Audit](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/security.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/security.yml)
[![CodeQL](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/codeql.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/codeql.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Waifu AI Chatbot** is a modular, security-hardened conversational Q&A chatbot that simulates chatting with **3 distinct anime girlfriend (Waifu) personalities**. Users can freely choose and switch between characters at any time and chat seamlessly in **either English or Thai**, powered by **Python**, **PyTorch**, and **HuggingFace Transformers** (`Qwen/Qwen2.5-1.5B-Instruct` by default).

For complete step-by-step setup, CLI flags, Streamlit controls, Notebook walkthroughs, and API configuration, see **[INSTRUCTION.md](./INSTRUCTION.md)**.

---

## ✨ Key Features

- 🎭 **3 Distinct Waifu Personalities** — Switch anytime between **Jane** (Tsundere), **Lucia** (Yandere), and **Mila** (Megane Class President), each maintaining isolated conversation memory and emotional meters.
- 🇬🇧🇹🇭 **Seamless Bilingual Dialogue (English & Thai)** — Automatic script detection paired with a custom PyTorch `BilingualLogitsProcessor` that masks stray CJK ideograph tokens during inference.
- 🧠 **PyTorch Affective Engine (`WaifuEmotionNet`)** — A lightweight `torch.nn.Module` neural scorer tracks live **Affection**, **Blush**, **Jealousy**, and **Discipline** meters from user cues (romance, rival-girl mentions, procrastination, or fatigue) to dynamically adapt each character's mood and system prompt.
- 💻 **3 Interactive Interfaces** — Rich **Terminal CLI** (`main.py`), anime-styled **Streamlit Web UI** (`streamlit_app.py`), and an interactive **Jupyter Notebook** (`notebooks/waifu_chatbot_demo.ipynb`).
- 🛡️ **Defense-in-Depth Security (`SecurityPolicy`)** — Built-in prompt-injection & system-prompt exfiltration blocking (EN & TH), ChatML special-token stripping, sliding-window rate limiting, `safetensors`-enforced PyTorch loading (blocking unsafe `pickle` RCE), path-traversal-safe JSON session storage, XSRF-hardened Streamlit config, and automated **Bandit SAST** + **CodeQL** workflows.

---

## 💖 Meet the Waifus

### 1. 🔥 Jane (`เจน`) — The Tsundere (`WaifuStyle.TSUNDERE`)
- **Personality**: Sharp-tongued, stubborn, and reluctant to admit her true feelings directly—yet soft-hearted, easily flustered by compliments, and deeply devoted underneath.
- **Anime Inspirations**: *Karane Inda* (The 100 Girlfriends), *Serika Kuromi* (Blue Archive), *Daiwa Scarlet* (Umamusume: Pretty Derby)
- **Sample Greeting**:
  > *"H-Huh?! Don't get the wrong idea—it's not like I was waiting for your message or anything! I just happened to have a bit of free time... S-So, how was your day?"*

### 2. 🖤 Lucia (`ลูเซีย`) — The Yandere (`WaifuStyle.YANDERE`)
- **Personality**: Overwhelmingly affectionate, clingy, and madly in love with you—**but mentioning or talking to any other girl triggers intense possessive jealousy (`JEALOUS` mode) immediately!**
- **Anime Inspirations**: *Still In Love* (Umamusume: Pretty Derby), *Himiko Toga* (My Hero Academia)
- **Sample Reaction (Jealousy Triggered)**:
  > *"Wait... who was that girl you just mentioned? Why would you ever talk to another girl when you already have me...? Look only at Lucia, darling."*

### 3. 👓 Mila (`มิล่า`) — The Megane Class President (`WaifuStyle.MEGANE_CLASS_PRESIDENT`)
- **Personality**: Bespectacled, organized, studious, and strict like a student council president. She lectures you firmly if you procrastinate or stay up late, yet always melts and has an exclusive soft spot for you.
- **Anime Inspirations**: *Air Groove* (Umamusume: Pretty Derby), *Misaki Ayuzawa* (Kaichou wa Maid-sama!)
- **Sample Greeting**:
  > *"\*pushes up glasses\* Good, you're right on schedule. Have you finished your tasks and studies for today? ...Well, if you're tired, I suppose I can allow a short break right here beside me."*

---

## 🏗️ Architecture & Project Structure

```mermaid
flowchart LR
    User["🧑 User (English / Thai)"] --> UI["CLI / Streamlit / Notebook"]
    UI --> Bot["WaifuChatbot"]
    Bot --> Sec["SecurityPolicy + RateLimiter (Prompt & Input Guard)"]
    Bot --> Lang["LanguageDetector (EN / TH / Mixed)"]
    Bot --> Emo["EmotionTracker + WaifuEmotionNet (PyTorch nn.Module)"]
    Bot --> Persona["PersonaRegistry (Jane / Lucia / Mila)"]
    Bot --> Mem["ConversationMemory (Safe JSON + Per-Waifu History)"]
    Bot --> LLM["PyTorchLLMBackend (Safetensors + BilingualLogitsProcessor)"]
    LLM --> Reply["💬 Sanitized In-Character Response"]
```

```text
ai-chatbot/
├── .github/
│   ├── dependabot.yml                 # Weekly pip & github-actions dependency updates
│   └── workflows/
│       ├── ci.yml                     # Ruff linter + Pytest matrix (Python 3.11 & 3.12)
│       ├── codeql.yml                 # GitHub CodeQL security analysis
│       └── security.yml               # Bandit Python SAST & tracked-file secret scan
├── .streamlit/
│   └── config.toml                    # Hardened Streamlit settings (XSRF, CORS, no traceback leak)
├── notebooks/
│   └── waifu_chatbot_demo.ipynb       # Interactive Jupyter Notebook walkthrough
├── src/
│   └── waifu_bot/
│       ├── __init__.py                # Public package exports
│       ├── config.py                  # ModelConfig, GenerationConfig & PyTorch device/dtype resolver
│       ├── personas.py                # WaifuPersona & PersonaRegistry (Jane, Lucia, Mila)
│       ├── language.py                # Unicode Thai/English language detector & prompt directives
│       ├── emotion.py                 # PyTorch WaifuEmotionNet & per-character EmotionTracker
│       ├── memory.py                  # Isolated per-waifu ConversationMemory with safe JSON I/O
│       ├── security.py                # Prompt-injection filter, rate limiter & model/path guards
│       ├── engine.py                  # PyTorchLLMBackend, BilingualLogitsProcessor & OfflinePersonaBackend
│       └── chatbot.py                 # High-level WaifuChatbot orchestrator
├── tests/                             # Comprehensive Pytest unit test suites
├── cli.py                             # Rich interactive Terminal CLI
├── main.py                            # Main CLI entrypoint
├── streamlit_app.py                   # Streamlit Web UI application
├── INSTRUCTION.md                     # Detailed step-by-step English usage guide
├── SECURITY.md                        # Threat model, security controls & disclosure policy
├── README.md                          # Primary documentation (English)
├── README_th.md                       # Thai documentation (ภาษาไทย)
├── pyproject.toml                     # Package metadata, Pytest & Ruff configuration
├── requirements.txt                   # Runtime Python dependencies
└── LICENSE                            # Apache License 2.0
```

---

## 🚀 Quickstart

```bash
# 1. Clone and install dependencies
git clone https://github.com/Saksit-Jittasopee/ai-chatbot.git
cd ai-chatbot
pip install -r requirements.txt

# 2A. Run in Terminal CLI (PyTorch Qwen/Qwen2.5-1.5B-Instruct)
python main.py

# 2B. Run instant zero-download preview mode
python main.py --offline-demo

# 2C. Launch the Streamlit Web UI
streamlit run streamlit_app.py
```

👉 Need CUDA GPU setup, CLI flags, Python SDK examples, or security tuning? Read **[INSTRUCTION.md](./INSTRUCTION.md)**.

---

## 🔧 Recommended PyTorch Models

| HuggingFace Model ID | Size | Best For |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` *(Default)* | ~1.5B | Balanced bilingual (EN/TH) roleplay quality on both CPU and GPU |
| `scb10x/typhoon2-qwen2.5-1.5b-instruct` | ~1.5B | Natural Thai phrasing while maintaining strong English capability |
| `Qwen/Qwen2.5-0.5B-Instruct` | ~0.5B | Fastest CPU inference and lowest RAM footprint |
| `Qwen/Qwen2.5-3B-Instruct` | ~3.0B | Richer multi-turn roleplay nuance (recommended with CUDA GPU) |

---

## 🛡️ Security Highlights

- **Prompt-Injection & Delimiter Filtering**: Neutralizes ChatML/Llama control markers (`<|im_start|>`, `[INST]`, `<<SYS>>`), Trojan-Source bidi overrides, and EN/TH prompt-injection payloads.
- **Safe PyTorch Deserialization**: Enforces `use_safetensors=True` and blocks `trust_remote_code=True` by default, preventing `pickle`-based remote code execution.
- **Abuse & Traversal Prevention**: Sliding-window rate limiting (`30` req/min), `1500`-character input cap, XSS output scrubbing, and `base_dir`-confined JSON session storage.
- **Automated CI Security**: Continuous verification via **Bandit SAST**, **GitHub CodeQL**, **Ruff**, and **Dependabot**. See **[SECURITY.md](./SECURITY.md)** for full details.

---

## 🧪 Testing & Verification

```bash
# Run unit tests
python -m pytest -v

# Run Ruff linter
ruff check .

# Run Bandit security scan
bandit -r src cli.py main.py streamlit_app.py
```

---

## 📄 License

Licensed under the **[Apache License 2.0](./LICENSE)**.
