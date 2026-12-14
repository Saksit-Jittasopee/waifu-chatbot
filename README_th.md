# 💕 Waifu AI Chatbot — แชทบอทจำลองการคุยกับแฟนสาวอนิเมะ (Thai / English)

> 🌐 **Language / ภาษา**: [English (`README.md`)](./README.md) | **ภาษาไทย (`README_th.md`)** · 📖 **[Usage Guide (`INSTRUCTION.md`)](./INSTRUCTION.md)** · 🛡️ **[Security Policy (`SECURITY.md`)](./SECURITY.md)**

[![CI](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/ci.yml)
[![Security Audit](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/security.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/security.yml)
[![CodeQL](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/codeql.yml/badge.svg)](https://github.com/Saksit-Jittasopee/ai-chatbot/actions/workflows/codeql.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Waifu AI Chatbot** คือระบบ AI Chatbot แบบถาม-ตอบ (Q&A / Conversational Roleplay) สำหรับจำลองการพูดคุยกับแฟนสาวอนิเมะ (**Waifu**) ที่มีเอกลักษณ์แตกต่างกัน **3 คน 3 สไตล์** รองรับการพิมพ์คุยโต้ตอบทั้ง **ภาษาไทย** และ **ภาษาอังกฤษ** ขับเคลื่อนด้วย **Python**, **PyTorch** และโมเดลภาษาจาก **HuggingFace Transformers** (ค่าเริ่มต้น `Qwen/Qwen2.5-1.5B-Instruct`)

---

## ✨ จุดเด่นของระบบ (Key Features)

- 🎭 **เลือกคุยได้ 3 คาแรกเตอร์ 3 สไตล์** — สลับตัวละครได้ตลอดเวลา โดยประวัติการคุยและระดับความรู้สึกของแต่ละคนจะถูกแยกเก็บอย่างอิสระ
- 🇹🇭🇬🇧 **รองรับ 2 ภาษา (Thai & English)** — ตรวจจับภาษาอัตโนมัติพร้อม `BilingualLogitsProcessor` บน PyTorch ช่วยกรองไม่ให้โมเดลเผลอหลุดตัวอักษรภาษาจีน (CJK) ขณะสวมบทบาท
- 🧠 **PyTorch Affective & Emotion Engine (`WaifuEmotionNet`)** — โมเดล `torch.nn.Module` วิเคราะห์สัญญาณอารมณ์จากข้อความของผู้ใช้แบบสด (ความหวาน/จีบ, ความหึงหวงเมื่อพูดถึงสาวอื่น, การอู้งาน/ขาดวินัย, ความเหนื่อยล้า) เพื่อปรับโหมดอารมณ์และค่าสถานะ (`Affection`, `Blush`, `Jealousy`, `Discipline`)
- 💻 **ใช้งานได้ 3 ช่องทาง** — **Rich Terminal CLI** (`main.py`), **Streamlit Web UI** (`streamlit_app.py`) และ **Jupyter Notebook** (`notebooks/waifu_chatbot_demo.ipynb`)
- ⚡ **รองรับทั้ง GPU, Apple Silicon (MPS), CPU และ Offline Instant Preview** — ตรวจสอบ `torch.device` และ `torch.dtype` อัตโนมัติ พร้อมโหมด `--offline-demo` สำหรับทดสอบระบบทันทีโดยไม่ต้องดาวน์โหลดโมเดล
- 🛡️ **ระบบรักษาความปลอดภัยหลายชั้น (`SecurityPolicy`)** — ป้องกัน Prompt Injection ทั้งไทย/อังกฤษ, กรองแท็กควบคุม ChatML, จำกัด Rate Limit, บังคับโหลดโมเดลแบบ `safetensors` ป้องกัน `pickle` RCE, ป้องกัน Path Traversal และสแกนช่องโหว่อัตโนมัติด้วย **Bandit SAST**

---

## 💖 แนะนำแฟนสาวทั้ง 3 คน (Meet the Waifus)

### 1. 🔥 Jane (เจน) — สาวซึนเดะเระ (`Tsundere`)
- **บุคลิก**: ปากแข็ง ไม่ชอบพูดความรู้สึกตรงๆ ชอบทำเป็นบ่นหรือปฏิเสธไว้ก่อน แต่ใจอ่อน ขี้เขินเวลาโดนชม และแอบรักแอบเป็นห่วงเราเสมอ
- **แรงบันดาลใจ**: *Karane Inda* (แฟนสาว 100 คน / The 100 Girlfriends), *Serika Kuromi* (Blue Archive), *Daiwa Scarlet* (Umamusume: Pretty Derby)
- **ตัวอย่างการตอบ**:
  > *"ห๊า!? มะ-ไม่ได้นั่งรอเธอทักมาสักหน่อยนะ! แค่บังเอิญว่างอยู่พอดีต่างหากเล่า... ละ-แล้ววันนี้เป็นยังไงบ้างล่ะ?"*

### 2. 🖤 Lucia (ลูเซีย) — สาวยันเดะเระ (`Yandere`)
- **บุคลิก**: คลั่งรักและทุ่มเทให้เราแบบสุดหัวใจ พูดจาหวานอ้อนและติดแฟนมาก **แต่ถ้าเห็นหรือได้ยินเราพูดถึงผู้หญิงคนอื่นเมื่อไหร่ โหมดหึงหวงสุดขีด (`JEALOUS`) จะทำงานทันที!**
- **แรงบันดาลใจ**: *Still In Love* (Umamusume: Pretty Derby), *Himiko Toga* (My Hero Academia)
- **ตัวอย่างการตอบ**:
  > *"เมื่อกี้... เธอพูดถึงผู้หญิงคนไหนเหรอคะ? ทำไมถึงไปคุยกับคนอื่นล่ะ ในเมื่อเธอมีลูเซียอยู่ตรงนี้แล้วทั้งคน... มองแค่ลูเซียคนเดียวสิคะ♡"*

### 3. 👓 Mila (มิล่า) — สาวแว่นเนิร์ดหัวหน้าห้อง (`Megane Class President`)
- **บุคลิก**: สาวแว่นเจ้าระเบียบ ตั้งใจเรียน มีวินัยสูง เข้มงวดสไตล์หัวหน้าห้องหรือประธานนักเรียน ชอบดุเวลาเราอู้งานหรือนอนดึก แต่ลึกๆ รักและใจอ่อนยอมตามใจเราตลอด
- **แรงบันดาลใจ**: *Air Groove* (Umamusume: Pretty Derby), *Misaki Ayuzawa* (Kaichou wa Maid-sama!)
- **ตัวอย่างการตอบ**:
  > *"\*ขยับแว่น\* มาตรงเวลาใช้ได้นี่นา... งานและการอ่านหนังสือของวันนี้จัดการเรียบร้อยหรือยังคะ? ถะ-ถ้าเหนื่อยแล้วล่ะก็ มานั่งพักข้างๆ ฉันก่อนสักแป๊บก็ได้นะ"*

---

## 🏗️ สถาปัตยกรรมและโครงสร้างโปรเจกต์ (Architecture & File Structure)

```mermaid
flowchart LR
    User["🧑 ผู้ใช้ (Thai / English)"] --> UI["CLI / Streamlit / Notebook"]
    UI --> Bot["WaifuChatbot"]
    Bot --> Lang["LanguageDetector"]
    Bot --> Emo["EmotionTracker + WaifuEmotionNet (PyTorch nn.Module)"]
    Bot --> Persona["PersonaRegistry (Jane / Lucia / Mila)"]
    Bot --> Mem["ConversationMemory (Per-Waifu History)"]
    Bot --> LLM["PyTorchLLMBackend (Qwen2.5-1.5B + BilingualLogitsProcessor)"]
    LLM --> Reply["💬 คำตอบตามบุคลิกและอารมณ์ปัจจุบัน"]
```

```text
ai-chatbot/
├── .github/
│   ├── dependabot.yml                 # ตรวจสอบอัปเดต pip และ github-actions อัตโนมัติ
│   └── workflows/
│       ├── ci.yml                     # GitHub Actions CI (Ruff Linter + Pytest)
│       ├── codeql.yml                 # GitHub CodeQL Security Analysis
│       └── security.yml               # Bandit Python SAST & Secret Audit
├── .streamlit/
│   └── config.toml                    # Hardened Streamlit server config (XSRF, CORS)
├── notebooks/
│   └── waifu_chatbot_demo.ipynb       # Jupyter Notebook สาธิตการใช้งานและทดลองคุยสด
├── src/
│   └── waifu_bot/
│       ├── __init__.py                # Package exports
│       ├── config.py                  # ModelConfig, GenerationConfig & PyTorch device resolver
│       ├── personas.py                # WaifuPersona & PersonaRegistry (Jane, Lucia, Mila)
│       ├── language.py                # LanguageDetector (Thai / English / Mixed)
│       ├── emotion.py                 # PyTorch WaifuEmotionNet & EmotionTracker
│       ├── memory.py                  # ConversationMemory แยกประวัติแชทตามตัวละคร
│       ├── security.py                # Prompt-injection filter, rate limiter & file/model guards
│       ├── engine.py                  # PyTorchLLMBackend, BilingualLogitsProcessor & OfflinePersonaBackend
│       └── chatbot.py                 # WaifuChatbot คลาสหลักประสานงานถาม-ตอบ
├── tests/                             # ชุดทดสอบ Unit Tests ครบทุกโมดูล
├── cli.py                             # หน้าจอคุยผ่าน Terminal CLI (Rich)
├── main.py                            # จุดเริ่มต้นรันโปรแกรมผ่าน CLI
├── streamlit_app.py                   # หน้าเว็บแอปพลิเคชัน Streamlit UI
├── INSTRUCTION.md                     # คู่มือวิธีการใช้งานฉบับละเอียด (ภาษาอังกฤษ)
├── SECURITY.md                        # นโยบายและมาตรการรักษาความปลอดภัย
├── README.md                          # เอกสารหลักของโปรเจกต์ (ภาษาอังกฤษ)
├── README_th.md                       # เอกสารหลักของโปรเจกต์ (ภาษาไทย)
├── pyproject.toml                     # ข้อมูลแพ็กเกจและตั้งค่า Pytest / Ruff
├── requirements.txt                   # รายการไลบรารีที่ต้องติดตั้ง
└── LICENSE                            # สัญญาอนุญาต Apache License 2.0
```

---

## 🚀 การติดตั้ง (Installation)

1. **โคลนโปรเจกต์และสร้าง Virtual Environment (แนะนำ Python 3.10 ขึ้นไป)**
   ```bash
   git clone https://github.com/Saksit-Jittasopee/ai-chatbot.git
   cd ai-chatbot
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **ติดตั้งไลบรารี**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💬 วิธีใช้งาน (Usage)

### 1. รันผ่าน Terminal CLI (`main.py`)
```bash
# รันโหมดโมเดลจริงด้วย PyTorch (ค่าเริ่มต้น: Qwen/Qwen2.5-1.5B-Instruct)
python main.py

# เลือกคุยกับ Lucia ทันที หรือสลับไปใช้โมเดลอื่น
python main.py --character lucia --model Qwen/Qwen2.5-1.5B-Instruct

# โหมดทดสอบออฟไลน์ความเร็วสูง (ไม่ต้องรอดาวน์โหลดโมเดลจาก HuggingFace)
python main.py --offline-demo
```
**คำสั่งพิเศษขณะคุยใน CLI:**
- `/switch <1|2|3|jane|lucia|mila>` — สลับแฟนสาวที่ต้องการคุยด้วย
- `/status` — ดูค่าความรัก (`Affection`), ความเขิน (`Blush`), ความหึง (`Jealousy`), ความเนี๊ยบ (`Discipline`) และอารมณ์ปัจจุบัน
- `/reset` — ล้างประวัติบทสนทนาของคนปัจจุบัน
- `/help` — แสดงรายการคำสั่งทั้งหมด
- `/quit` — ออกจากโปรแกรม

### 2. รันผ่านหน้าเว็บ Streamlit UI (`streamlit_app.py`)
```bash
streamlit run streamlit_app.py
```
สามารถคลิกสลับคุยกับ **Jane**, **Lucia** และ **Mila** จากแถบด้านข้าง ดูเกจวัดอารมณ์สด กดปุ่มประโยคตัวอย่างทั้งภาษาไทย/อังกฤษ หรือปรับค่า `Temperature` และเลือกโมเดลได้ทันที

### 3. รันผ่าน Jupyter Notebook (`.ipynb`)
เปิดไฟล์ `notebooks/waifu_chatbot_demo.ipynb` ใน VS Code หรือ JupyterLab เพื่อทดลองรันทีละขั้นตอนตั้งแต่การตรวจสอบ PyTorch Device, ทดสอบ `WaifuEmotionNet` ไปจนถึงการคุยถาม-ตอบสองภาษา

### 4. เรียกใช้งานผ่าน Python API
```python
from waifu_bot import ModelConfig, WaifuChatbot

bot = WaifuChatbot(
    config=ModelConfig(model_id="Qwen/Qwen2.5-1.5B-Instruct"),
    default_waifu="jane",
)

# คุยภาษาไทยกับ Jane (สาวซึนเดะเระ)
turn1 = bot.ask("เจนวันนี้น่ารักจังเลยนะ คิดถึงมากด้วย!")
print(f"[{turn1.waifu_name} | {turn1.mood}]: {turn1.reply}")

# สลับไปคุยภาษาอังกฤษกับ Lucia (สาวยันเดะเระ)
bot.select_waifu("lucia")
turn2 = bot.ask("I grabbed coffee with another girl from my class earlier.")
print(f"[{turn2.waifu_name} | {turn2.mood}]: {turn2.reply}")
```

---

## 🔧 โมเดลภาษาที่แนะนำ (Supported PyTorch Models)

สามารถเปลี่ยน `model_id` ใน `ModelConfig`, พารามิเตอร์ `--model` หรือช่องเลือกโมเดลใน Streamlit ได้ตามสเปกเครื่อง:

| Model ID | ขนาด | จุดเด่น |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` *(ค่าเริ่มต้น)* | ~1.5B | สมดุลที่สุด รองรับทั้งไทยและอังกฤษ สวมบทบาทคาร์แรกเตอร์ได้ดีแม้รันบน CPU |
| `scb10x/typhoon2-qwen2.5-1.5b-instruct` | ~1.5B | ปรับจูนสำหรับสำนวนภาษาไทยโดยเฉพาะ รองรับภาษาอังกฤษด้วย |
| `Qwen/Qwen2.5-0.5B-Instruct` | ~0.5B | ขนาดเล็กมาก ประหยัด RAM และตอบไวที่สุดบน CPU |
| `Qwen/Qwen2.5-3B-Instruct` | ~3.0B | บทสนทนาลึกและไหลลื่นยิ่งขึ้น (แนะนำสำหรับเครื่องที่มี GPU CUDA) |

---

## 🧪 การรันชุดทดสอบ (Running Tests & Linter)

```bash
# รันชุดทดสอบ Unit Tests ทั้งหมดด้วย Pytest
pytest -v

# ตรวจสอบมาตรฐานโค้ดด้วย Ruff
ruff check .
```

---

## 📄 License

โปรเจกต์นี้อนุญาตให้ใช้งานภายใต้สัญญาอนุญาต **[Apache License 2.0](./LICENSE)**
