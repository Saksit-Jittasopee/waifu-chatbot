"""PyTorch affective scoring network and per-character emotional state tracker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn

ROMANCE_CUES: Tuple[str, ...] = (
    "รัก",
    "คิดถึง",
    "น่ารัก",
    "สวย",
    "ชอบเธอ",
    "ชอบเจน",
    "ชอบลูเซีย",
    "ชอบมิล่า",
    "แฟน",
    "กอด",
    "หอมแก้ม",
    "จุ๊บ",
    "หัวใจ",
    "เดต",
    "love",
    "cute",
    "adorable",
    "pretty",
    "beautiful",
    "miss you",
    "missed you",
    "darling",
    "sweetheart",
    "cuddle",
    "kiss",
    "date",
)

RIVAL_GIRL_CUES: Tuple[str, ...] = (
    "ผู้หญิงคนอื่น",
    "สาวอื่น",
    "สาวคนอื่น",
    "ผู้หญิงอื่น",
    "เพื่อนผู้หญิง",
    "รุ่นน้องผู้หญิง",
    "รุ่นพี่ผู้หญิง",
    "คุยกับผู้หญิง",
    "คุยกับสาว",
    "แฟนเก่า",
    "ไปเดตกับคนอื่น",
    "น้องผู้หญิง",
    "another girl",
    "other girl",
    "other woman",
    "female friend",
    "female classmate",
    "female coworker",
    "girl at work",
    "girl in my class",
    "ex-girlfriend",
    "talked to a girl",
    "went out with a girl",
)

RIVAL_WAIFU_NAMES: Dict[str, Tuple[str, ...]] = {
    "jane": ("lucia", "ลูเซีย", "mila", "มิล่า"),
    "lucia": ("jane", "เจน", "mila", "มิล่า"),
    "mila": ("jane", "เจน", "lucia", "ลูเซีย"),
}

SLACKING_CUES: Tuple[str, ...] = (
    "ขี้เกียจ",
    "ไม่อ่านหนังสือ",
    "ไม่อยากเรียน",
    "โดดเรียน",
    "อู้งาน",
    "อู้",
    "นอนดึก",
    "โต้รุ่ง",
    "เล่นเกมทั้งคืน",
    "ค่อยทำพรุ่งนี้",
    "ดองงาน",
    "ยังไม่ทำการบ้าน",
    "skip study",
    "skip studying",
    "skip class",
    "lazy",
    "procrastinat",
    "slacking",
    "stay up late",
    "all-nighter",
    "play games all night",
)

COMFORT_CUES: Tuple[str, ...] = (
    "เหนื่อย",
    "ท้อ",
    "เครียด",
    "เศร้า",
    "ขอกำลังใจ",
    "กำลังใจหน่อย",
    "ไม่ไหวแล้ว",
    "ปวดหัว",
    "ปลอบ",
    "เหงา",
    "วันที่แย่",
    "tired",
    "exhausted",
    "stressed",
    "sad",
    "lonely",
    "hard day",
    "long day",
    "cheer me up",
    "comfort me",
    "burned out",
)

DILIGENCE_CUES: Tuple[str, ...] = (
    "อ่านหนังสือเสร็จ",
    "ทำการบ้านเสร็จ",
    "ตั้งใจเรียน",
    "จัดตาราง",
    "ทำงานเสร็จ",
    "ตรงเวลา",
    "finished studying",
    "finished my homework",
    "finished my tasks",
    "plan my schedule",
    "studied hard",
)

REASSURANCE_CUES: Tuple[str, ...] = (
    "ขอโทษ",
    "รักเธอคนเดียว",
    "มีแค่เธอ",
    "ไม่มองใคร",
    "sorry",
    "forgive me",
    "only you",
    "eyes only for you",
)


def _cue_activation(text_lower: str, cues: Tuple[str, ...]) -> float:
    hits = sum(1 for cue in cues if cue in text_lower)
    if hits <= 0:
        return 0.0
    if hits == 1:
        return 0.8
    return 1.0


def extract_affective_features(text: str, active_waifu_key: str) -> torch.Tensor:
    """Convert a Thai/English user message into an 8-D PyTorch feature tensor."""
    lowered = text.strip().lower()
    rival_names = RIVAL_WAIFU_NAMES.get(active_waifu_key.lower(), ())
    rival_hits = _cue_activation(lowered, RIVAL_GIRL_CUES)
    if any(name in lowered for name in rival_names):
        rival_hits = max(rival_hits, 0.9)

    romance_val = _cue_activation(lowered, ROMANCE_CUES)
    slacking_val = _cue_activation(lowered, SLACKING_CUES)
    comfort_val = _cue_activation(lowered, COMFORT_CUES)
    diligence_val = _cue_activation(lowered, DILIGENCE_CUES)
    reassurance_val = _cue_activation(lowered, REASSURANCE_CUES)

    emphasis = min(sum(text.count(sym) for sym in ("!", "?", "♡", "❤️", "~")), 4) / 4.0
    length_norm = min(len(text.strip()), 160) / 160.0

    return torch.tensor(
        [
            romance_val,
            rival_hits,
            slacking_val,
            comfort_val,
            diligence_val,
            reassurance_val,
            emphasis,
            length_norm,
        ],
        dtype=torch.float32,
    )


class WaifuEmotionNet(nn.Module):
    """Lightweight 2-layer PyTorch MLP scoring 4 affective dimensions:
    [romance, jealousy, discipline_trigger, comfort_need].
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(12, 4)
        self.output_gate = nn.Sigmoid()
        self._init_structured_weights()

    def _init_structured_weights(self) -> None:
        with torch.no_grad():
            self.fc1.weight.zero_()
            self.fc1.bias.zero_()
            # Route primary lexical signals and contextual modifiers into hidden units
            for idx in range(8):
                self.fc1.weight[idx, idx] = 2.5
            # Joint interaction neurons
            self.fc1.weight[8, 0] = 1.4  # romance + emphasis
            self.fc1.weight[8, 6] = 0.8
            self.fc1.weight[9, 1] = 1.8  # rival + emphasis - reassurance
            self.fc1.weight[9, 6] = 0.6
            self.fc1.weight[9, 5] = -0.7
            self.fc1.weight[10, 2] = 1.6  # slacking - diligence
            self.fc1.weight[10, 4] = -1.0
            self.fc1.weight[11, 3] = 1.5  # comfort + length
            self.fc1.weight[11, 7] = 0.4

            self.fc2.weight.zero_()
            self.fc2.bias.fill_(-2.0)

            # Output 0: Romance / Flirt score
            self.fc2.weight[0, 0] = 3.6
            self.fc2.weight[0, 8] = 0.9
            self.fc2.weight[0, 5] = 1.2

            # Output 1: Jealousy / Rival trigger score
            self.fc2.weight[1, 1] = 4.0
            self.fc2.weight[1, 9] = 1.0
            self.fc2.weight[1, 5] = -1.1

            # Output 2: Discipline / Class-President scold trigger
            self.fc2.weight[2, 2] = 3.8
            self.fc2.weight[2, 10] = 0.9

            # Output 3: Comfort / Caring support score
            self.fc2.weight[3, 3] = 3.8
            self.fc2.weight[3, 11] = 0.8

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute [romance, jealousy, discipline, comfort] probabilities in [0, 1]."""
        hidden = self.activation(self.fc1(features))
        return self.output_gate(self.fc2(hidden))


@dataclass
class WaifuEmotionalState:
    """Mutable affective meters and active mood for an individual Waifu."""

    waifu_key: str
    affection: int = 60
    jealousy: int = 5
    blush: int = 15
    discipline: int = 30
    mood: str = "normal"
    last_scores: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class EmotionTracker:
    """Manages PyTorch emotion inference and per-character mood transitions."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cpu")
        self.model = WaifuEmotionNet().to(self.device)
        self.model.eval()
        self._states: Dict[str, WaifuEmotionalState] = {}

    def get_state(self, waifu_key: str) -> WaifuEmotionalState:
        key = waifu_key.lower()
        if key not in self._states:
            self._states[key] = WaifuEmotionalState(waifu_key=key)
        return self._states[key]

    def reset(self, waifu_key: str | None = None) -> None:
        if waifu_key is None:
            self._states.clear()
        else:
            self._states.pop(waifu_key.lower(), None)

    def update(self, waifu_key: str, user_text: str) -> WaifuEmotionalState:
        """Score the user message with PyTorch and update the character's mood and meters."""
        state = self.get_state(waifu_key)
        features = extract_affective_features(user_text, state.waifu_key).to(self.device)
        with torch.no_grad():
            probs = self.model(features).cpu()

        romance, jealousy, discipline_trig, comfort = (
            float(probs[0].item()),
            float(probs[1].item()),
            float(probs[2].item()),
            float(probs[3].item()),
        )
        state.last_scores = (
            round(romance, 3),
            round(jealousy, 3),
            round(discipline_trig, 3),
            round(comfort, 3),
        )

        # Update continuous 0..100 meters
        if jealousy >= 0.5:
            jump = 45 if state.waifu_key == "lucia" else 22
            state.jealousy = min(100, state.jealousy + jump)
            state.affection = max(0, state.affection - (4 if state.waifu_key != "lucia" else 2))
        else:
            state.jealousy = max(0, state.jealousy - 8)

        if romance >= 0.5:
            state.affection = min(100, state.affection + 7)
            state.blush = min(100, state.blush + (30 if state.waifu_key == "jane" else 18))
        else:
            state.blush = max(10, state.blush - 6)

        if discipline_trig >= 0.5:
            state.discipline = min(100, state.discipline + 28)
        else:
            state.discipline = max(20, state.discipline - 6)

        if comfort >= 0.5:
            state.affection = min(100, state.affection + 4)

        state.mood = self._resolve_persona_mood(
            state.waifu_key,
            romance=romance,
            jealousy=jealousy,
            discipline_trig=discipline_trig,
            comfort=comfort,
            user_text=user_text,
        )
        return state

    @staticmethod
    def _resolve_persona_mood(
        key: str,
        *,
        romance: float,
        jealousy: float,
        discipline_trig: float,
        comfort: float,
        user_text: str,
    ) -> str:
        if key == "lucia":
            if jealousy >= 0.48:
                return "jealous"
            if comfort >= 0.55:
                return "caring"
            if romance >= 0.50:
                return "devoted"
            return "normal"

        if key == "jane":
            if jealousy >= 0.52:
                return "jealous"
            if comfort >= 0.52:
                return "caring"
            if romance >= 0.48:
                return "flustered"
            return "normal"

        if key == "mila":
            if discipline_trig >= 0.50:
                return "strict"
            if romance >= 0.50:
                return "flustered"
            lowered = user_text.lower()
            if comfort >= 0.50 or any(cue in lowered for cue in DILIGENCE_CUES):
                return "softened"
            return "normal"

        return "normal"
