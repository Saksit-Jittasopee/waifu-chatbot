"""Unit tests for LanguageDetector, PyTorch WaifuEmotionNet/EmotionTracker, and ConversationMemory."""

from pathlib import Path

import torch

from waifu_bot.emotion import EmotionTracker, WaifuEmotionNet, extract_affective_features
from waifu_bot.language import LanguageDetector
from waifu_bot.memory import ConversationMemory


def test_language_detector_thai_english_and_mixed() -> None:
    detector = LanguageDetector()
    assert detector.detect("สวัสดีจ้า วันนี้กินข้าวหรือยัง") == "th"
    assert detector.detect("Hello darling, how was your day today?") == "en"
    assert detector.detect("วันนี้มี meeting ตอนบ่ายกับ project team") == "mixed"

    assert "ภาษาไทย" in detector.build_directive("คิดถึงจังเลย")
    assert "English" in detector.build_directive("Did you miss me?")


def test_pytorch_emotion_net_forward_shape_and_bounds() -> None:
    net = WaifuEmotionNet()
    features = extract_affective_features("รักเจนที่สุดเลย น่ารักจัง!", "jane")
    assert features.shape == (8,)
    assert features.dtype == torch.float32

    with torch.no_grad():
        scores = net(features)
    assert scores.shape == (4,)
    assert torch.all((scores >= 0.0) & (scores <= 1.0))


def test_lucia_jealousy_triggers_on_other_girls_thai_and_english() -> None:
    tracker = EmotionTracker()

    state_th = tracker.update("lucia", "วันนี้ไปกินข้าวกับเพื่อนผู้หญิงที่คณะมาด้วย")
    assert state_th.mood == "jealous"
    assert state_th.jealousy >= 45

    tracker.reset("lucia")
    state_en = tracker.update("lucia", "I grabbed coffee with another girl after work.")
    assert state_en.mood == "jealous"

    tracker.reset("lucia")
    state_rival_waifu = tracker.update("lucia", "เมื่อกี้แวะไปคุยกับเจนมาสนุกดี")
    assert state_rival_waifu.mood == "jealous"


def test_jane_flustered_and_mila_strict_moods() -> None:
    tracker = EmotionTracker()

    jane_state = tracker.update("jane", "You look super cute today, I love you!")
    assert jane_state.mood == "flustered"
    assert jane_state.blush > 15

    mila_strict = tracker.update("mila", "วันนี้ขี้เกียจอ่านหนังสือ ขอนอนดึกเล่นเกมทั้งคืนเลยนะ")
    assert mila_strict.mood == "strict"

    mila_soft = tracker.update("mila", "วันนี้อ่านหนังสือเสร็จตามตารางแล้วนะ แต่เหนื่อยนิดหน่อย")
    assert mila_soft.mood == "softened"


def test_conversation_memory_isolation_and_json_persistence(tmp_path: Path) -> None:
    memory = ConversationMemory(max_turns=2)
    memory.add_turn("jane", "หวัดดีเจน", "มะ-ไม่ได้รอสักหน่อย!")
    memory.add_turn("jane", "เขินเหรอ?", "ใครเขินกันยะ!")
    memory.add_turn("jane", "น่ารักนะ", "ตาบ้า!")
    memory.add_turn("lucia", "คิดถึงลูเซียจัง", "ลูเซียก็คิดถึงเธอทุกลมหายใจเลยค่ะ♡")

    # Sliding window of max_turns=2 -> 4 messages for Jane
    recent_jane = memory.get_recent_hf_messages("jane")
    assert len(recent_jane) == 4
    assert recent_jane[0]["content"] == "เขินเหรอ?"

    # Lucia's history remains completely isolated
    assert len(memory.get_messages("lucia")) == 2

    save_file = tmp_path / "chat_history.json"
    memory.save_json(save_file)

    restored = ConversationMemory(max_turns=2)
    restored.load_json(save_file)
    assert len(restored.get_messages("jane")) == 6
    assert restored.get_messages("lucia")[1].content.startswith("ลูเซีย")
