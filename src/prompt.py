"""The one prompt used everywhere (baseline, fine-tuning, evaluation).

- Zero-shot  = instruction + sentence. The fine-tuned model is trained and evaluated with this.
- Few-shot   = the same, preceded by 4 worked examples as earlier chat turns.
  The examples are training rows whose labels we checked by hand (the raw labels are noisy,
  and wrong examples would handicap the baseline). None of them overlaps the test split.
"""
from __future__ import annotations

INSTRUCTION = (
    "Extract the named entities from the Hindi sentence below.\n"
    "Entity types: PER (person), ORG (organisation), LOC (location).\n"
    "Copy each entity's text exactly as it appears in the sentence.\n"
    'Answer with JSON only (no code fences), in this format: {"entities": [{"text": "...", "type": "PER"}]}\n'
    'If there are no entities, answer {"entities": []}.'
)

# (train row id, sentence, gold answer) - labels verified by hand against the sentence.
FEW_SHOT = [
    (17, "आपको बता दें कि दिलीप कुमार का बंगला बांद्रा के पाली हिल इलाके में स्थित है ।",
     '{"entities": [{"text": "दिलीप कुमार", "type": "PER"}, {"text": "बांद्रा", "type": "LOC"}, '
     '{"text": "पाली हिल", "type": "LOC"}]}'),
    (54, "कॉलेजियम ने वकील वीजू अब्राहम को केरल हाई कोर्ट में जज बनाने की सिफारिश की थी ।",
     '{"entities": [{"text": "वीजू अब्राहम", "type": "PER"}, {"text": "केरल हाई कोर्ट", "type": "ORG"}]}'),
    (84, "फिलहाल पुलिस ने शव को निगरानी में लेकर जांच शुरू कर दी है ।",
     '{"entities": []}'),
    (277, "घायलों में 38 राष्ट्रीय राइफल्स के मेजर सुशील महापात्र , विशेष पुलिस अधिकारी इफ्तिखार मलिक "
          "और नागरिक अब्दुल रज्जाक शामिल हैं ।",
     '{"entities": [{"text": "38 राष्ट्रीय राइफल्स", "type": "ORG"}, {"text": "सुशील महापात्र", "type": "PER"}, '
     '{"text": "इफ्तिखार मलिक", "type": "PER"}, {"text": "अब्दुल रज्जाक", "type": "PER"}]}'),
]


def user_turn(sentence: str) -> str:
    return f"{INSTRUCTION}\n\nSentence: {sentence}"


def build_messages(sentence: str, shots: int = 0) -> list[dict]:
    """Chat messages for one sentence. shots=0 or up to len(FEW_SHOT)."""
    msgs: list[dict] = []
    for _, s, a in FEW_SHOT[:shots]:
        msgs.append({"role": "user", "content": user_turn(s)})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_turn(sentence)})
    return msgs
