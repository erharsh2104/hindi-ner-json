"""Task 4: how efficiently does each candidate tokenizer handle Hindi?

For every non-empty test sentence we count
  - tokens per sentence (input cost)
  - tokens per whitespace word ("fertility"; 1.0 would be one token per word)
  - tokens for the gold JSON answer (output cost: drives generation time)
Fewer tokens = more text per context window, faster training and inference.

Gated repos (Gemma, Llama) are read through their ungated Unsloth mirrors, which
ship the identical tokenizer files, so no HF token is needed for this step.

Run:  python src/tokenizer_stats.py
"""
from __future__ import annotations

import json

import numpy as np
from transformers import AutoTokenizer

from bio import entities_from_bio, to_output_json
from common import RESULTS_DIR, load_split, sentence_of

CANDIDATES = {
    # model id we would train  ->  repo the tokenizer is read from
    "google/gemma-3-1b-it": "unsloth/gemma-3-1b-it",
    "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-1.7B": "Qwen/Qwen3-1.7B",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": "HuggingFaceTB/SmolLM2-1.7B-Instruct",  # English-centric reference
}


def main() -> None:
    rows = [(t, g) for _, t, g in load_split("test") if t]
    sents = [sentence_of(t) for t, _ in rows]
    answers = [to_output_json(entities_from_bio(t, g)) for t, g in rows]
    n_words = np.array([len(t) for t, _ in rows])

    out = {}
    for model_id, tok_repo in CANDIDATES.items():
        tok = AutoTokenizer.from_pretrained(tok_repo)
        s_len = np.array([len(tok(s, add_special_tokens=False)["input_ids"]) for s in sents])
        a_len = np.array([len(tok(a, add_special_tokens=False)["input_ids"]) for a in answers])
        out[model_id] = {
            "vocab_size": len(tok),
            "tokens_per_sentence_mean": round(float(s_len.mean()), 1),
            "tokens_per_sentence_p95": int(np.percentile(s_len, 95)),
            "tokens_per_word": round(float(s_len.sum() / n_words.sum()), 2),
            "answer_json_tokens_mean": round(float(a_len.mean()), 1),
            "answer_json_tokens_p95": int(np.percentile(a_len, 95)),
            "example": tok.convert_ids_to_tokens(tok(sents[0], add_special_tokens=False)["input_ids"])[:12],
        }
        print(model_id, {k: v for k, v in out[model_id].items() if k != "example"}, flush=True)

    out["_note"] = {"sentences": len(sents), "words": int(n_words.sum()),
                    "words_per_sentence_mean": round(float(n_words.mean()), 1)}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "tokenizer_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")

    lines = ["| Model | Vocab | Tokens / sentence (mean, p95) | Tokens / word | Gold JSON tokens (mean, p95) |",
             "|---|---|---|---|---|"]
    for m, d in out.items():
        if m.startswith("_"):
            continue
        lines.append(f"| `{m}` | {d['vocab_size']:,} | {d['tokens_per_sentence_mean']} / {d['tokens_per_sentence_p95']}"
                     f" | {d['tokens_per_word']} | {d['answer_json_tokens_mean']} / {d['answer_json_tokens_p95']} |")
    (RESULTS_DIR / "tokenizer_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
