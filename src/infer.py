"""Run a model (optionally + LoRA adapter) over a split and score it. Needs a GPU.

Writes to --out:
  raw_outputs.jsonl   {"idx": row id, "raw": model text}       (used for the invalid-JSON share)
  predictions.jsonl   one {"entities": [...]} per row, in split order; an invalid output is
                      written as {"entities": []}, which is exactly how our scorer counts it,
                      so re-scoring this file with any scorer gives the same numbers
  scores.json         strict + lenient scores (src/scorer.py rules)
  meta.json           model, adapter, prompt, decoding, dtype, GPU, timing, token counts

Examples
  python src/infer.py --model unsloth/gemma-3-1b-it --shots 0 --out outputs/baseline_0shot
  python src/infer.py --model unsloth/gemma-3-1b-it --shots 4 --out outputs/baseline_4shot
  python src/infer.py --model unsloth/gemma-3-1b-it --adapter <hf-user>/<adapter-repo> --out outputs/ft
  python src/infer.py ... --split validation --ids data/processed/val_select_ids.json   # checkpoint selection
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bio import entities_from_bio
from common import load_split, sentence_of
from prompt import build_messages
from scorer import predictions_from_raw, score_raw

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_model(model_id: str, adapter: str | None, dtype: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                     # decoder-only batching: pad on the left
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=DTYPES[dtype], attn_implementation="eager").to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()   # merge for speed
    model.eval()
    return tok, model


@torch.inference_mode()
def generate_all(tok, model, sentences: list[str], shots: int, batch_size: int, max_new_tokens: int):
    prompts = [tok.apply_chat_template(build_messages(s, shots), tokenize=False, add_generation_prompt=True)
               for s in sentences]
    # Stop on either end marker (google and unsloth tokenizer configs name different eos tokens).
    eos = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>"), tok.convert_tokens_to_ids("<eos>")})
    # Sort by prompt length so each batch has little padding; restore order at the end.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs: list[str | None] = [None] * len(prompts)
    n_in = n_out = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")   # chat template already adds <bos>
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             eos_token_id=eos, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        n_in += int(enc["attention_mask"].sum())
        for j, i in enumerate(ids):
            toks = new[j]
            n_out += int((toks != tok.pad_token_id).sum())
            outs[i] = tok.decode(toks, skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    return outs, time.perf_counter() - t0, n_in, n_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--adapter", default=None, help="LoRA adapter repo id or local dir")
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--ids", default=None, help="json list of row ids to keep (validation subset)")
    ap.add_argument("--data", default=None,
                    help="jsonl with source_row/tokens/ner_tags (e.g. data/processed/val_select.jsonl); "
                         "overrides --split/--ids and is scored against its own labels")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.data:
        with open(a.data, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        rows = [(r["source_row"], r["tokens"], r["ner_tags"]) for r in recs]
        a.split = Path(a.data).stem
    else:
        rows = load_split(a.split)
        if a.ids:
            keep = set(json.loads(Path(a.ids).read_text()))
            rows = [r for r in rows if r[0] in keep]
    sentences = [sentence_of(t) for _, t, _ in rows]
    gold = (sentences, [entities_from_bio(t, g) for _, t, g in rows])

    tok, model = load_model(a.model, a.adapter, a.dtype)
    raws, secs, n_in, n_out = generate_all(tok, model, sentences, a.shots, a.batch_size, a.max_new_tokens)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw_outputs.jsonl", "w", encoding="utf-8") as f:
        for (i, _, _), r in zip(rows, raws):
            f.write(json.dumps({"idx": i, "raw": r}, ensure_ascii=False) + "\n")
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for p in predictions_from_raw(raws):
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    scores = score_raw(raws, gold=gold)
    (out / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")
    sent_tokens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in sentences]
    meta = {
        "model": a.model, "adapter": a.adapter, "split": a.split, "n_rows": len(rows), "shots": a.shots,
        "dtype": a.dtype, "batch_size": a.batch_size, "max_new_tokens": a.max_new_tokens,
        "decoding": "greedy", "gpu": torch.cuda.get_device_name(0),
        "inference_seconds": round(secs, 1), "prompt_tokens_total": n_in, "generated_tokens_total": n_out,
        "avg_tokens_per_sentence": round(sum(sent_tokens) / len(sent_tokens), 2),
        "torch": torch.__version__,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    s = scores["strict"]
    print(json.dumps(meta, indent=1))
    print(f"invalid (strict): {s['invalid_outputs']} ({100 * s['invalid_share']:.1f}%)  "
          f"| lenient invalid: {scores['lenient']['invalid_outputs']}")
    for t in ("PER", "ORG", "LOC", "overall_micro"):
        m = s["scores"][t]
        print(f"{t:>14}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")


if __name__ == "__main__":
    main()
