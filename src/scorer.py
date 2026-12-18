"""Entity-level scorer for the {"entities": [{"text", "type"}]} output format.

MATCHING RULES (stated once, used for every number in the report)
1. Parsing (headline = STRICT):
   - strict : the whole output, stripped of surrounding whitespace, must parse with json.loads
              into an object whose only key is "entities", holding a list of objects whose keys
              are exactly {"text", "type"}, with text a non-empty string and type in PER/ORG/LOC.
   - lenient ("salvage"): drop ``` fences, take the first balanced {...}, and require only an object
              with an "entities" list. Inside it, items that are not {"text": non-empty str, "type": PER/ORG/LOC}
              (e.g. type "DATE") are DROPPED instead of invalidating the whole output; extra keys are ignored.
              This gives the base model its best fair reading; it is reported next to strict.
   An output that fails the check is INVALID. It counts as predicting no entities, so every gold
   entity in that sentence becomes a false negative. The invalid share is reported separately,
   together with the reason (fenced, not JSON, wrong schema, unknown type).
2. Normalisation of entity text, applied to gold and prediction alike:
   Unicode NFC, zero-width characters removed, whitespace collapsed, punctuation stripped from both ends.
   Nothing else (no case-folding of Devanagari, no transliteration, no fuzzy matching).
3. Matching: per sentence, gold and predicted entities are multisets of (normalised text, type).
   True positives = size of their multiset intersection (Counter &). So a duplicated prediction is a
   true positive only as many times as the entity occurs in gold; extra copies are false positives.
   Position in the sentence is ignored (the output format has no offsets).
4. Precision, recall, F1 are micro-averaged over all test sentences, per type and overall.
   P = TP / (TP + FP), R = TP / (TP + FN), F1 = 2PR / (P + R); a 0/0 ratio is reported as 0.

Usage
  python src/scorer.py --raw outputs/<run>/raw_outputs.jsonl [--out results/<run>_scores.json]
  python src/scorer.py --pred predictions.jsonl            # already-parsed predictions
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from bio import entities_from_bio
from common import ENTITY_TYPES, load_split, norm_text, sentence_of, strip_edge_punct

TYPES = set(ENTITY_TYPES)


# --------------------------------------------------------------------------- parsing
def _check_schema(obj) -> list[dict] | None:
    if not isinstance(obj, dict) or set(obj) != {"entities"} or not isinstance(obj["entities"], list):
        return None
    out = []
    for e in obj["entities"]:
        if (not isinstance(e, dict) or set(e) != {"text", "type"} or not isinstance(e["text"], str)
                or not e["text"].strip() or e["type"] not in TYPES):
            return None
        out.append({"text": e["text"], "type": e["type"]})
    return out


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _first_object(s: str) -> str | None:
    """Return the first balanced {...} substring, respecting JSON strings."""
    start = s.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def _salvage(obj) -> list[dict] | None:
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return None
    return [{"text": e["text"], "type": e["type"]} for e in obj["entities"]
            if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip()
            and e.get("type") in TYPES]


def parse_output(raw: str, mode: str = "strict") -> list[dict] | None:
    """Entities list if the output is valid under `mode`, else None."""
    text = raw.strip()
    if mode == "lenient":
        text = _FENCE.sub("", text).strip()
        text = _first_object(text) or text
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return _check_schema(obj) if mode == "strict" else _salvage(obj)


def invalid_reason(raw: str) -> str | None:
    """Why an output fails STRICT parsing (None if it is valid)."""
    if parse_output(raw, "strict") is not None:
        return None
    text = raw.strip()
    if text.startswith("```"):
        return "fenced"
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return "not_json"
    if (isinstance(obj, dict) and isinstance(obj.get("entities"), list)
            and any(isinstance(e, dict) and e.get("type") not in TYPES for e in obj["entities"])):
        return "unknown_type"
    return "wrong_schema"


# --------------------------------------------------------------------------- matching
def norm_entity(text: str) -> str:
    return strip_edge_punct(norm_text(text))


def _bag(entities: list[dict]) -> collections.Counter:
    return collections.Counter((norm_entity(e["text"]), e["type"]) for e in entities
                               if norm_entity(e["text"]))


def sentence_counts(gold: list[dict], pred: list[dict] | None) -> dict:
    """Per-type TP/FP/FN for one sentence. pred=None means invalid output (no predictions)."""
    g, p = _bag(gold), _bag(pred or [])
    tp_bag = g & p
    c = {t: {"tp": 0, "fp": 0, "fn": 0} for t in ENTITY_TYPES}
    for (_, t), n in tp_bag.items():
        c[t]["tp"] += n
    for (_, t), n in (p - tp_bag).items():
        c[t]["fp"] += n
    for (_, t), n in (g - tp_bag).items():
        c[t]["fn"] += n
    return c


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def aggregate(per_sentence: list[dict]) -> dict:
    tot = {t: {"tp": 0, "fp": 0, "fn": 0} for t in ENTITY_TYPES}
    for c in per_sentence:
        for t in ENTITY_TYPES:
            for k in ("tp", "fp", "fn"):
                tot[t][k] += c[t][k]
    out = {t: prf(**tot[t]) for t in ENTITY_TYPES}
    out["overall_micro"] = prf(*(sum(tot[t][k] for t in ENTITY_TYPES) for k in ("tp", "fp", "fn")))
    out["macro_f1"] = round(sum(out[t]["f1"] for t in ENTITY_TYPES) / len(ENTITY_TYPES), 4)
    return out


# --------------------------------------------------------------------------- diagnostics
def diagnostics(sents: list[str], golds: list[list[dict]], preds: list[list[dict] | None]) -> dict:
    """Secondary numbers for error analysis; NOT the headline score."""
    halluc = n_pred = 0
    untyped_tp = untyped_p = untyped_g = 0
    for s, g, p in zip(sents, golds, preds):
        p = p or []
        ns = norm_text(s)
        for e in p:
            n_pred += 1
            if norm_entity(e["text"]) and norm_entity(e["text"]) not in ns:
                halluc += 1
        gb = collections.Counter(norm_entity(e["text"]) for e in g)
        pb = collections.Counter(norm_entity(e["text"]) for e in p)
        untyped_tp += sum((gb & pb).values())
        untyped_p += sum(pb.values())
        untyped_g += sum(gb.values())
    return {"predicted_entities": n_pred,
            "predicted_text_not_in_sentence": halluc,
            "type_agnostic": prf(untyped_tp, untyped_p - untyped_tp, untyped_g - untyped_tp)}


# --------------------------------------------------------------------------- entry points
def gold_for(split: str = "test", ids: list[int] | None = None) -> tuple[list[str], list[list[dict]]]:
    """Sentences and gold entities for a split (optionally only the given row ids, in split order)."""
    rows = load_split(split)
    if ids is not None:
        keep = set(ids)
        rows = [r for r in rows if r[0] in keep]
    return [sentence_of(t) for _, t, _ in rows], [entities_from_bio(t, g) for _, t, g in rows]


def gold_test() -> tuple[list[str], list[list[dict]]]:
    return gold_for("test")


def score_raw(raw_outputs: list[str], split: str = "test", ids: list[int] | None = None,
              gold: tuple[list[str], list[list[dict]]] | None = None) -> dict:
    """Score raw model outputs (one per row, in order) under strict and lenient parsing.

    Gold comes from `gold` = (sentences, entity lists) if given, else from the split (optionally subset by ids).
    """
    sents, golds = gold if gold is not None else gold_for(split, ids)
    assert len(raw_outputs) == len(golds), f"expected {len(golds)} outputs, got {len(raw_outputs)}"
    result = {}
    for mode in ("strict", "lenient"):
        preds = [parse_output(r, mode) for r in raw_outputs]
        per = [sentence_counts(g, p) for g, p in zip(golds, preds)]
        n_invalid = sum(p is None for p in preds)
        result[mode] = {"invalid_outputs": n_invalid,
                        "invalid_share": round(n_invalid / len(preds), 4),
                        **({"invalid_reasons": dict(collections.Counter(
                            r for r in map(invalid_reason, raw_outputs) if r))} if mode == "strict" else {}),
                        "scores": aggregate(per),
                        "diagnostics": diagnostics(sents, golds, preds)}
    return result


def predictions_from_raw(raw_outputs: list[str]) -> list[dict]:
    """What goes into predictions.jsonl: the strict-parsed output, or no entities if invalid."""
    out = []
    for r in raw_outputs:
        p = parse_output(r, "strict")
        out.append({"entities": p if p is not None else []})
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--raw", help="jsonl with a 'raw' field per line (model text), test order")
    g.add_argument("--pred", help="predictions.jsonl: one {\"entities\": [...]} object per line, test order")
    ap.add_argument("--out", help="write the result json here")
    a = ap.parse_args()

    if a.raw:
        raws = [r["raw"] for r in read_jsonl(a.raw)]
    else:
        with open(a.pred, encoding="utf-8") as f:
            raws = [line.rstrip("\n") for line in f]
    res = score_raw(raws)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    s = res["strict"]
    print(f"invalid (strict): {s['invalid_outputs']} ({100 * s['invalid_share']:.1f}%)")
    for t in (*ENTITY_TYPES, "overall_micro"):
        m = s["scores"][t]
        print(f"{t:>14}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")


if __name__ == "__main__":
    main()
