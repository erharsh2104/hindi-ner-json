"""Task 14 helper: tag every test error of a system automatically, then draw a seeded sample to read by hand.

Auto-tags (per sentence, on normalised entity text, same matching as src/scorer.py, strict parsing):
  every false positive (FP) is paired with at most one false negative (FN), in this order:
    type_confusion   same text as a missed gold entity, different type        (FP + FN -> 1 error)
    boundary         shares a word with a missed gold entity of the same type (FP + FN -> 1 error)
    boundary_type    shares a word with a missed gold entity of another type  (FP + FN -> 1 error)
  unpaired FPs:
    not_in_sentence  predicted text does not occur in the sentence (made up / rewritten)
    spurious         text is in the sentence but gold has no entity there
  unpaired FNs:
    missed           gold entity with no related prediction
  invalid_output     the whole output failed strict parsing (all gold entities become FNs)
The tags are a first pass; the sample is read by hand and each error gets a verdict (model error / gold error /
debatable) in the README. The counts over ALL errors put the hand-read sample in proportion.

Usage
  python src/error_analysis.py --system ft_filtered_s42 [--n 40]
Writes results/error_analysis/<system>_auto.json and <system>_sample.md
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from common import ENTITY_TYPES, ROOT, norm_text
from scorer import gold_for, norm_entity, parse_output, read_jsonl

CATS = ["type_confusion", "boundary", "boundary_type", "not_in_sentence", "spurious", "missed", "invalid_output"]


def expand(c: collections.Counter) -> list[tuple[str, str]]:
    return [k for k, n in c.items() for _ in range(n)]


def tag_sentence(sent: str, gold: list[dict], pred: list[dict] | None) -> list[dict]:
    g = collections.Counter((norm_entity(e["text"]), e["type"]) for e in gold if norm_entity(e["text"]))
    if pred is None:
        return [{"cat": "invalid_output", "gold": list(k)} for k in expand(g)]
    p = collections.Counter((norm_entity(e["text"]), e["type"]) for e in pred if norm_entity(e["text"]))
    tp = g & p
    fps, fns = expand(p - tp), expand(g - tp)
    errors = []

    def pair(test, cat):
        nonlocal fps, fns
        left = []
        for fp in fps:
            hit = next((fn for fn in fns if test(fp, fn)), None)
            if hit is None:
                left.append(fp)
            else:
                fns.remove(hit)
                errors.append({"cat": cat, "gold": list(hit), "pred": list(fp)})
        fps = left

    words = lambda s: set(s.split())
    pair(lambda fp, fn: fp[0] == fn[0] and fp[1] != fn[1], "type_confusion")
    pair(lambda fp, fn: fp[1] == fn[1] and words(fp[0]) & words(fn[0]), "boundary")
    pair(lambda fp, fn: fp[1] != fn[1] and words(fp[0]) & words(fn[0]), "boundary_type")
    ns = norm_text(sent)
    for fp in fps:
        errors.append({"cat": "not_in_sentence" if fp[0] not in ns else "spurious", "pred": list(fp)})
    for fn in fns:
        errors.append({"cat": "missed", "gold": list(fn)})
    return errors


def ent_str(ents: list[dict] | None) -> str:
    if ents is None:
        return "(invalid output)"
    return "; ".join(f"{e['text']} ({e['type']})" for e in ents) or "(none)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ft_filtered_s42")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    res = Path(a.results)
    raws = [r["raw"] for r in sorted(read_jsonl(res / a.system / "raw_outputs.jsonl"), key=lambda r: r["idx"])]
    sents, golds = gold_for("test")
    preds = [parse_output(r, "strict") for r in raws]

    per_sent = [tag_sentence(s, g, p) for s, g, p in zip(sents, golds, preds)]
    cat_counts = collections.Counter(e["cat"] for errs in per_sent for e in errs)
    by_type = collections.defaultdict(collections.Counter)      # category -> type (gold type if any, else predicted)
    confusion = collections.Counter()                            # gold type -> predicted type, same text
    for errs in per_sent:
        for e in errs:
            t = (e.get("gold") or e.get("pred"))[1]
            by_type[e["cat"]][t] += 1
            if e["cat"] == "type_confusion":
                confusion[f"{e['gold'][1]}->{e['pred'][1]}"] += 1
    n_err_sents = sum(bool(e) for e in per_sent)
    auto = {"system": a.system, "sentences": len(sents), "sentences_with_errors": n_err_sents,
            "errors_total": sum(cat_counts.values()),
            "by_category": {c: cat_counts.get(c, 0) for c in CATS},
            "by_category_and_type": {c: {t: by_type[c].get(t, 0) for t in ENTITY_TYPES} for c in CATS},
            "type_confusions": dict(confusion.most_common())}

    out = res / "error_analysis"
    out.mkdir(exist_ok=True)
    (out / f"{a.system}_auto.json").write_text(json.dumps(auto, ensure_ascii=False, indent=1), encoding="utf-8")

    rng = random.Random(a.seed)
    pool = [i for i, e in enumerate(per_sent) if e]
    sample = sorted(rng.sample(pool, min(a.n, len(pool))))
    L = [f"# Error sample: {a.system}", "",
         f"{len(sample)} of {n_err_sents} test sentences with at least one error (random, seed {a.seed}). "
         f"Auto-tags from src/error_analysis.py; verdicts added by hand.", "",
         "Category totals over ALL errors: " + ", ".join(f"{c} {auto['by_category'][c]}" for c in CATS), ""]
    for i in sample:
        L += [f"### test row {i}", f"- sentence: {sents[i]}", f"- gold: {ent_str(golds[i])}",
              f"- pred: {ent_str(preds[i])}"]
        for e in per_sent[i]:
            gtxt = f"gold `{e['gold'][0]}` {e['gold'][1]}" if "gold" in e else ""
            ptxt = f"pred `{e['pred'][0]}` {e['pred'][1]}" if "pred" in e else ""
            L.append(f"  - **{e['cat']}**: " + " vs ".join(x for x in (gtxt, ptxt) if x))
        L += ["- verdict: ", ""]
    (out / f"{a.system}_sample.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(auto, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
