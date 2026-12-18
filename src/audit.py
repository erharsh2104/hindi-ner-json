"""Task 2: check the dataset card against the data itself.

Streams each split once and writes:
  results/audit.json  - every number below, per split
  results/audit.md    - human-readable tables incl. card-vs-data comparison

Run:  python src/audit.py
"""
from __future__ import annotations

import collections
import json
import unicodedata

import numpy as np

from bio import bio_spans, count_invalid_bio
from common import ENTITY_TYPES, LABELS, RESULTS_DIR, iter_split, norm_text

CARD_ROWS = {"train": 985787, "validation": 13460, "test": 437}  # card's "Data Splits" table, hi row
CARD_EXAMPLE_ANCHOR = "बोरोडिन"  # a rare word from the card's example sentence
CARD_EXAMPLE_IDS = [0, 3, 0, 1, 0, 0, 0, 0, 3, 0, 5, 6, 6, 0, 0, 0, 0]


def script_of(ch: str) -> str:
    if "\u0900" <= ch <= "\u097f":
        return "deva"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return "other"


def audit_split(split: str, keep_examples: bool) -> dict:
    n = 0
    tag_types = collections.Counter()
    tag_counts = collections.Counter()
    len_mismatch = empty_rows = 0
    lengths = []
    ws_tokens = empty_tokens = 0
    ent_counts = collections.Counter()
    ent_len = collections.defaultdict(list)
    rows_no_ent = 0
    invalid_tags = rows_invalid = 0
    rows_latin_heavy = rows_not_nfc = rows_zero_width = 0
    surface = {t: collections.Counter() for t in ENTITY_TYPES}
    card_example_hits = []
    examples_invalid = []

    for idx, toks, tags in iter_split(split):
        n += 1
        for t in tags:
            tag_types[type(t).__name__] += 1
            tag_counts[t] += 1
        if len(toks) != len(tags):
            len_mismatch += 1
            continue
        if not toks:
            empty_rows += 1
            continue
        lengths.append(len(toks))
        ws_tokens += sum(1 for w in toks if any(c.isspace() for c in w))
        empty_tokens += sum(1 for w in toks if w == "")

        tags = [LABELS[t] if isinstance(t, int) else t for t in tags]
        spans = bio_spans(tags)
        if not spans:
            rows_no_ent += 1
        for s, e, typ in spans:
            ent_counts[typ] += 1
            ent_len[typ].append(e - s)
            surface[typ][" ".join(toks[s:e])] += 1
        bad = count_invalid_bio(tags)
        if bad:
            invalid_tags += bad
            rows_invalid += 1
            if keep_examples and len(examples_invalid) < 5:
                examples_invalid.append({"idx": idx, "pairs": list(zip(toks, tags))})

        text = " ".join(toks)
        scripts = collections.Counter(script_of(c) for c in text if c.isalpha() or "\u0900" <= c <= "\u097f")
        letters = scripts["deva"] + scripts["latin"]
        if letters and scripts["latin"] / letters > 0.5:
            rows_latin_heavy += 1
        if unicodedata.normalize("NFC", text) != text:
            rows_not_nfc += 1
        if norm_text(text) != text.strip() and any(c in text for c in "\u200b\u200c\u200d\u2060\ufeff"):
            rows_zero_width += 1
        if CARD_EXAMPLE_ANCHOR in toks:
            card_example_hits.append({"idx": idx, "pairs": list(zip(toks, tags))})

    L = np.array(lengths)
    total_ents = sum(ent_counts.values())
    return {
        "rows": n,
        "rows_in_card": CARD_ROWS[split],
        "tag_value_types": dict(tag_types),
        "tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: str(kv[0]))),
        "rows_len_mismatch": len_mismatch,
        "rows_empty": empty_rows,
        "tokens_per_row": {"mean": round(float(L.mean()), 2), "median": int(np.median(L)),
                           "p5": int(np.percentile(L, 5)), "p95": int(np.percentile(L, 95)),
                           "min": int(L.min()), "max": int(L.max())},
        "tokens_with_whitespace": ws_tokens,
        "empty_tokens": empty_tokens,
        "entities": dict(ent_counts),
        "entities_per_row": round(total_ents / n, 3),
        "entity_share": {t: round(ent_counts[t] / total_ents, 3) for t in ENTITY_TYPES},
        "mean_entity_len_tokens": {t: round(float(np.mean(ent_len[t])), 2) for t in ENTITY_TYPES},
        "rows_without_entities": rows_no_ent,
        "rows_without_entities_pct": round(100 * rows_no_ent / n, 2),
        "invalid_bio_tags": invalid_tags,
        "rows_with_invalid_bio": rows_invalid,
        "rows_with_invalid_bio_pct": round(100 * rows_invalid / n, 3),
        "rows_latin_heavy": rows_latin_heavy,
        "rows_not_nfc": rows_not_nfc,
        "rows_with_zero_width_chars": rows_zero_width,
        "distinct_surface_forms": {t: len(surface[t]) for t in ENTITY_TYPES},
        "top_surface_forms": {t: surface[t].most_common(15) for t in ENTITY_TYPES},
        "card_example_hits": card_example_hits[:3],
        "examples_invalid_bio": examples_invalid,
    }


def card_vs_data(stats: dict) -> list[tuple[str, str, str]]:
    """(claim on the card / loader, what the data shows, verdict)."""
    rows = []
    for split in ("train", "validation", "test"):
        c, m = CARD_ROWS[split], stats[split]["rows"]
        rows.append((f"hi {split} rows = {c:,}", f"{m:,}", "MATCH" if c == m else "MISMATCH"))
    types = set().union(*(stats[s]["tag_value_types"] for s in stats))
    rows.append(("`ner` holds integer ids (card example: `'ner': [0, 3, 0, 1, ...]`)",
                 f"raw files hold {sorted(types)} values, e.g. 'B-LOC'",
                 "MISMATCH" if types != {"int"} else "MATCH"))
    rows.append(("Fields are `words` / `ner` (card)", "loader script renames them to `tokens` / `ner_tags`",
                 "MISMATCH (naming)"))
    # Label order: under the loader's order, id 3 = B-ORG and id 5 = B-LOC.
    hit = next((h for s in stats for h in stats[s]["card_example_hits"]), None)
    if hit:
        data_tags = [t for _, t in hit["pairs"]]
        under_loader = [LABELS[i] for i in CARD_EXAMPLE_IDS]
        rows.append(("Card example ids under the loader's label order "
                     f"{LABELS}: {under_loader}",
                     f"same sentence in data (row {hit['idx']}): {data_tags}",
                     "MATCH" if data_tags == under_loader else "MISMATCH"))
    else:
        rows.append(("Card example ids [0,3,0,1,...,3,0,5,6,6,...] under loader order "
                     "make वाशिंगटन=B-ORG and रूसी व्यापार संघ=B-LOC I-LOC I-LOC",
                     "example sentence not found in hi data; the assignment itself labels वाशिंगटन LOC "
                     "and रूसी व्यापार संघ ORG, i.e. the card example uses a different id order",
                     "MISMATCH (card example vs loader label order)"))
    rows.append(("Licence CC0 (card YAML + licence section)",
                 "loader script naamapadam.py sets _LICENSE = 'CC BY-NC 4.0'", "MISMATCH"))
    rows.append(("Usage: `load_dataset('ai4bharat/naamapadam')`",
                 "needs a config name ('hi'), and the repo is script-based (naamapadam.py), "
                 "which `datasets>=4` refuses to run", "MISMATCH (instructions out of date)"))
    rows.append(("Data Splits table: '(to be updated, see paper for correct numbers)'",
                 "card itself flags its numbers as unreliable", "NOTE"))
    rows.append(("Manually labelled test set for '8 Indic languages'",
                 "same card's table lists test rows for all 11 languages", "MISMATCH (internal)"))
    return rows


def to_markdown(stats: dict, cmp_rows) -> str:
    out = ["# Naamapadam (hi): dataset card vs data\n", "## Card / loader claims vs measured\n",
           "| Claim | Measured | Verdict |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in cmp_rows]
    out += ["\n## Per-split statistics\n", "| Metric | train | validation | test |", "|---|---|---|---|"]
    keys = ["rows", "rows_len_mismatch", "rows_empty", "entities_per_row", "rows_without_entities_pct",
            "rows_with_invalid_bio", "rows_with_invalid_bio_pct", "rows_latin_heavy", "rows_not_nfc",
            "rows_with_zero_width_chars", "tokens_with_whitespace", "empty_tokens"]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(str(stats[s][k]) for s in ("train", "validation", "test")) + " |")
    for k in ("tokens_per_row", "entities", "entity_share", "mean_entity_len_tokens", "distinct_surface_forms"):
        out.append(f"| {k} | " + " | ".join(json.dumps(stats[s][k], ensure_ascii=False)
                                            for s in ("train", "validation", "test")) + " |")
    out.append("\n## Most frequent entity strings\n")
    for s in ("train", "test"):
        for t in ENTITY_TYPES:
            top = ", ".join(f"{w} ({c})" for w, c in stats[s]["top_surface_forms"][t][:10])
            out.append(f"- **{s} {t}**: {top}")
    return "\n".join(out) + "\n"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    stats = {}
    for split in ("test", "validation", "train"):
        print(f"auditing {split} ...", flush=True)
        stats[split] = audit_split(split, keep_examples=True)
    cmp_rows = card_vs_data(stats)
    (RESULTS_DIR / "audit.json").write_text(json.dumps({"splits": stats, "card_vs_data": cmp_rows},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(stats, cmp_rows)
    (RESULTS_DIR / "audit.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
