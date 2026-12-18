"""Task 8: build the fine-tuning sets from the noisy training split.

Outputs (data/processed/)
  train_filtered.jsonl    N_TRAIN rows sampled from train rows that pass every rule, labels repaired
  train_unfiltered.jsonl  N_TRAIN rows sampled from ALL train rows (only test overlap removed), raw labels
                          -> the ablation: same size, same sampler, only the cleaning differs
  val_select.jsonl        N_VAL validation rows that pass the same rules (test overlap removed),
                          labels repaired -> used only for checkpoint selection
  val_select_ids.json     their row ids
Reports
  results/cleaning_report.json / .md   funnel (rows removed per rule), fixes, examples per rule

Run:  python src/clean.py
"""
from __future__ import annotations

import collections
import json
import random

from bio import entities_from_bio, to_output_json
from common import ENTITY_TYPES, PROCESSED_DIR, RESULTS_DIR, iter_split, sentence_of
from noise_rules import DROP_RULES, FIX_RULES, check_row, load_or_build_lexicon
import noise_rules as R

N_TRAIN = 15_000
N_VAL = 300
SEED = 42
N_EXAMPLES = 6


def record(split: str, idx: int, toks: list[str], tags: list[str]) -> dict:
    return {"id": f"{split}-{idx}", "source_row": idx, "sentence": sentence_of(toks),
            "tokens": toks, "ner_tags": tags, "output": to_output_json(entities_from_bio(toks, tags))}


class Reservoir:
    """Keep a uniform random sample of k items per key from a stream."""
    def __init__(self, k: int, seed: int = 0):
        self.k, self.rng, self.seen, self.items = k, random.Random(seed), collections.Counter(), collections.defaultdict(list)

    def add(self, key: str, item: dict) -> None:
        self.seen[key] += 1
        if len(self.items[key]) < self.k:
            self.items[key].append(item)
        else:
            j = self.rng.randrange(self.seen[key])
            if j < self.k:
                self.items[key][j] = item


def set_stats(rows: list[dict]) -> dict:
    ents = collections.Counter()
    empty = 0
    for r in rows:
        e = json.loads(r["output"])["entities"]
        empty += not e
        ents.update(x["type"] for x in e)
    n = len(rows)
    return {"rows": n, "entities": {t: ents[t] for t in ENTITY_TYPES}, "entities_per_row": round(sum(ents.values()) / n, 3),
            "rows_without_entities_pct": round(100 * empty / n, 2),
            "mean_tokens": round(sum(len(r["tokens"]) for r in rows) / n, 2)}


def run_split(split: str, exclude: set[int], lex: dict, res: Reservoir | None):
    funnel, fixes, kept, n = collections.Counter(), collections.Counter(), [], 0
    seen: set[str] = set()
    for idx, toks, tags in iter_split(split):
        n += 1
        drop, t2, g2, fx, detail = check_row(idx, toks, tags, lex, exclude, seen)
        if drop:
            funnel[drop] += 1
            if res is not None and drop != "test_overlap":
                res.add(drop, {"row": idx, "sentence": sentence_of(toks),
                               "labels": [(e["text"], e["type"]) for e in entities_from_bio(toks, tags)],
                               "why": detail})
            continue
        kept.append(idx)
        for f in fx:
            fixes[f] += 1
            if res is not None and f != "nfc_normalised":
                res.add(f, {"row": idx, "sentence": sentence_of(toks),
                            "before": [(e["text"], e["type"]) for e in entities_from_bio(toks, tags)],
                            "after": [(e["text"], e["type"]) for e in entities_from_bio(t2, g2)],
                            "why": detail})
        if split == "train" and n % 200_000 == 0:
            print(f"  {split}: {n:,} rows checked", flush=True)
    return n, funnel, fixes, kept


def funnel_table(n: int, funnel: collections.Counter) -> list[dict]:
    rows, left = [], n
    for rule in DROP_RULES:
        left -= funnel[rule]
        rows.append({"rule": rule, "removed": funnel[rule], "remaining": left})
    return rows


def main() -> None:
    overlap = json.loads((PROCESSED_DIR / "test_overlap_ids.json").read_text())
    ex_train, ex_val = set(overlap["train"]), set(overlap["validation"])

    print("lexicon ...", flush=True)
    lex = load_or_build_lexicon(ex_train)

    print("checking train ...", flush=True)
    res = Reservoir(N_EXAMPLES)
    n_train, funnel, fixes, kept = run_split("train", ex_train, lex, res)

    filt_ids = set(random.Random(SEED).sample(kept, N_TRAIN))
    unfilt_pool = [i for i in range(n_train) if i not in ex_train]
    unfilt_ids = set(random.Random(SEED).sample(unfilt_pool, N_TRAIN))

    print("writing train sets ...", flush=True)
    filt_rows, unfilt_rows = [], []
    for idx, toks, tags in iter_split("train"):
        if idx in filt_ids:
            drop, t2, g2, _, _ = check_row(idx, toks, tags, lex, ex_train, None)
            assert drop is None
            filt_rows.append(record("train", idx, t2, g2))
        if idx in unfilt_ids:
            unfilt_rows.append(record("train", idx, toks, tags))

    print("checking validation ...", flush=True)
    n_val, vfunnel, vfixes, vkept = run_split("validation", ex_val, lex, None)
    val_ids = sorted(random.Random(SEED).sample(vkept, N_VAL))
    val_rows = []
    keep = set(val_ids)
    for idx, toks, tags in iter_split("validation"):
        if idx in keep:
            _, t2, g2, _, _ = check_row(idx, toks, tags, lex, ex_val, None)
            val_rows.append(record("validation", idx, t2, g2))

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train_filtered", filt_rows), ("train_unfiltered", unfilt_rows), ("val_select", val_rows)):
        with open(PROCESSED_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (PROCESSED_DIR / "val_select_ids.json").write_text(json.dumps(val_ids))

    report = {
        "params": {"N_TRAIN": N_TRAIN, "N_VAL": N_VAL, "SEED": SEED, "MIN_TOKEN_FREQ": R.MIN_TOKEN_FREQ,
                   "MISSED_RATE": R.MISSED_RATE, "SPURIOUS_RATE": R.SPURIOUS_RATE, "MIN_SPAN_FREQ": R.MIN_SPAN_FREQ,
                   "TYPE_MAJORITY": R.TYPE_MAJORITY, "MIN_TOKENS": R.MIN_TOKENS, "MAX_TOKENS": R.MAX_TOKENS},
        "train_funnel": funnel_table(n_train, funnel),
        "train_fixes_on_kept_rows": {f: fixes[f] for f in FIX_RULES},
        "train_kept": len(kept),
        "validation_funnel": funnel_table(n_val, vfunnel),
        "validation_kept": len(vkept),
        "sets": {"train_filtered": set_stats(filt_rows), "train_unfiltered": set_stats(unfilt_rows),
                 "val_select": set_stats(val_rows)},
        "examples": res.items,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "cleaning_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS_DIR / "cleaning_report.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report).split("## Examples")[0])


def to_markdown(r: dict) -> str:
    out = ["# Cleaning report\n", f"Parameters: `{json.dumps(r['params'])}`\n",
           "## Train funnel (rules applied in this order; a row is counted by the first rule it fails)\n",
           "| Rule | Rows removed | Rows remaining |", "|---|---:|---:|",
           f"| (start) | | {r['train_funnel'][0]['remaining'] + r['train_funnel'][0]['removed']:,} |"]
    out += [f"| {x['rule']} | {x['removed']:,} | {x['remaining']:,} |" for x in r["train_funnel"]]
    out += ["\n## Fixes applied to kept train rows (a row can get several)\n", "| Fix | Rows |", "|---|---:|"]
    out += [f"| {k} | {v:,} |" for k, v in r["train_fixes_on_kept_rows"].items()]
    out += ["\n## Validation funnel\n", "| Rule | Rows removed | Rows remaining |", "|---|---:|---:|"]
    out += [f"| {x['rule']} | {x['removed']:,} | {x['remaining']:,} |" for x in r["validation_funnel"]]
    out += ["\n## Sets written\n", "| Set | Rows | Entities (PER/ORG/LOC) | Entities/row | % rows without entities | Mean tokens |",
            "|---|---:|---|---:|---:|---:|"]
    for k, s in r["sets"].items():
        e = s["entities"]
        out.append(f"| {k} | {s['rows']:,} | {e['PER']}/{e['ORG']}/{e['LOC']} | {s['entities_per_row']} | "
                   f"{s['rows_without_entities_pct']} | {s['mean_tokens']} |")
    out.append("\n## Examples (random sample per rule)\n")
    for rule, items in r["examples"].items():
        out.append(f"### {rule}\n")
        for it in items:
            out.append(f"- row {it['row']}: {it['sentence']}")
            if "labels" in it:
                out.append(f"  - labels: {it['labels']}")
            else:
                out.append(f"  - before: {it['before']}\n  - after: {it['after']}")
            if it.get("why"):
                out.append(f"  - why: {it['why']}")
        out.append("")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
