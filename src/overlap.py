"""Task 3: duplicates within splits and overlap across train / validation / test.

Two levels of matching, both on `dedup_key` (NFC, zero-width removed, punctuation
removed, case-folded, whitespace collapsed):

1. Exact: identical keys. Checked for every pair of splits and within each split.
2. Near-duplicate (only against test, because that is what leakage rules are about),
   on word trigrams. For a test row T and another row R let s = |G(T) & G(R)|.
   Reading ~40 sampled pairs showed that 1-2 shared trigrams are stock phrases
   ("... ने कहा ,") and 3-5 shared trigrams are mostly *different* sentences built on
   the same news template, while >= 6 shared trigrams are the same sentence lightly edited.
   So we use two definitions:
     BROAD  (used to EXCLUDE rows):  s >= 3 and max(s/|G(T)|, s/|G(R)|) >= 0.5,
                                     or every trigram of T occurs in R (T sits inside R).
     STRICT (used to REPORT the size of the leak):  s >= 6 and s/|G(T)| >= 0.5.
   Excluding is deliberately generous: a false exclusion costs one row out of ~1M,
   a missed one breaks the "never train on test" rule.
   Rows with fewer than 3 words have no trigrams and are matched exactly only.

Outputs
  results/overlap.json              counts + examples
  results/overlap_candidates.jsonl  every (row, test row) pair with containment >= 0.3, for reading
  data/processed/test_overlap_ids.json  train/validation row ids to EXCLUDE (exact or BROAD)

Run:  python src/overlap.py
"""
from __future__ import annotations

import collections
import json

from common import PROCESSED_DIR, RESULTS_DIR, dedup_key, iter_split, sentence_of

N = 3
REPORT_FROM = 0.3        # dump weaker candidates too, so the rules can be checked by eye
BUCKETS = (0.3, 0.5, 0.7, 0.9, 1.0001)


def grams(key: str) -> set[tuple[str, ...]]:
    t = key.split()
    return {tuple(t[i:i + N]) for i in range(len(t) - N + 1)}


def is_broad(shared: int, g_test: int, g_row: int) -> bool:
    return (shared >= 3 and max(shared / g_test, shared / g_row) >= 0.5) or shared == g_test


def is_strict(shared: int, g_test: int, g_row: int) -> bool:
    return shared >= 6 and shared / g_test >= 0.5


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ---- test & validation fit in memory
    test = {i: (toks, dedup_key(toks)) for i, toks, _ in iter_split("test")}
    val = {i: (toks, dedup_key(toks)) for i, toks, _ in iter_split("validation")}

    test_key_to_ids = collections.defaultdict(list)
    for i, (_, k) in test.items():
        test_key_to_ids[k].append(i)
    val_key_to_ids = collections.defaultdict(list)
    for i, (_, k) in val.items():
        val_key_to_ids[k].append(i)

    test_grams = {i: grams(k) for i, (_, k) in test.items()}
    index = collections.defaultdict(list)      # trigram -> test row ids
    for i, g in test_grams.items():
        for x in g:
            index[x].append(i)

    def within_split(key_to_ids: dict) -> dict:
        nonempty = {k: v for k, v in key_to_ids.items() if k}
        return {"rows": sum(len(v) for v in key_to_ids.values()),
                "empty_rows": len(key_to_ids.get("", [])),
                "distinct_nonempty": len(nonempty),
                "duplicate_rows (beyond first copy)": sum(len(v) - 1 for v in nonempty.values()),
                "keys_with_copies": sum(1 for v in nonempty.values() if len(v) > 1)}

    def near_matches(row_id, key):
        g = grams(key)
        if not g:
            return []
        hits = collections.Counter()
        for x in g:
            for ti in index.get(x, ()):
                hits[ti] += 1
        out = []
        for ti, c in hits.items():
            gt = len(test_grams[ti])
            score = max(c / gt, c / len(g))
            if score >= REPORT_FROM:
                out.append((ti, round(score, 3), c, gt, len(g)))
        return out

    exclude = {"train": set(), "validation": set()}
    exact_hits = {"train": collections.defaultdict(list), "validation": collections.defaultdict(list)}
    near_best = {"train": {}, "validation": {}}   # row_id -> (test_id, score): best containment
    broad = {"train": set(), "validation": set()}   # (row_id, test_id) pairs, non-exact
    strict = {"train": set(), "validation": set()}
    candidates = []
    stats = {}

    def handle(split, row_id, key):
        if key and key in test_key_to_ids:
            exact_hits[split][key].append(row_id)
            exclude[split].add(row_id)
            return
        for ti, sc, c, gt, gr in near_matches(row_id, key):
            candidates.append((split, row_id, ti, sc, c, gt, gr))
            if sc > near_best[split].get(row_id, (None, 0))[1]:
                near_best[split][row_id] = (ti, sc)
            if is_broad(c, gt, gr):
                broad[split].add((row_id, ti))
                exclude[split].add(row_id)
            if is_strict(c, gt, gr):
                strict[split].add((row_id, ti))

    # ---- validation vs test
    for i, (toks, k) in val.items():
        handle("validation", i, k)

    # ---- train (streamed): vs test, vs validation, and within-train duplicates
    train_counts = collections.Counter()
    train_in_val = 0
    n_train = 0
    for i, toks, _ in iter_split("train"):
        n_train += 1
        k = dedup_key(toks)
        train_counts[hash(k)] += 1
        if k and k in val_key_to_ids:
            train_in_val += 1
        handle("train", i, k)
        if n_train % 200000 == 0:
            print(f"  train rows scanned: {n_train:,}", flush=True)

    stats["within_split"] = {
        "test": within_split(test_key_to_ids),
        "validation": within_split(val_key_to_ids),
        "train": {"rows": n_train, "distinct_keys": len(train_counts),
                  "duplicate_rows (beyond first copy)": sum(c - 1 for c in train_counts.values()),
                  "keys_with_copies": sum(1 for c in train_counts.values() if c > 1)},
    }

    test_ids_in = {s: sorted({ti for k in exact_hits[s] for ti in test_key_to_ids[k]}) for s in exact_hits}
    stats["exact_cross_split"] = {
        "train rows whose sentence is in test": sum(len(v) for v in exact_hits["train"].values()),
        "test rows that also occur in train": len(test_ids_in["train"]),
        "validation rows whose sentence is in test": sum(len(v) for v in exact_hits["validation"].values()),
        "test rows that also occur in validation": len(test_ids_in["validation"]),
        "train rows whose sentence is in validation": train_in_val,
        "validation rows that also occur in train": None,  # filled below
    }

    # validation rows found in train (needs a second, cheap pass over the hash counter)
    val_in_train = sum(1 for _, (_, k) in val.items() if k and train_counts[hash(k)] > 0)
    stats["exact_cross_split"]["validation rows that also occur in train"] = val_in_train

    def bucketise(split):
        counts = collections.Counter()
        for _, sc in near_best[split].values():
            for lo, hi in zip(BUCKETS, BUCKETS[1:]):
                if lo <= sc < hi:
                    counts[f"[{lo}, {min(hi, 1.0)}]"] += 1
        return dict(sorted(counts.items()))

    def summarise(pairs):
        return {s: {"rows": len({r for r, _ in pairs[s]}), "test rows hit": len({t for _, t in pairs[s]})}
                for s in pairs}

    stats["near_duplicate_vs_test (non-exact)"] = {
        "rows by best containment score": {s: bucketise(s) for s in near_best},
        "BROAD (excluded)": summarise(broad),
        "STRICT (same sentence, lightly edited)": summarise(strict),
    }
    leaked_test = ({t for s in exact_hits for k in exact_hits[s] for t in test_key_to_ids[k]}
                   | {t for s in strict for _, t in strict[s]})
    stats["test rows with an exact or STRICT near-duplicate in train/validation"] = len(leaked_test)
    stats["excluded_for_test_overlap (exact + BROAD)"] = {s: len(v) for s, v in exclude.items()}

    # examples for the report: a few STRICT pairs
    stats["examples_strict"] = [
        {"split": s, "row": ri, "test_row": ti, "shared_trigrams": c, "test": sentence_of(test[ti][0])}
        for s, ri, ti, sc, c, gt, gr in candidates if is_strict(c, gt, gr)][:6]

    (RESULTS_DIR / "overlap.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(RESULTS_DIR / "overlap_candidates.jsonl", "w", encoding="utf-8") as f:
        for s, ri, ti, sc, c, gt, gr in candidates:
            f.write(json.dumps({"split": s, "row": ri, "test_row": ti, "score": sc, "shared": c,
                                "test_trigrams": gt, "row_trigrams": gr,
                                "broad": is_broad(c, gt, gr), "strict": is_strict(c, gt, gr)}) + "\n")
    (PROCESSED_DIR / "test_overlap_ids.json").write_text(
        json.dumps({s: sorted(v) for s, v in exclude.items()}), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "examples_strict"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
