"""Final guard: check any jsonl file of sentences against the test split.

Uses the same matching as src/overlap.py: exact match on the normalised key, and the BROAD and
STRICT word-trigram near-duplicate rules. Exits with status 1 if anything matches.

Run:  python src/leakage_check.py data/processed/train_filtered.jsonl data/processed/val_select.jsonl ...
"""
from __future__ import annotations

import collections
import json
import sys

from common import dedup_key, iter_split
from overlap import grams, is_broad, is_strict


def check(path: str, test_keys: set[str], test_grams: dict, index: dict) -> dict:
    exact = broad = strict = n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            k = dedup_key(r["tokens"])
            if k and k in test_keys:
                exact += 1
                continue
            g = grams(k)
            hits = collections.Counter(ti for x in g for ti in index.get(x, ()))
            b = s = False
            for ti, c in hits.items():
                b |= is_broad(c, len(test_grams[ti]), len(g))
                s |= is_strict(c, len(test_grams[ti]), len(g))
            broad += b
            strict += s
    return {"file": path, "rows": n, "exact_test_matches": exact, "broad_near_dups": broad, "strict_near_dups": strict}


def main() -> None:
    test = [(i, dedup_key(t)) for i, t, _ in iter_split("test")]
    test_keys = {k for _, k in test if k}
    test_grams = {i: grams(k) for i, k in test}
    index = collections.defaultdict(list)
    for i, g in test_grams.items():
        for x in g:
            index[x].append(i)
    bad = False
    for path in sys.argv[1:]:
        res = check(path, test_keys, test_grams, index)
        print(json.dumps(res, ensure_ascii=False))
        bad |= bool(res["exact_test_matches"] or res["broad_near_dups"])
    print("LEAKAGE FOUND" if bad else "OK: no exact or near-duplicate test sentences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
