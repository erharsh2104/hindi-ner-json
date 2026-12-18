"""BIO tags -> entity spans -> the required JSON output.

Policy for malformed BIO (an I-X tag that does not follow B-X or I-X):
we treat it as the start of a new X entity. This is the conlleval / seqeval
default, so gold entity counts match what standard NER tooling reports.
How often it happens is counted separately by `count_invalid_bio`.
"""
from __future__ import annotations

import json

from common import ENTITY_TYPES


def bio_spans(tags: list[str]) -> list[tuple[int, int, str]]:
    """Return (start, end_exclusive, type) for every entity in a BIO sequence."""
    spans: list[tuple[int, int, str]] = []
    start, cur = 0, None
    for i, tag in enumerate(tags):
        if tag == "O":
            if cur is not None:
                spans.append((start, i, cur))
                cur = None
            continue
        prefix, typ = tag.split("-", 1)
        # A new entity starts on B-, or on an I- whose type differs from the open entity
        # (this also covers an I- right after O: cur is None, so cur != typ).
        if prefix == "B" or cur != typ:
            if cur is not None:
                spans.append((start, i, cur))
            start, cur = i, typ
    if cur is not None:
        spans.append((start, len(tags), cur))
    return spans


def count_invalid_bio(tags: list[str]) -> int:
    """Number of I-X tags whose previous tag is not B-X or I-X."""
    bad, prev = 0, "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            bad += 1
        prev = tag
    return bad


def entities_from_bio(tokens: list[str], tags: list[str]) -> list[dict]:
    """Entities in sentence order; text is the tokens joined by spaces (as in the input sentence)."""
    return [{"text": " ".join(tokens[s:e]), "type": t} for s, e, t in bio_spans(tags)
            if t in ENTITY_TYPES]


def to_output_json(entities: list[dict]) -> str:
    """Serialise exactly as the task requires: {"entities": [{"text": ..., "type": ...}]}."""
    return json.dumps({"entities": [{"text": e["text"], "type": e["type"]} for e in entities]},
                      ensure_ascii=False)
