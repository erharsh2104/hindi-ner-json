"""Shared paths, data loading and text normalisation.

The raw data is read straight from the official zip on the Hugging Face Hub
(data/hi_IndicNER_v1.0.zip in ai4bharat/naamapadam). We do NOT use
`datasets.load_dataset`, because the repo ships a loading script
(naamapadam.py) and `datasets>=4` no longer runs loading scripts.
Row order is the file order, which is also the order the official loader uses,
so our row index == the HF dataset index.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

ZIP_URL = ("https://huggingface.co/datasets/ai4bharat/naamapadam/"
           "resolve/main/data/hi_IndicNER_v1.0.zip")
SPLIT_FILES = {"train": "hi_train.json", "validation": "hi_val.json", "test": "hi_test.json"}

ENTITY_TYPES = ("PER", "ORG", "LOC")
# Label order declared by the official loader script (ClassLabel names).
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def ensure_raw() -> None:
    """Download and extract the Hindi zip if the json files are missing."""
    if all((RAW_DIR / f).exists() for f in SPLIT_FILES.values()):
        return
    import urllib.request
    import zipfile
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zpath = RAW_DIR / "hi_IndicNER_v1.0.zip"
    if not zpath.exists():
        print(f"downloading {ZIP_URL}")
        urllib.request.urlretrieve(ZIP_URL, zpath)
    zipfile.ZipFile(zpath).extractall(RAW_DIR)


def iter_split(split: str) -> Iterator[tuple[int, list[str], list[str]]]:
    """Yield (row_idx, tokens, tags) one row at a time (train is ~1M rows, so we stream)."""
    ensure_raw()
    with open(RAW_DIR / SPLIT_FILES[split], encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            yield i, row["words"], row["ner"]


def load_split(split: str) -> list[tuple[int, list[str], list[str]]]:
    """Load a whole split into memory. Fine for validation/test, avoid for train."""
    return list(iter_split(split))


def sentence_of(tokens: list[str]) -> str:
    """The sentence the model sees: tokens joined by single spaces."""
    return " ".join(tokens)


# ---------------------------------------------------------------- normalisation
# Zero-width characters that change bytes but not what a reader sees.
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_SPACES = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """Unicode NFC, drop zero-width chars, collapse whitespace, strip."""
    s = unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH)
    return _SPACES.sub(" ", s).strip()


def _is_punct(ch: str) -> bool:
    # Unicode categories P* (punctuation) and S* (symbols), plus Devanagari danda/double danda.
    return unicodedata.category(ch)[0] in "PS" or ch in "\u0964\u0965"


def strip_edge_punct(s: str) -> str:
    """Remove punctuation/symbols at both ends (used when matching entity strings)."""
    i, j = 0, len(s)
    while i < j and (_is_punct(s[i]) or s[i].isspace()):
        i += 1
    while j > i and (_is_punct(s[j - 1]) or s[j - 1].isspace()):
        j -= 1
    return s[i:j]


def dedup_key(tokens: list[str]) -> str:
    """Key for duplicate/overlap detection: normalised text, punctuation removed, case-folded.

    Two rows with the same key read as the same sentence to a human
    (differences only in spacing, punctuation, zero-width chars or Latin case).
    """
    s = norm_text(" ".join(tokens)).casefold()
    s = "".join(" " if _is_punct(ch) else ch for ch in s)
    return _SPACES.sub(" ", s).strip()
