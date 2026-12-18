"""Tasks 7-8: detectors for the label errors of projected (machine-made) NER labels.

The labels were made by tagging the English side of a parallel corpus and projecting the
tags onto Hindi through word alignment. That process produces characteristic errors; each
rule below targets one of them. Rules use a LEXICON built from the whole training split
(minus rows that overlap test): for every token, how often it is inside an entity, and for
every entity string, how often it gets each type. Averaging over ~1M projections washes
out alignment noise that any single row has.

Each rule is either a FIX (labels are repaired, row kept) or a DROP (row removed).
Conventions we repair towards are the ones the human-labelled test split follows
(measured, see DECISIONS.md): titles outside PER spans, no postpositions at span edges.
"""
from __future__ import annotations

import collections
import pickle
import unicodedata

from bio import bio_spans, count_invalid_bio
from common import PROCESSED_DIR, ROOT, dedup_key, iter_split

INTERIM = ROOT / "data" / "interim"

# Hindi postpositions, conjunctions, auxiliaries and punctuation that never begin or end a name.
EDGE_WORDS = {"का", "की", "के", "को", "में", "से", "ने", "पर", "तक", "लिए", "द्वारा", "और", "व", "एवं",
              "या", "है", "हैं", "था", "थी", "थे", "भी", "ही", "तो", "कि", ",", ".", "।", ":", ";", "!",
              "?", "'", '"', "-", "–", "—"}
# Words that cannot sit *inside* a name: verbs/auxiliaries, case markers of clauses, pronouns.
# A span containing one has run past the entity into the clause ("... जिम्मेदारी ली है , हालांकि सरकार").
INSIDE_BAD = {"ने", "है", "हैं", "था", "थी", "थे", "को", "से", "में", "पर", "कि", "जो", "यह", "वह", "ली",
              "किया", "गया", "गई", "गए", "कहा", "करने", "करते", "रहे", "रही", "हुए", "हुई"}
# Titles and roles that the test convention keeps OUTSIDE person names.
TITLES = {"श्री", "श्रीमती", "सुश्री", "डॉ", "डॉ.", "डॉक्टर", "प्रो", "प्रोफेसर", "प्रधानमंत्री", "मुख्यमंत्री",
          "मंत्री", "राष्ट्रपति", "उपराष्ट्रपति", "राज्यपाल", "न्यायमूर्ति", "जस्टिस", "जज", "सांसद", "विधायक",
          "मेजर", "कर्नल", "जनरल", "कैप्टन", "कप्तान", "पूर्व", "अध्यक्ष", "नेता", "पीएम", "सीएम", "मिस्टर",
          "स्वर्गीय", "केंद्रीय", "केन्द्रीय"}

# Thresholds (chosen by reading flagged examples; see results/cleaning_report.md)
MIN_TOKEN_FREQ = 50        # token must be seen this often before we trust its entity rate
MISSED_RATE = 0.85         # a token inside an entity >= 85% of the time, tagged O here -> missed entity
SPURIOUS_RATE = 0.05       # a single-token entity whose token is an entity <= 5% of the time -> spurious
MIN_SPAN_FREQ = 20         # entity string must be seen this often before we trust its majority type
TYPE_MAJORITY = 0.90       # majority type share above which a disagreeing occurrence is called an error
# Length: test has 1-2 token rows (2%) and >60 token rows (1.4%), so we only drop empty rows.
MIN_TOKENS, MAX_TOKENS = 1, 100
# Inside a PER span these mean two names were merged into one ("राम और श्याम").
# Not applied to ORG/LOC, whose real names contain them ("स्वास्थ्य और परिवार कल्याण मंत्रालय").
PER_JOINERS = {"और", "तथा", "एवं", ","}


# ------------------------------------------------------------------ lexicon
def build_lexicon(exclude: set[int]) -> dict:
    """One pass over train: token -> [count outside entities, count inside], span -> Counter(type)."""
    tok = collections.defaultdict(lambda: [0, 0])
    span = collections.defaultdict(collections.Counter)
    for idx, toks, tags in iter_split("train"):
        if idx in exclude:
            continue
        inside = [False] * len(toks)
        for s, e, t in bio_spans(tags):
            span[" ".join(toks[s:e])][t] += 1
            for k in range(s, e):
                inside[k] = True
        for w, ins in zip(toks, inside):
            tok[w][ins] += 1
    return {"token": dict(tok), "span": {k: dict(v) for k, v in span.items()}}


def load_or_build_lexicon(exclude: set[int]) -> dict:
    path = INTERIM / "lexicon.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    INTERIM.mkdir(parents=True, exist_ok=True)
    lex = build_lexicon(exclude)
    path.write_bytes(pickle.dumps(lex))
    return lex


def entity_rate(lex: dict, w: str) -> tuple[float, int]:
    o, i = lex["token"].get(w, (0, 0))
    n = o + i
    return (i / n if n else 0.0), n


def majority_type(lex: dict, surface: str) -> tuple[str | None, float, int]:
    c = lex["span"].get(surface)
    if not c:
        return None, 0.0, 0
    n = sum(c.values())
    t, k = max(c.items(), key=lambda kv: kv[1])
    return t, k / n, n


# ------------------------------------------------------------------ helpers
def spans_to_tags(n: int, spans: list[tuple[int, int, str]]) -> list[str]:
    tags = ["O"] * n
    for s, e, t in spans:
        tags[s] = f"B-{t}"
        for k in range(s + 1, e):
            tags[k] = f"I-{t}"
    return tags


def _balanced(toks: list[str]) -> bool:
    return toks.count("(") == toks.count(")")


def _trim(toks: list[str], s: int, e: int, typ: str) -> tuple[int, int]:
    """Shrink a span past edge function words / unbalanced brackets, and (PER) leading titles."""
    changed = True
    while changed and s < e:
        changed = False
        if toks[s] in EDGE_WORDS or (toks[s] == "(" and not _balanced(toks[s:e])) or toks[s] == ")":
            s += 1; changed = True
        elif toks[e - 1] in EDGE_WORDS or (toks[e - 1] == ")" and not _balanced(toks[s:e])) or toks[e - 1] == "(":
            e -= 1; changed = True
        elif typ == "PER" and toks[s] in TITLES and e - s > 1:
            s += 1; changed = True
    return s, e


# ------------------------------------------------------------------ rules
DROP_RULES = ["test_overlap", "too_short_or_long", "latin_heavy", "duplicate", "invalid_bio",
              "runaway_span", "spurious_entity", "missed_entity", "type_conflict"]
FIX_RULES = ["nfc_normalised", "edge_word_or_title_trimmed", "function_word_entity_removed",
             "title_only_per_removed"]


def check_row(idx: int, toks: list[str], tags: list[str], lex: dict, test_overlap: set[int],
              seen: set[str] | None) -> tuple[str | None, list[str], list[str], list[str], str]:
    """Apply all rules to one row, in the order of DROP_RULES (first failing rule wins).

    Returns (drop_rule or None, fixed_tokens, fixed_tags, fixes_applied, detail).
    `seen` holds dedup keys of rows kept so far (pass None to skip duplicate checking).
    """
    if idx in test_overlap:
        return "test_overlap", toks, tags, [], ""
    if not (MIN_TOKENS <= len(toks) <= MAX_TOKENS):
        return "too_short_or_long", toks, tags, [], f"{len(toks)} tokens"
    text = " ".join(toks)
    deva = sum("\u0900" <= c <= "\u097f" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    if deva + latin == 0 or latin / (deva + latin) > 0.5:
        return "latin_heavy", toks, tags, [], ""
    key = dedup_key(toks)
    if seen is not None and key in seen:
        return "duplicate", toks, tags, [], ""

    fixes = []
    nfc = [unicodedata.normalize("NFC", w) for w in toks]
    if nfc != toks:
        toks = nfc
        fixes.append("nfc_normalised")
    # Malformed BIO: reading showed these rows are badly aligned throughout, so repairing the tags
    # still leaves garbage spans ("मुलायम सिंह के बेटे और उत्तर" PER). Only 0.4% of rows: drop.
    if count_invalid_bio(tags):
        return "invalid_bio", toks, tags, [], ""

    spans = bio_spans(tags)
    for s, e, t in spans:
        bad = [w for w in toks[s + 1:e - 1] if w in INSIDE_BAD or (t == "PER" and w in PER_JOINERS)]
        if bad:
            return "runaway_span", toks, tags, [], f"{t} span '{' '.join(toks[s:e])}' contains '{bad[0]}'"

    new_spans = []
    for s, e, t in spans:
        s2, e2 = _trim(toks, s, e, t)
        if s2 >= e2:                                   # the "entity" was only function words
            fixes.append("function_word_entity_removed")
            continue
        if t == "PER" and all(w in TITLES for w in toks[s2:e2]):   # "राष्ट्रपति" alone tagged PER
            fixes.append("title_only_per_removed")
            continue
        if (s2, e2) != (s, e):
            fixes.append("edge_word_or_title_trimmed")
        new_spans.append((s2, e2, t))

    # spurious single-token entities: a word that is almost never part of a name
    for s, e, t in new_spans:
        if e - s == 1:
            rate, n = entity_rate(lex, toks[s])
            if n >= MIN_TOKEN_FREQ and rate <= SPURIOUS_RATE:
                return "spurious_entity", toks, tags, [], f"'{toks[s]}' tagged {t}; entity rate {rate:.3f} over {n}"

    # missed entities: a word that is nearly always part of a name, tagged O here
    inside = set()
    for s, e, _ in new_spans:
        inside.update(range(s, e))
    for k, w in enumerate(toks):
        if k in inside or w in EDGE_WORDS or w in TITLES:
            continue
        rate, n = entity_rate(lex, w)
        if n >= MIN_TOKEN_FREQ and rate >= MISSED_RATE:
            return "missed_entity", toks, tags, [], f"'{w}' tagged O; entity rate {rate:.3f} over {n}"

    # Type disagreeing with a strong corpus majority. We DROP rather than relabel: reading examples
    # showed relabelling also "fixes" correct context-dependent types (हसन, कर्नाटक = LOC, majority PER).
    for s, e, t in new_spans:
        surface = " ".join(toks[s:e])
        maj, share, n = majority_type(lex, surface)
        if maj and maj != t and n >= MIN_SPAN_FREQ and share >= TYPE_MAJORITY:
            return "type_conflict", toks, tags, [], f"'{surface}' tagged {t}; {maj} in {share:.2f} of {n}"

    if seen is not None:
        seen.add(key)
    return None, toks, spans_to_tags(len(toks), new_spans), sorted(set(fixes)), ""
