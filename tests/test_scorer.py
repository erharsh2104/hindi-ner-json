import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bio import bio_spans, count_invalid_bio, entities_from_bio, to_output_json  # noqa: E402
from scorer import aggregate, parse_output, sentence_counts  # noqa: E402

CARD_TOKENS = ['उन्हेनें', 'शिकांगों', 'में', 'बोरोडिन', 'की', 'पत्नी', 'को', 'तथा', 'वाशिंगटन', 'में',
               'रूसी', 'व्यापार', 'संघ', 'को', 'पैसे', 'भेजे', '।']
CARD_TAGS = ['O', 'B-LOC', 'O', 'B-PER', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'B-ORG', 'I-ORG', 'I-ORG',
             'O', 'O', 'O', 'O']


# ------------------------------------------------------------------ BIO
def test_bio_spans_basic():
    assert bio_spans(CARD_TAGS) == [(1, 2, "LOC"), (3, 4, "PER"), (8, 9, "LOC"), (10, 13, "ORG")]


def test_bio_orphan_i_starts_entity():
    assert bio_spans(["O", "I-PER", "I-PER", "O"]) == [(1, 3, "PER")]
    assert count_invalid_bio(["O", "I-PER", "I-PER", "O"]) == 1


def test_bio_type_switch_splits():
    assert bio_spans(["B-PER", "I-ORG"]) == [(0, 1, "PER"), (1, 2, "ORG")]
    assert count_invalid_bio(["B-PER", "I-ORG"]) == 1


def test_entity_at_end_and_adjacent_b():
    assert bio_spans(["B-LOC", "B-LOC", "I-LOC"]) == [(0, 1, "LOC"), (1, 3, "LOC")]


def test_to_output_json_matches_task_format():
    ents = entities_from_bio(CARD_TOKENS, CARD_TAGS)
    out = json.loads(to_output_json(ents))
    assert out == {"entities": [{"text": "शिकांगों", "type": "LOC"}, {"text": "बोरोडिन", "type": "PER"},
                                {"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]}
    assert to_output_json([]) == '{"entities": []}'


# ------------------------------------------------------------------ parsing
def test_parse_strict_valid_and_empty():
    assert parse_output('{"entities": []}') == []
    assert parse_output(' {"entities": [{"text": "भारत", "type": "LOC"}]}\n') == [{"text": "भारत", "type": "LOC"}]


def test_parse_strict_rejects():
    assert parse_output("not json") is None
    assert parse_output('{"entities": [{"text": "भारत", "type": "COUNTRY"}]}') is None   # bad type
    assert parse_output('{"entities": [{"text": "भारत"}]}') is None                       # missing key
    assert parse_output('{"entities": [], "extra": 1}') is None                            # extra key
    assert parse_output('{"entities": [{"text": "", "type": "LOC"}]}') is None             # empty text
    assert parse_output('```json\n{"entities": []}\n```') is None                          # fenced


def test_parse_lenient_accepts_fence_and_trailing_text():
    assert parse_output('```json\n{"entities": []}\n```', "lenient") == []
    assert parse_output('Here: {"entities": [{"text": "a}b", "type": "PER"}]} done', "lenient") == \
        [{"text": "a}b", "type": "PER"}]


def test_parse_lenient_salvages_valid_items():
    raw = '{"entities": [{"text": "अहमद पटेल", "type": "PER"}, {"text": "2017", "type": "DATE"}, {"text": ""}]}'
    assert parse_output(raw) is None                                   # strict: whole output invalid
    assert parse_output(raw, "lenient") == [{"text": "अहमद पटेल", "type": "PER"}]
    assert parse_output('{"foo": []}', "lenient") is None              # no entities list at all


def test_invalid_reasons():
    from scorer import invalid_reason
    assert invalid_reason('{"entities": []}') is None
    assert invalid_reason('```json\n{"entities": []}\n```') == "fenced"
    assert invalid_reason('{"entities": [{"text": "x", "type": "DATE"}]}') == "unknown_type"
    assert invalid_reason('nope') == "not_json"
    assert invalid_reason('{"ents": []}') == "wrong_schema"


# ------------------------------------------------------------------ matching
def _f1(golds, preds):
    return aggregate([sentence_counts(g, p) for g, p in zip(golds, preds)])["overall_micro"]


def test_gold_vs_gold_is_perfect():
    g = [entities_from_bio(CARD_TOKENS, CARD_TAGS)]
    assert _f1(g, g)["f1"] == 1.0


def test_invalid_output_counts_as_no_prediction():
    g = [entities_from_bio(CARD_TOKENS, CARD_TAGS)]
    m = _f1(g, [None])
    assert (m["tp"], m["fp"], m["fn"], m["f1"]) == (0, 0, 4, 0.0)


def test_duplicates_are_capped_by_gold_count():
    gold = [{"text": "भारत", "type": "LOC"}] * 2
    pred = [{"text": "भारत", "type": "LOC"}] * 3
    c = sentence_counts(gold, pred)["LOC"]
    assert (c["tp"], c["fp"], c["fn"]) == (2, 1, 0)


def test_normalisation_edge_punct_and_spaces():
    gold = [{"text": "रूसी व्यापार संघ", "type": "ORG"}]
    pred = [{"text": " रूसी  व्यापार संघ, ", "type": "ORG"}]
    assert sentence_counts(gold, pred)["ORG"]["tp"] == 1


def test_wrong_type_is_fp_and_fn():
    c = sentence_counts([{"text": "भारत", "type": "LOC"}], [{"text": "भारत", "type": "ORG"}])
    assert (c["LOC"]["fn"], c["ORG"]["fp"], c["LOC"]["tp"]) == (1, 1, 0)


def test_partial_span_is_not_a_match():
    c = sentence_counts([{"text": "नरेंद्र मोदी", "type": "PER"}], [{"text": "मोदी", "type": "PER"}])["PER"]
    assert (c["tp"], c["fp"], c["fn"]) == (0, 1, 1)


def test_empty_sentence_no_effect():
    m = _f1([[], [{"text": "भारत", "type": "LOC"}]], [[], [{"text": "भारत", "type": "LOC"}]])
    assert m["f1"] == 1.0
