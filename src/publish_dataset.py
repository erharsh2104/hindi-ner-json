"""Task 9: publish the processed training set to the Hugging Face Hub with a dataset card.

Uploads
  data/train.jsonl                    <- data/processed/train_filtered.jsonl   (the fine-tuning set)
  data/validation.jsonl               <- data/processed/val_select.jsonl       (checkpoint selection only)
  ablation/train_unfiltered.jsonl     <- data/processed/train_unfiltered.jsonl (ablation baseline)
  README.md                           <- dataset card, numbers read from results/cleaning_report.json

Run (after `hf auth login`):  python src/publish_dataset.py --repo <hf-user>/naamapadam-hi-ner-json-clean
"""
from __future__ import annotations

import argparse
import json
import shutil

from huggingface_hub import HfApi

from common import PROCESSED_DIR, RESULTS_DIR, ROOT

GITHUB = "https://github.com/erharsh2104/hindi-ner-json"


def card(r: dict, repo: str) -> str:
    f = {x["rule"]: x for x in r["train_funnel"]}
    fx = r["train_fixes_on_kept_rows"]
    s = r["sets"]
    funnel_rows = "\n".join(f"| {x['rule']} | {x['removed']:,} | {x['remaining']:,} |" for x in r["train_funnel"])
    sets_rows = "\n".join(
        f"| {k} | {v['rows']:,} | {v['entities']['PER']:,} / {v['entities']['ORG']:,} / {v['entities']['LOC']:,} "
        f"| {v['rows_without_entities_pct']}% |" for k, v in s.items())
    return f"""---
license: cc0-1.0
language:
- hi
task_categories:
- token-classification
- text-generation
tags:
- ner
- named-entity-recognition
- hindi
- json
- naamapadam
size_categories:
- 10K<n<100K
source_datasets:
- ai4bharat/naamapadam
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
- config_name: ablation_unfiltered
  data_files:
  - split: train
    path: ablation/train_unfiltered.jsonl
---

# Naamapadam Hindi NER as JSON (cleaned subset)

A cleaned 15,000-sentence subset of the Hindi (`hi`) training split of
[ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), converted to the output format
`{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}` for fine-tuning small generative models.
Code that builds it: {GITHUB} (`src/overlap.py`, `src/noise_rules.py`, `src/clean.py`).

## Fields

| Field | Meaning |
|---|---|
| `id` | `train-<row>` / `validation-<row>`: row index in the original naamapadam `hi` split |
| `source_row` | same row index as an integer |
| `sentence` | the tokens joined by single spaces (what the model sees) |
| `tokens` | original tokens (NFC-normalised) |
| `ner_tags` | BIO tags after cleaning (`O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC`) |
| `output` | target JSON string; entity `text` is the tokens of the span joined by spaces |

## Splits / configs

| Set | Rows | Entities PER / ORG / LOC | Rows without entities |
|---|---:|---|---:|
{sets_rows}

- `default/train` = `train_filtered`: the fine-tuning set.
- `default/validation` = `val_select`: 300 validation rows for checkpoint selection, cleaned with the same rules.
- `ablation_unfiltered/train`: 15,000 rows drawn with the same sampler and seed from all train rows (test overlap removed), original labels. Used only for the filtered-vs-unfiltered ablation.

## How it was built

The source training labels are machine-made: an English NER model tagged the English side of a parallel corpus,
and the tags were projected onto Hindi through word alignment. We measured the convention of the hand-labelled
test split (titles outside person names, no postpositions at span edges) and cleaned towards it.

1. **Test overlap removed** (exact match after normalisation, plus word-trigram near-duplicates; see the GitHub repo).
   {f['test_overlap']['removed']:,} train rows and 463 validation rows were excluded. 359 validation rows of the original
   split are exact copies of test sentences.
2. **Rules**, built on a lexicon over all train rows (how often each token is inside an entity; how often each entity
   string gets each type). Rows are counted by the first rule they fail:

| Rule | Rows removed | Rows remaining |
|---|---:|---:|
{funnel_rows}

   - *too_short_or_long*: empty rows only (bounds 1-100 tokens; test itself has 1-2 token and >60 token rows).
   - *latin_heavy*: more than half of the letters are Latin script.
   - *duplicate*: same normalised sentence as an earlier kept row.
   - *invalid_bio*: an I- tag that does not continue an entity of the same type.
   - *runaway_span*: a verb, auxiliary or case marker inside a span (the alignment ran into the clause), or
     और / तथा / एवं / comma inside a PER span (two names merged).
   - *spurious_entity*: a one-word entity whose word is inside an entity in at most 5% of its >= 50 occurrences.
   - *missed_entity*: a word tagged O that is inside an entity in at least 85% of its >= 50 occurrences.
   - *type_conflict*: an entity string tagged with a type that disagrees with a >= 90% majority over >= 20 occurrences.
3. **Fixes** on kept rows: postpositions / punctuation trimmed from span edges and leading titles trimmed from PER
   spans ({fx['edge_word_or_title_trimmed']:,} rows); entities that were only a title removed ({fx['title_only_per_removed']:,});
   entities that were only a function word removed ({fx['function_word_entity_removed']:,}); NFC normalisation ({fx['nfc_normalised']:,}).
4. **Sampling**: 15,000 rows uniformly at random (seed 42) from the {r['train_kept']:,} rows that pass every rule.
5. **Leakage check**: every file in this repo was checked against the naamapadam `hi` test split: 0 exact and 0
   near-duplicate matches (`src/leakage_check.py`).

## Limitations

- Labels are still machine-made; the rules remove the error kinds we could detect, not all errors. Context-dependent
  types (e.g. a country name used for a team) are under-represented because rows that disagree with the majority type are dropped.
- The `missed_entity` and `spurious_entity` rules only see single words; partial spans of multi-word names can remain.
- The validation rows are machine-labelled too, so checkpoint selection on them is noisy.

## Licence and source

Derived from ai4bharat/naamapadam, whose dataset card states CC0 (its loader script says CC BY-NC 4.0; we follow the card).
Please cite the original work:

```
@misc{{mhaske2022naamapadam,
  doi = {{10.48550/ARXIV.2212.10168}},
  url = {{https://arxiv.org/abs/2212.10168}},
  author = {{Mhaske, Arnav and Kedia, Harshit and Doddapaneni, Sumanth and Khapra, Mitesh M. and Kumar, Pratyush and Murthy, Rudra and Kunchukuttan, Anoop}},
  title = {{Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages}},
  publisher = {{arXiv}},
  year = {{2022}},
}}
```
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()

    report = json.loads((RESULTS_DIR / "cleaning_report.json").read_text(encoding="utf-8"))
    stage = ROOT / "data" / "interim" / "hf_dataset"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "data").mkdir(parents=True)
    (stage / "ablation").mkdir()
    shutil.copy(PROCESSED_DIR / "train_filtered.jsonl", stage / "data" / "train.jsonl")
    shutil.copy(PROCESSED_DIR / "val_select.jsonl", stage / "data" / "validation.jsonl")
    shutil.copy(PROCESSED_DIR / "train_unfiltered.jsonl", stage / "ablation" / "train_unfiltered.jsonl")
    (stage / "README.md").write_text(card(report, a.repo), encoding="utf-8")

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(stage), repo_id=a.repo, repo_type="dataset",
                      commit_message="Cleaned naamapadam hi subset (15k) + validation + ablation set")
    print(f"https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
