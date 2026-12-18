# Decision log

Every choice, why it was made, and the evidence file. Numbers come from `results/`.

## Data loading
- Read the official zip `data/hi_IndicNER_v1.0.zip` directly instead of `datasets.load_dataset`.
  Why: the repo is script-based (`naamapadam.py`); `datasets>=4` does not run loading scripts.
  Row order = file order = the official loader's order, so our row ids match the HF dataset index.
- sha256 (first 16 hex): zip `051cd8313d55204a`, train `265a74043c68d3c8`, val `6c088005d26b2b37`, test `346755991b683567`.

## Card vs data (src/audit.py -> results/audit.md)
- hi test has **867** rows; the card table says 437 (train 985,787 and val 13,460 match).
- Raw files store tags as **strings** ('B-LOC'); the card example shows integer ids.
- The card example's integer ids do not match the loader's ClassLabel order
  (`O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC`): read with that order, वाशिंगटन becomes ORG
  and रूसी व्यापार संघ becomes LOC. The same sentence in the data (test row 15) has LOC / ORG.
  The loader itself is fine because it encodes the strings by name.
- Licence: card says CC0, loader script says `CC BY-NC 4.0`.
- Card usage line `load_dataset('ai4bharat/naamapadam')` lacks the config name and no longer works with `datasets>=4`.
- Card says manually labelled test sets exist for 8 languages, but its table lists test rows for 11.
- Test has 3 rows with zero tokens (ids 156, 272, 331) and 2 tokens containing a trailing space (row 224).
  Kept: predictions must have one line per test row. Gold for an empty row is `{"entities": []}`.
- The human-labelled test also has malformed BIO in 7 rows (e.g. row 779 `रजबी/O रोड/I-LOC`),
  so the gold set has some noise of its own.
- Distribution shift: test has 14.0% entity-less rows vs 9.6% in train; PER share 41% vs 35%.

## Overlap / duplicates (src/overlap.py -> results/overlap.json)
- Matching key: NFC, zero-width removed, punctuation removed, case-folded, whitespace collapsed.
- Exact: 359 validation rows are copies of test sentences (41% of test!); 40 test rows occur in train
  (46 train rows); 1,842 train rows occur in validation; 57,828 duplicate rows inside train; 12 inside val; 1 inside test.
- Near-duplicates vs test on word trigrams. Reading sampled pairs showed 1-2 shared trigrams are stock
  phrases ("... ने कहा"), 3-5 are different sentences on the same news template, >= 6 are the same sentence edited.
  - BROAD rule (used to exclude): shared >= 3 and containment >= 0.5 either way, or the whole test sentence inside the row.
  - STRICT rule (used to report): shared >= 6 and covers >= 50% of the test sentence's trigrams.
- 401 / 867 test rows (46%) have an exact or STRICT near-duplicate in train or validation.
- Excluded: 5,513 train rows and 463 validation rows (`data/processed/test_overlap_ids.json`).
  Over-excluding costs nothing (we sample ~15k of ~1M); under-excluding breaks the rules.

## Model (src/tokenizer_stats.py -> results/tokenizer_stats.md)
- Chosen: **`google/gemma-3-1b-it`**, ~1B parameters (card: "1B"; safetensors: 999,885,952), Gemma licence (research use allowed), 32K context.
- Why: Hindi tokenizer efficiency is by far the best of the candidates: 1.26 tokens/word vs 2.58 (Llama-3.2-1B)
  and 4.46 (Qwen2.5-1.5B / Qwen3-1.7B). That is ~3.5x shorter sequences than Qwen, so faster training and inference
  on a T4, and more of each sentence per token of context.
- Weights are loaded from the ungated mirror `unsloth/gemma-3-1b-it` (same file sizes, 1,999,811,208 bytes; hash check pending HF login).
- Note: Qwen3-1.7B's card says 1.7B but its safetensors metadata totals 2.03B; it would still qualify under the
  "as stated on the card" rule, but this is the kind of trap the rule is about.
- Excluded on size: Gemma-2-2B (2.6B), Sarvam-1 (2B, not < 2B).
