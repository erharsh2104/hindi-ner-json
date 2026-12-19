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
- Weights are loaded from the ungated mirror `unsloth/gemma-3-1b-it`: identical weights, model.safetensors sha256 3d4ef8d71c14db7e... on both repos.
- Note: Qwen3-1.7B's card says 1.7B but its safetensors metadata totals 2.03B; it would still qualify under the
  "as stated on the card" rule, but this is the kind of trap the rule is about.
- Excluded on size: Gemma-2-2B (2.6B), Sarvam-1 (2B, not < 2B).

## Label errors in the machine-made train split (src/noise_rules.py, results/cleaning_report.md)
Measured target convention first, on the human-labelled test split: titles sit outside PER spans
(0.5% of test PER spans start with a title vs 2.9% in train; 16% of test PER spans are directly preceded
by an O-tagged title), and entities almost never start/end with a postposition or punctuation (0.4% test vs 1.6% train).

Error kinds found by reading rows, each with a detector built on a corpus lexicon (token entity-rate, span type
distribution over all ~980k train rows minus test overlap):
| Kind | Example (train row) | Handling |
|---|---|---|
| Missed entity (alignment dropped it) | 456618: "भाजपा" tagged O ("... खमगांव से भाजपा के विधायक") | DROP if a token that is inside an entity >= 85% of the time (n >= 50) is O |
| Spurious entity (pronoun / common noun) | 791805: "उन्होंने" = PER; 351924: "मेरा" = ORG | DROP if a single-token entity is an entity <= 5% of the time (n >= 50) |
| Runaway span (alignment ran into the clause) | 892753: "वाणिज्य एवं उद्योग मंत्रालय ने निर्यात ऋण गारंटी निगम" = ORG | DROP if a verb/aux/case marker sits inside a span |
| Merged names | "मोहम्मद अब्बास , मोहम्मद रिजवान" = one PER | DROP if और/तथा/एवं/, inside a PER span |
| Type error | 919878: "हरियाणा" = ORG; "बीजेपी" = PER | DROP if type disagrees with a >= 90% corpus majority (n >= 20) |
| Postposition / punctuation in span | 802070: "... मंत्रालय द्वारा" = ORG | FIX: trim edge function words |
| Title inside PER | 390718: "जस्टिस अशोक भूषण" = PER | FIX: trim leading titles (test convention) |
| Function word / title as entity | 557148: "ने" = ORG; 816482: "राष्ट्रपति" = PER | FIX: remove the entity |
| Malformed BIO | 131690: "मुलायम सिंह के बेटे और उत्तर" PER, I- after O | DROP (repaired rows were still garbage) |

Validation of the rules: read 6 random flagged rows per rule (results/cleaning_report.md). Every DROP rule's
sample was 6/6 real errors after revision. Two first-version choices failed and were changed:
- relabelling type conflicts to the majority type also "fixed" correct context-dependent types
  ("हसन, कर्नाटक" is a LOC, majority says PER) -> changed to DROP;
- repairing malformed BIO left garbage spans -> changed to DROP.
- A first length rule (3-60 tokens) was dropped: test has 1-2 token rows (2%) and >60 token rows (1.4%).

Funnel (train, rules in order, first failure counts): 985,787 -> test overlap -5,513 -> latin-heavy -798 ->
duplicates -48,877 -> malformed BIO -3,773 -> runaway/merged spans -16,399 -> spurious -11,211 ->
missed -95,175 -> type conflict -10,856 = **793,185 clean rows (80.5%)**. Fixes on kept rows: edge trim 25,527,
title-only removed 2,075, function-word entity removed 525, NFC 678.

## How many rows: 15,000
- One epoch over 15k examples is ~2.5M tokens (prompt ~125 + answer ~38 Gemma tokens each), which fits a T4 run
  of about an hour in fp32, so the filtered run and the ablation run fit side by side on Kaggle's 2xT4 in one session.
- The task is narrow (3 types, fixed JSON format); we expect diminishing returns well before 100k rows, and every
  extra noisy row adds noise. Testing 5k / 15k / 50k is listed as next work.
- Sampling: uniform random (seed 42) from the 793k clean rows; no stratification, so the type mix stays natural.

## Ablation set
- `train_unfiltered.jsonl`: 15k rows, same sampler and seed, drawn from all train rows minus test overlap,
  original labels. Only the cleaning differs. Leakage removal is a rule, not a variable, so both sets have it.

## Validation for checkpoint selection
- `val_select.jsonl`: 300 validation rows with test overlap removed (463 val rows excluded) that pass the same
  rules, labels repaired the same way. Val labels are machine-made, so selection is noisy; this is a limitation.
- Leakage check (src/leakage_check.py): 0 exact and 0 near-duplicate test matches in all three sets.

## Baseline (results/baseline_0shot, results/baseline_4shot; notebooks/01_baseline.ipynb, Kaggle T4, fp32, greedy)
| Prompt | Strict invalid | Strict micro F1 (P / R) | Lenient invalid | Lenient micro F1 |
|---|---|---|---|---|
| 0-shot | 867 / 867 (all wrapped in ``` fences despite "no code fences") | 0.000 | 20 | 0.342 |
| 4-shot | 139 (137 invented types such as DATE / MONEY / ADV, 2 not JSON) | **0.479** (0.463 / 0.496) | 2 | **0.504** |
- Number to beat = the better baseline, 4-shot: strict 0.479, lenient 0.504. The fine-tuned model is prompted
  zero-shot; giving the baseline 4 hand-checked examples makes the comparison harder for us, not easier.
- Lenient ("salvage") parsing was added after seeing the outputs: strict scoring threw away whole outputs for one
  DATE entity, which would under-state the base model. We report both; claims must hold under both.
- ~12% of the base model's predicted entities are text that does not occur in the sentence (291 / 2,404 for 4-shot).
- Inference time on T4 (fp32, batch 32 / 16): 358 s for 0-shot, 643 s for 4-shot (867 rows).

## Training setup and smoke test (notebooks/02_smoke_test.ipynb, Kaggle 2x T4)
- Run 1 (batch 8 x up to 320 tokens, no gradient checkpointing) ran out of memory on a 15 GB T4 in both fp32
  and fp16. Two causes: Gemma 3's 262k-token vocabulary (full logits ~2.7 GB in fp32, several copies inside the
  cross-entropy) and the activations of 26 layers (~11-14 GB).
- Fix, without changing the hyper-parameters (batch 8 x accum 2, lr 2e-4, 1 epoch):
  lm_head is applied only at positions whose next token is an answer token (the loss is masked to those anyway;
  a CPU test on a tiny random Gemma 3 shows the same loss and gradients as the model's own loss, max diff < 1e-5),
  gradient checkpointing, and length-grouped batches (less padding; the longest batch comes first, so OOM shows at step 1).
- Run 2, 40 steps each, same data and seed:

| | s / 40 steps | est. 1 epoch (933 steps) | peak GPU mem | loss at steps 10/20/30/40 |
|---|---|---|---|---|
| fp32 | 187.3 | ~65-73 min | 7.81 GB | 0.361 / 0.214 / 0.141 / 0.141 |
| fp16 mixed | 75.8 | ~30 min | 7.81 GB | 0.410 / 0.214 / 0.138 / 0.136 |

  (The first 40 steps are the longest batches, so the epoch estimates are upper bounds.)
- Chosen: **fp32**. fp16 was 2.5x faster with the same loss and no overflow in 40 steps, but Gemma 3 was trained in
  bf16 and is reported to overflow in fp16; a failure deep into a 3-run job would cost more than the ~1.5 h saved,
  and fp32 matches the precision used for every inference run (baseline included).
- After only 40 steps the adapter already gives 0 / 300 invalid JSON on validation (strict F1 0.446, P 0.585 / R 0.361);
  the base model needed 4 examples to get below 16% invalid.

## Results (results/eval_summary.md; full report in README.md)
- Main (cleaned, seed 42, checkpoint-900 chosen on validation): test strict F1 0.755 [0.729, 0.781], 0.5% invalid.
  Gain over 4-shot baseline +0.276 [+0.244, +0.307]. Second seed 0.757. Uncleaned ablation 0.741 (+0.015 [-0.007, +0.036]).
- Reproduction from the Hub adapter in a fresh Kaggle session (notebook 04): 867/867 identical raw outputs.
- Length-grouped batches caused a 50-step oscillation (checkpoints 150/300 answered {"entities": []} for all
  validation rows). Control with random order: smooth, val F1 0.772 vs 0.754, test 0.771 (+0.016 [-0.005, +0.037]),
  23% slower. Kept the pre-planned main adapter (switching after seeing test would be selection on test);
  the control is published as runs/filtered_s42_nogroup.
- Final leakage check on the files downloaded back from the Hub dataset repo: 0 exact / 0 near-duplicate test matches.
