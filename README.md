# Hindi NER as JSON with a 1B model, trained on machine-made labels

Fine-tune `google/gemma-3-1b-it` with LoRA to return `{"entities": [{"text", "type"}]}` (PER / ORG / LOC) for Hindi
sentences, starting from the noisy, machine-projected training labels of `ai4bharat/naamapadam` (config `hi`),
and measure whether it got better on the human-labelled test split.

| | |
|---|---|
| Model (adapter) | https://huggingface.co/erharsh21/gemma-3-1b-it-hindi-ner-json-lora |
| Training set | https://huggingface.co/datasets/erharsh21/naamapadam-hi-ner-json-clean |
| Code | https://github.com/erharsh2104/hindi-ner-json |
| Test predictions | [`predictions.jsonl`](predictions.jsonl) (867 lines, test order) |
| Resume | https://drive.google.com/file/d/1fSfMket87KsLHRqD4rwWyD6QtgxsgcKN/view?usp=sharing |

## Results in one table

Test split, 867 human-labelled sentences. Strict parsing (the whole output must be the exact JSON schema).
95% intervals are a bootstrap over test sentences (10,000 resamples, paired across systems).

| System | Invalid JSON | Precision | Recall | **Micro F1 [95% CI]** | PER F1 | ORG F1 | LOC F1 |
|---|---|---|---|---|---|---|---|
| Base model, 0-shot prompt | 867 (100%) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Base model, 4-shot prompt (**baseline**) | 139 (16.0%) | 0.463 | 0.496 | **0.479** [0.453, 0.505] | 0.568 | 0.371 | 0.457 |
| LoRA, cleaned data, seed 42 (**main**, published) | 4 (0.5%) | 0.737 | 0.775 | **0.755** [0.729, 0.781] | 0.788 | 0.678 | 0.782 |
| LoRA, cleaned data, seed 1234 | 3 (0.4%) | 0.735 | 0.780 | **0.757** [0.735, 0.779] | 0.797 | 0.679 | 0.775 |
| LoRA, uncleaned data, seed 42 (ablation) | 2 (0.2%) | 0.724 | 0.758 | **0.741** [0.717, 0.764] | 0.765 | 0.665 | 0.777 |
| *Post-hoc control:* main run with random instead of length-grouped batch order | 2 (0.2%) | 0.747 | 0.798 | *0.771* [0.749, 0.793] | 0.812 | 0.690 | 0.792 |

- **Gain over the baseline: +0.276 F1, 95% CI [+0.244, +0.307]** (paired bootstrap; in none of the 10,000 resamples
  is the fine-tuned model not better). Under lenient parsing, which gives the base model its best reading, the gain is
  +0.251 [+0.221, +0.281]. The gain is more than ten times the seed-to-seed difference (0.002) and well outside the
  test-sampling noise.
- **Ablation (label cleaning, everything else fixed): +0.015 F1, CI [-0.007, +0.036]**. Small, in favour of
  cleaning for both seeds, but the interval includes zero: we do not claim that cleaning helped.
- **Variance: two seeds give 0.755 and 0.757** (difference -0.002, CI [-0.020, +0.016]).
- **Reproduced from the Hub:** loading the published adapter and running the test split gives the same 867 raw
  outputs, character for character, and the same scores (section 5.6).
- **A training-order problem we found and tested:** length-grouped batches made early training swing back and forth
  (section 7). A control run with random order trained smoothly and scored +0.016 [-0.005, +0.037]. That is about as
  large as the cleaning effect and also inside the noise. The published adapter is still the pre-planned main run;
  the control adapter is published next to it.
- **Cost:** 28.9 Gemma tokens per test sentence (125 with the instruction); 253 s for the whole test split on one
  T4 (0.29 s per sentence), 2.5x faster than the 4-shot baseline because the prompt is 6x shorter.

Full tables (lenient parsing, per-type CIs, every pairwise comparison): [`results/eval_summary.md`](results/eval_summary.md),
produced by `python src/evaluate.py`.

---

## Contents
1. [Model choice](#1-model-choice)
2. [Data](#2-data)
3. [Baseline](#3-baseline)
4. [Fine-tuning](#4-fine-tuning)
5. [Evaluation](#5-evaluation)
6. [Error analysis](#6-error-analysis)
7. [What did not work](#7-what-did-not-work)
8. [Next steps](#8-next-steps)
9. [Reproduce](#9-reproduce)
10. [Repository layout](#10-repository-layout)
11. [Resources and citations](#11-resources-and-citations)

A running log of every decision, with the evidence file for each, is in [`DECISIONS.md`](DECISIONS.md).

---

## 1. Model choice

**`google/gemma-3-1b-it`**, 1B parameters as stated on its model card (999,885,952 in the safetensors file),
Gemma Terms of Use (research use allowed), instruction-tuned, 32K context. Weights are loaded from the ungated mirror
`unsloth/gemma-3-1b-it`; its `model.safetensors` has the same sha256 as Google's (`3d4ef8d71c14db7e...`).

Why: the tokenizer. Hindi tokens per sentence decide training time, inference time and how much text fits in the
context, and the candidates differ by up to 4x ([`results/tokenizer_stats.md`](results/tokenizer_stats.md), test sentences):

| Model (all < 2B on their card) | Vocab | Tokens / sentence (mean, p95) | Tokens / word | Gold JSON tokens (mean) |
|---|---|---|---|---|
| **`google/gemma-3-1b-it`** | 262,145 | **29.0** / 60 | **1.26** | **36.1** |
| `meta-llama/Llama-3.2-1B-Instruct` | 128,256 | 59.5 / 124 | 2.58 | 42.4 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 151,665 | 102.7 / 218 | 4.46 | 51.2 |
| `Qwen/Qwen3-1.7B` | 151,669 | 102.7 / 218 | 4.46 | 51.2 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 49,152 | 121.9 / 254 | 5.30 | 58.6 |

Gemma needs 3.5x fewer tokens than Qwen for the same sentence. The cost of that large vocabulary showed up later as
memory (section 4). Excluded on size: Gemma-2-2B (2.6B), Sarvam-1 (2B is not < 2B). Side note: Qwen3-1.7B's
card says 1.7B but its safetensors total 2.03B, the kind of mismatch the "as stated on the card" rule is about.

## 2. Data

### 2.1 Dataset card vs the data ([`results/audit.md`](results/audit.md), `src/audit.py`)

| Card says | Data shows |
|---|---|
| hi test = 437 rows | **867 rows** (train 985,787 and validation 13,460 match) |
| `ner` holds integer ids (example `[0, 3, 0, 1, ...]`) | raw files hold strings (`"B-LOC"`); the loader renames fields `words`/`ner` to `tokens`/`ner_tags` |
| example sentence: read with the loader's label order (`O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC`) the ids make वाशिंगटन ORG and रूसी व्यापार संघ LOC | the same sentence in the data (test row 15) has वाशिंगटन LOC, रूसी व्यापार संघ ORG: the example's ids follow a different order |
| licence CC0 | the loading script says `CC BY-NC 4.0` |
| usage `load_dataset('ai4bharat/naamapadam')` | needs the config name, and `datasets>=4` refuses the repo's loading script; we read the official zip directly |
| hand-labelled test sets for "8 languages" | the card's own table lists test rows for 11 |

Also found: 3 empty test rows (ids 156, 272, 331; kept, gold `{"entities": []}`), 2 test tokens with a trailing space,
7 test rows with malformed BIO (the human labels are not perfect either), and a shift between splits:
14.0% of test rows have no entity vs 9.6% of train, and PER is 41% of test entities vs 35% of train.

### 2.2 Overlap and duplicates across all three splits ([`results/overlap.json`](results/overlap.json), `src/overlap.py`)

Key for exact matching: NFC, zero-width characters removed, punctuation removed, case-folded, whitespace collapsed.

| Finding | Count |
|---|---|
| validation rows that are copies of a test sentence | **359** (they cover 41% of test) |
| test rows that also occur in train | 40 (46 train rows) |
| train rows that also occur in validation | 1,842 |
| duplicate rows inside train / validation / test | 57,828 / 12 / 1 |
| test rows with an exact **or** near-duplicate in train or validation | **401 of 867 (46%)** |

Near-duplicates are measured on word trigrams. Reading sampled pairs showed that 1-2 shared trigrams are stock news
phrases ("... ने कहा"), 3-5 are different sentences from the same template, and 6+ are the same sentence edited.
We **exclude** with a broad rule (>= 3 shared trigrams and >= 50% containment either way, or the whole test sentence
inside the row) and **report** with a strict one (>= 6 shared and >= 50% of the test sentence). Excluded:
**5,513 train rows and 463 validation rows** (`src/overlap.py` writes the ids). Over-excluding costs nothing when we
sample 15k rows from ~1M; under-excluding would break the rules.
The final sets were checked again against test: 0 exact and 0 near-duplicate matches in the training set, the
ablation set and the validation set ([`results/leakage_check.txt`](results/leakage_check.txt), `src/leakage_check.py`).
Before submission we downloaded the three published files back from the Hub and ran the same check on them, with the
same result. Anyone can repeat this: `python src/leakage_check.py <downloaded jsonl files>`.

### 2.3 Label errors in the machine-made labels ([`results/cleaning_report.md`](results/cleaning_report.md), `src/noise_rules.py`)

First we measured the test split's own conventions, because the cleaned data should look like what we are scored on:
titles sit outside PER spans (0.5% of test PER spans start with a title vs 2.9% in train), and spans almost never
start or end with a postposition or punctuation (0.4% of test spans vs 1.6% of train).

Each error kind was found by reading rows. Each has a detector built on a lexicon computed over all ~980k
leakage-free train rows (how often a token is inside an entity; the type distribution of each entity string):

| Error kind | Example (train row) | Rule | Rows |
|---|---|---|---:|
| Missed entity (alignment dropped it) | 456618: भाजपा tagged O | DROP if a token that is inside an entity >= 85% of the time (seen >= 50 times) is tagged O | 95,175 |
| Duplicate row | | DROP (keep the first) | 48,877 |
| Runaway span (alignment ran into the clause) / merged names | 892753: "वाणिज्य एवं उद्योग मंत्रालय ने निर्यात ऋण गारंटी निगम" = ORG; "मोहम्मद अब्बास , मोहम्मद रिजवान" = one PER | DROP if a verb, auxiliary or case marker sits inside a span, or और/तथा/एवं/, inside a PER span | 16,399 |
| Spurious entity (pronoun, common noun) | 791805: उन्होंने = PER; 351924: मेरा = ORG | DROP if a single-token entity is an entity <= 5% of the time (seen >= 50 times) | 11,211 |
| Type error | 919878: हरियाणा = ORG; बीजेपी = PER | DROP if the type disagrees with a >= 90% corpus majority (string seen >= 20 times) | 10,856 |
| Test overlap | | DROP (section 2.2) | 5,513 |
| Malformed BIO (I- after O) | 131690 | DROP | 3,773 |
| Mostly Latin script | | DROP if > 50% of the letters are Latin (or there are no letters) | 798 |
| Postposition / punctuation at a span edge | 802070: "... मंत्रालय द्वारा" = ORG | FIX: trim the edge word | 25,527 rows fixed |
| Title inside PER | 390718: "जस्टिस अशोक भूषण" = PER | FIX: trim leading titles (test convention) | (in the 25,527) |
| Title or function word as a whole entity | 816482: राष्ट्रपति = PER; 557148: ने = ORG | FIX: remove the entity | 2,075 + 525 |
| Not NFC | | FIX: normalise | 678 |

The table is sorted by size. The DROP rules run in this order: test overlap, Latin, duplicate, malformed BIO,
runaway, spurious, missed, type conflict. A row is counted under the first rule it fails, and FIX rules apply to the
rows that are kept. **985,787 -> 793,185 clean rows (80.5%)**. Thresholds were chosen by reading flagged rows: for each rule, 6 random
flagged rows are printed in the cleaning report, and every DROP rule's sample was 6/6 real errors after revision.
Two first-version rules failed this check and were changed (section 7).

### 2.4 How many rows, and the published set

**15,000 training rows**, uniform random (seed 42) from the 793k clean rows, no stratification (the type mix stays
natural). Why 15k: one epoch is ~2.3M tokens (prompt ~125 + answer ~36 Gemma tokens per row), which is about 75
minutes on a T4 in fp32, so the main run and the ablation run fit side by side on Kaggle's 2x T4 in one session.
The task is narrow (3 types, one output format), so we expected diminishing returns long before 100k rows; testing
5k / 15k / 50k is listed as next work.

Each row's BIO tags are converted to the output JSON (an orphan I- tag starts a new entity, as in seqeval;
entities keep sentence order and repeated mentions). Published at
[erharsh21/naamapadam-hi-ner-json-clean](https://huggingface.co/datasets/erharsh21/naamapadam-hi-ner-json-clean):
`data/train.jsonl` (15,000), `data/validation.jsonl` (300, for checkpoint selection) and, as a second config,
`ablation/train_unfiltered.jsonl` (15,000), each row with `id`, `source_row`, `sentence`, `tokens`, `ner_tags`,
`output`. The dataset card explains every rule (`src/publish_dataset.py` writes it).

**Validation for checkpoint selection:** 300 validation rows, after removing every row that overlaps test
(463 rows, including the 359 exact copies), cleaned by the same rules. Its labels are still machine-made, so
selection is noisy (a limitation, not a leak).

## 3. Baseline

Same model, no fine-tuning, greedy decoding, scored with the same scorer.
The prompt (`src/prompt.py`) states the types, asks to copy entity text exactly, and gives the JSON format;
the few-shot version adds 4 training sentences whose labels we checked by hand (one has no entities).

| Prompt | Strict invalid | Strict F1 | Lenient invalid | Lenient F1 |
|---|---|---|---|---|
| 0-shot | 867 (every answer wrapped in a ```json fence despite "no code fences") | 0.000 | 20 | 0.342 |
| 4-shot | 139 (137 used invented types such as DATE / MONEY, 2 not JSON) | **0.479** | 2 | **0.504** |

The number to beat is the better baseline, 4-shot. The fine-tuned model is prompted zero-shot with the same
instruction, so giving the baseline four worked examples makes our comparison harder, not easier.

## 4. Fine-tuning

**Setup** (`src/train.py`, `notebooks/03_train_eval.ipynb`, Kaggle 2x T4 16 GB):

| | |
|---|---|
| Method | LoRA (PEFT), r = 16, alpha = 32, dropout 0.05, on q/k/v/o and gate/up/down projections: 13.0M trainable parameters (1.29%) |
| Loss | only on the answer tokens (JSON + end-of-turn); prompt tokens masked |
| Data | 15,000 rows, 86 longer than 320 tokens dropped, 1 epoch = 933 steps |
| Optimiser | AdamW, lr 2e-4, cosine schedule, 3% warm-up, batch 8 x 2 accumulation = 16 |
| Precision | **fp32** weights and compute |
| Memory | gradient checkpointing; lm_head computed only at answer positions (below); length-grouped batches |
| Checkpoints | every 150 steps + final, chosen by strict F1 on the 300 validation rows (never test) |
| Runs | cleaned data seed 42 (main) and seed 1234 on GPU 0, uncleaned data seed 42 (ablation) on GPU 1 |

**Precision.** The T4 has no bf16. Gemma 3 was trained in bf16 and is reported to overflow in fp16. A 40-step smoke
test (`notebooks/02_smoke_test.ipynb`) ran both: fp16 mixed precision was 2.5x faster with the same loss curve and
no overflow, but we chose fp32. A failure deep into a three-run job would cost more than the ~1.5 hours saved,
and all inference (baseline included) is fp32.

**Memory.** The first smoke test ran out of memory at batch 8 in both precisions. Two causes:
- Gemma's 262k-token vocabulary: full logits for 8 x 320 tokens are ~2.7 GB in fp32, and the cross-entropy keeps
  several copies.
- The activations of 26 layers: ~11-14 GB.

Fix, without changing any hyper-parameter:
- `AnswerOnlyLossTrainer` runs the output layer only on positions whose next token is an answer token. Those are the
  only positions in the loss anyway, so it is the same loss. A CPU test on a tiny random Gemma 3 gives the same loss
  and gradients as the model's built-in loss (max difference < 1e-5).
- Gradient checkpointing.

Peak memory dropped to 7.9-8.3 GB (6.1 GB with random batch order).

**Training and validation loss** (validation = the 300 selection rows; full logs in [`results/runs/`](results/runs/)):

| Step | 150 | 300 | 450 | 600 | 750 | 900 |
|---|---|---|---|---|---|---|
| eval loss, cleaned s42 (**main**) | 0.570 | 0.525 | 0.217 | 0.100 | 0.091 | 0.089 |
| eval loss, cleaned s1234 | 1.008 | 0.370 | 0.164 | 0.102 | 0.089 | 0.088 |
| eval loss, uncleaned s42 | 0.922 | 0.593 | 0.174 | 0.110 | 0.092 | 0.088 |
| eval loss, cleaned s42, random order (control) | 0.130 | 0.108 | 0.100 | 0.090 | 0.086 | 0.085 |
| val F1 (strict), cleaned s42 (**main**) | 0.000 | 0.000 | 0.448 | 0.726 | 0.742 | **0.754** |
| val F1 (strict), cleaned s1234 | 0.000 | 0.000 | 0.608 | 0.742 | 0.761 | **0.770** |
| val F1 (strict), uncleaned s42 | 0.000 | 0.000 | 0.445 | 0.644 | 0.738 | **0.752** |
| val F1 (strict), random order (control) | 0.674 | 0.734 | 0.758 | 0.771 | 0.762 | **0.772** |

All four runs selected **checkpoint-900**. It ties with the final checkpoint (step 933, or 926 for the uncleaned run,
whose long rows dropped more examples), and ties go to the earlier one. The 0.000 at steps 150 and 300 is a
training-order artefact (section 7). Full logs: `results/runs/<run>/log_history.json`, `selection.json`,
`run_config.json`, and `results/runs/logs/`.

**GPU time** (Tesla T4), training:

| Run | Time | Peak memory |
|---|---|---|
| cleaned s42 (GPU 0) | 4,622 s = 77 min | 8.05 GB |
| uncleaned s42 (GPU 1, in parallel) | 4,914 s = 82 min | 8.27 GB |
| cleaned s1234 (GPU 0, after s42) | 4,614 s = 77 min | 7.85 GB |
| control, random order (GPU 1) | 5,681 s = 95 min | 6.11 GB |

Total training: 19,831 s = 5.5 GPU-hours. Each run also needed ~10-12 min of checkpoint selection (8 validation passes, ~560 s
of generation plus model loading) and 4.2 min of test inference. The smoke tests took about 25 minutes of session time
and the baseline about 20. Total for the project: about 7.5 T4 GPU-hours, all on Kaggle's free tier, so no money spent. Money spent: none (Kaggle free tier).

## 5. Evaluation

### 5.1 Matching rules (`src/scorer.py`, 17 unit tests in `tests/test_scorer.py`)

1. **Parsing.** *Strict* (headline): the stripped output must `json.loads` into an object whose only key is `entities`,
   a list of objects with exactly the keys `text` (non-empty string) and `type` (PER/ORG/LOC). *Lenient*: drop code
   fences, take the first balanced `{...}`, require only an `entities` list, and drop (not fail on) items with
   another type. Lenient exists so the base model is not punished for a whole sentence because of one DATE entity.
2. **Invalid output** = fails the check. It counts as predicting no entities, so every gold entity of that sentence is
   a false negative. `predictions.jsonl` writes such rows as `{"entities": []}`, so re-scoring the file with any
   scorer gives the same numbers.
3. **Normalisation**, applied to gold and prediction alike: Unicode NFC, zero-width characters removed, whitespace
   collapsed, punctuation stripped from both ends. Nothing else: no transliteration, no fuzzy matching, so
   केन्द्र vs केंद्र is a miss.
4. **Matching** per sentence on multisets of (normalised text, type): true positives = the size of the multiset
   intersection. A duplicated prediction is a TP only as many times as the entity occurs in gold; extra copies are
   false positives. Position is ignored (the format has no offsets).
5. **Scores**: precision, recall and F1 micro-averaged over all test sentences, per type and overall.

### 5.2 Invalid outputs

| System | Strict invalid | Reasons |
|---|---|---|
| 0-shot baseline | 867 (100%) | all fenced |
| 4-shot baseline | 139 (16.0%, CI 13.6-18.5%) | 137 unknown types, 2 not JSON |
| Fine-tuned main | 4 (0.5%, CI 0.1-0.9%) | all 4 cut at the 256-token generation limit (long lists of names) |

### 5.3 Ablation: does label cleaning help?

Only the training rows differ: 15k cleaned rows vs 15k rows drawn with the same sampler and seed from the same
leakage-free pool with the original labels (leakage removal is a rule, not a variable). Same hyper-parameters,
seed, validation set and selection rule.

| | Micro F1 | PER | ORG | LOC |
|---|---|---|---|---|
| cleaned, seed 42 | 0.755 | 0.788 | 0.678 | 0.782 |
| cleaned, seed 1234 | 0.757 | 0.797 | 0.679 | 0.775 |
| uncleaned, seed 42 | 0.741 | 0.765 | 0.665 | 0.777 |
| cleaned s42 minus uncleaned | +0.015 [-0.007, +0.036], p = 0.09 | | | |
| cleaned s1234 minus uncleaned | +0.016 [-0.001, +0.034], p = 0.03 | | | |

Reading: the direction is the same for both seeds and for PER and ORG, but the effect is about the size of the noise.
We have one uncleaned seed, so we cannot separate a seed effect on that side. The honest summary is "cleaning
did not hurt, and may help by ~1.5 F1". A possible reason the effect is small, which we did not test: with 15k rows
the model may already average out much of the random noise, while the systematic errors it repeats (generic nouns,
government schemes as ORG; section 6) are only partly caught by our rules. The cleaning also changed the data's shape: 11.4% entity-free rows vs 9.4%, and 2.0 vs 2.2
entities per row. A bigger or more targeted test is in next steps.

### 5.4 Variance

Two seeds of the main configuration: 0.755 and 0.757. The bootstrap CI of a single model is about +-0.026, and the
paired CI of the seed difference is [-0.020, +0.016]. Gain over baseline: +0.276 [+0.244, +0.307]. **The gain is
far larger than both the seed noise and the test-sampling noise.** Differences between our fine-tuned variants are not.

### 5.5 Cost

| | Tokens / test sentence (sentence only) | Prompt tokens / sentence | Generated tokens / sentence | Test split time (867 rows, T4, fp32, batch 32 for 0-shot and fine-tuned, 16 for 4-shot) |
|---|---|---|---|---|
| Base 4-shot | 28.9 | 759 | 48.3 | 643 s (0.74 s / sentence) |
| Fine-tuned | 28.9 | 125 | 39.5 | **253 s (0.29 s / sentence)** |

### 5.6 Reproduction from the published adapter

`notebooks/04_reproduce_and_control.ipynb` cloned this repo in a fresh Kaggle session and downloaded the adapter
from the Hub. It then ran `python src/infer.py --adapter erharsh21/gemma-3-1b-it-hindi-ner-json-lora` on the test
split. All **867 of 867 raw outputs are identical** to the ones behind the reported numbers, and so is
`predictions.jsonl`. The scores match to the last digit (micro F1 0.7554, 4 invalid), as do the generated tokens
(34,280) and the inference time (251.6 s vs 253.0 s). Output: [`results/repro_from_hub/`](results/repro_from_hub/).

## 6. Error analysis

We tagged every error automatically (`src/error_analysis.py`), then read 40 random sentences with errors
(69 disagreements) by hand. Each disagreement got a verdict: [`results/error_analysis/ft_filtered_s42_reviewed.md`](results/error_analysis/ft_filtered_s42_reviewed.md).

| Kind | Count (of 69) | Example (test row) | What would fix it |
|---|---:|---|---|
| Non-entity tagged (generic noun, title, date, film or award name) | 17 | 602 प्रधानमंत्री x4 -> ORG; 481 स्कूल -> LOC; 723 भारत from "भारत रत्न" -> LOC | extend the spurious-entity rule to multi-token spans; more entity-free sentences (test 14%, our train 11%) |
| Span too short | 11 | 809 लिटन दास -> लिटन; 438 टी विनायक रवि रेड्डी -> रेड्डी | more long multi-part names; compare an encoder BIO tagger |
| Span too long (title or neighbour pulled in) | 6 | 695 स्वामी करपात्री, मंहत दिग्विजय नाथ | our title list lacks religious titles (स्वामी, महंत, शंकराचार्य) and एसपी: add and re-clean |
| Copy error (text changed) | 5 | 713 नागेश -> नाेश; 345 महारावल रतन सिंह -> राजन सिंह | snap predictions to the closest substring of the sentence |
| Repeated mention dropped | 4 | 865: BJP and ममता appear twice, predicted once | repeat an entity once per occurrence (tune on validation) |
| Nested entity: outer ORG lost | 3 | 594 नरेंद्र मोदी सरकार (ORG) -> नरेंद्र मोदी (PER) | rule or examples for "X सरकार", "X उच्च न्यायालय" |
| Entity missed | 2 | 616 एकलव्य स्टेडियम | more data |
| Wrong type, right span | 1 | 514 राहुल भट्ठा (a company) -> PER | context, more data |
| Output cut at 256 tokens | 1 | 755: 10 athletes, JSON cut mid-list | max_new_tokens 512; keep long training rows; repetition stop |
| **Gold error** (model right) | 5 | 514 पानीपत, 562 गंगा, 730 पार्थी not tagged in gold; 403 MSP tagged ORG | - |
| **Debatable** (convention) | 14 | 602 government schemes as ORG; 296 जम्मू - कश्मीर split in two; colleges ORG vs LOC | - |

What we learned:
- The remaining errors are mostly **span decisions, not types**: the type-agnostic F1 is 0.775, only 2 points
  above the typed F1.
- About **a quarter of the sampled "errors" are not clearly the model's**: the human-labelled test set also misses
  entities and is inconsistent on institutions and titles, and one "Hindi" test sentence is Marathi.
- All four invalid outputs are long lists cut at the generation limit, two of them stuck repeating one name.
  Together they hold 10% of the model's false negatives.
- Fine-tuning removed the base model's habit of inventing text: 2.8% of predicted entities are not in the
  sentence, vs 12% for the 4-shot baseline.

## 7. What did not work

- **0-shot prompting**: every one of 867 answers came wrapped in a code fence despite the instruction, so strict F1 is 0.
  Few-shot fixed the fences but not the label set (137 outputs used DATE, MONEY and similar types).
- **First smoke test: out of memory** in fp32 and fp16 at batch 8 (section 4). It was fixed without changing
  hyper-parameters.
- **Length-grouped batches made training oscillate.** We turned on `group_by_length` to cut padding. The sampler
  sorts each block of 50 steps from the longest to the shortest sentences. The shortest ones mostly have no entities,
  so the loss jumped from ~0.05 to ~0.45 at the start of every block (steps 60, 110, 160, ...), and the
  gradient norm fell to ~0.03 at its end. Checkpoints are saved every 150 steps, which is always the end of a block,
  so the checkpoints at steps 150 and 300 answered `{"entities": []}` for every validation sentence (val F1 0.000).
  The swings faded as the learning rate decayed.
  **Control run** (notebook 04): the main run again, changing only random instead of length-grouped batch order.
  - It trained smoothly. The spread of the logged training loss over the first 300 steps was 0.08 instead of 0.13.
    Eval loss at step 150 was 0.130 instead of 0.570, and validation F1 was 0.674 instead of 0.000.
  - It ended slightly better: eval loss 0.085 vs 0.089, validation F1 0.772 vs 0.754, test F1 0.771 vs 0.755.
    The test difference is +0.016 [-0.005, +0.037] (p = 0.06), as large as the cleaning effect and also inside the noise.
  - Its cost: 23% more training time (95 vs 77 min), from padding.

  Lesson: length grouping saves time but changes what the model sees at each step. With a high learning rate and a
  sorted block structure, it cost the early half of training. Our published adapter is still the pre-planned main run;
  choosing the control now, after seeing test scores, would be selection on test. Had the two orders been compared on
  validation first, the control would have been chosen (0.772 vs 0.754), and it is published as `runs/filtered_s42_nogroup`
  in the model repo. The ablation and seed runs all used length grouping, so their comparisons with each other stay
  like for like.
- **Label cleaning gave a small gain** (+0.015 F1, CI including zero; section 5.3). We dropped 19.5% of the rows,
  but at this sample size the model seems robust to the noise we could detect.
- **Two cleaning rules failed review and were changed.** (1) Relabelling a type conflict to the corpus-majority type
  also "fixed" correct, context-dependent types: in "हसन, कर्नाटक", हसन is a place, but the majority says PER.
  This became a DROP rule. (2) Repairing malformed BIO left garbage spans. This also became a DROP rule.
  A first 3-60 token length filter was removed because test has 1-2 token rows (2%) and rows over 60 tokens (1.4%).
- **The first near-duplicate rule over-counted**: it flagged 560 test rows, because stock phrases and very short test
  rows matched anything. Reading the pairs led to the separate broad (exclude) and strict (report) rules.
- **Lost logs.** The bundling cell of notebook 03 used a `!` shell line containing `$r`. IPython replaced it with a
  Python variable `r` left over from an earlier loop, so the zip held only one run's configs and logs. Test outputs
  were complete. Notebook 04 recovered the missing files from notebook 03's saved output, and the cell is now pure Python.
- **Generation limit**: 256 new tokens cut 4 long answers (section 6).

## 8. Next steps

**With one more week (same GPU):**
- Add the cheap, validation-tuned post-processing from the error analysis: snap to sentence substrings and repeat
  mentions. Raise the generation limit to 512 and add a stop rule for loops.
- Drop length grouping (section 7). Extend the cleaning: multi-token spurious spans, religious titles, "X सरकार" as
  ORG. Then repeat the ablation with random batch order and 3 seeds per arm, because one uncleaned seed is the
  weakest part of our evidence.
- Learning curve: 5k / 15k / 50k rows, to see where more noisy data stops helping.
- Hand-label 100-200 validation sentences, to measure the label noise by type and to select checkpoints on clean labels.
- Encoder baseline (IndicBERT / MuRIL token classification) on the same data, compared on F1, speed and cost.
  BIO tagging cannot produce copy errors or cut-off JSON.
- Train on a mix of entity-free sentences closer to the test's 14%.

**With a bigger GPU (bf16, 24-80 GB):** train in bf16, which Gemma 3 was trained in, at 2-3x the speed. Try a
larger model under the 2B limit with a decent Hindi tokenizer, or full fine-tuning of the 1B model. Use more data
(100k+) with several seeds per configuration, so that a 1-2 point ablation effect can be resolved.

## 9. Reproduce

**Test scores from the published adapter** (GPU with >= 8 GB; a Kaggle T4 takes ~5 min). Or run
`notebooks/04_reproduce_and_control.ipynb`, which does the same and compares line by line with `predictions.jsonl`.

```bash
git clone https://github.com/erharsh2104/hindi-ner-json && cd hindi-ner-json
pip install torch transformers==4.57.1 peft==0.17.1 accelerate==1.10.1 huggingface_hub jinja2 numpy
# downloads the base model, the adapter and the naamapadam test split, runs greedy decoding, writes outputs/repro/
python src/infer.py --adapter erharsh21/gemma-3-1b-it-hindi-ner-json-lora --out outputs/repro
python src/scorer.py --pred outputs/repro/predictions.jsonl          # strict scores of the predictions file
```

**Every table in this README from the committed outputs** (CPU only):

```bash
pip install -r requirements.txt
python src/scorer.py --pred predictions.jsonl                # main model, strict
python src/evaluate.py                                       # results/eval_summary.md: all systems, CIs, ablation, cost
python src/error_analysis.py --system ft_filtered_s42 --n 40 # error tags and the hand-read sample
pytest tests                                                 # scorer unit tests
```

**The whole pipeline from scratch:**

| Step | Command | Output |
|---|---|---|
| Card vs data | `python src/audit.py` | `results/audit.md` |
| Overlap and duplicates | `python src/overlap.py` | `results/overlap.json`, excluded ids |
| Tokenizer comparison | `python src/tokenizer_stats.py` | `results/tokenizer_stats.md` |
| Cleaning and sampling | `python src/clean.py` | `data/processed/*.jsonl`, `results/cleaning_report.md` |
| Leakage check | `python src/leakage_check.py` | `results/leakage_check.txt` |
| Publish the dataset | `python src/publish_dataset.py` | the HF dataset repo and card |
| Baseline (GPU) | `notebooks/01_baseline.ipynb` | `results/baseline_*` |
| Smoke test (GPU) | `notebooks/02_smoke_test.ipynb` | memory, speed, precision check |
| Train, select, test (GPU, ~3 h on 2x T4) | `notebooks/03_train_eval.ipynb` | adapters on the Hub, `results/ft_*` |
| Reproduction + control (GPU) | `notebooks/04_reproduce_and_control.ipynb` | section 5.6 |
| Model card | `python src/publish_model_card.py` | `docs/model_card.md` -> the Hub repo's README |
| Tables, error analysis | `python src/evaluate.py`, `python src/error_analysis.py` | `results/eval_summary.md`, `results/error_analysis/` |

The notebooks clone this repo and call the same `src/` scripts. Library versions are pinned in their first cell.

## 10. Repository layout

```
src/common.py            paths, data loading from the official zip, text normalisation
src/bio.py               BIO -> spans -> output JSON
src/audit.py             dataset card vs data
src/overlap.py           exact and near-duplicate overlap across train / validation / test
src/tokenizer_stats.py   Hindi tokenizer efficiency of candidate models
src/noise_rules.py       label-error detectors and fixes;  src/clean.py  applies them, samples, writes reports
src/leakage_check.py     final check of the published sets against test
src/publish_dataset.py   dataset card + upload
src/prompt.py            the one prompt (0-shot / 4-shot)
src/train.py             LoRA training (answer-only loss, memory fixes)
src/select_checkpoint.py checkpoint choice on validation F1
src/infer.py             generation + scoring for any split / adapter
src/scorer.py            the scorer (matching rules in its docstring)
src/evaluate.py          bootstrap CIs, paired comparisons, ablation, variance, cost
src/error_analysis.py    automatic error tags + seeded sample for reading
results/                 every number in this README
notebooks/               Kaggle notebooks 01-04
predictions.jsonl        main model's test predictions
DECISIONS.md             decision log with evidence
```

## 11. Resources and citations

- Dataset: A. Mhaske, H. Kedia, S. Doddapaneni, M. M. Khapra, P. Kumar, R. Murthy, A. Kunchukuttan.
  *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages.* ACL 2023. arXiv:2212.10168.
  https://huggingface.co/datasets/ai4bharat/naamapadam
- Model: Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786, 2025. https://huggingface.co/google/gemma-3-1b-it;
  ungated copy of the same weights: https://huggingface.co/unsloth/gemma-3-1b-it
- LoRA: E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685.
- Libraries: Hugging Face Transformers (T. Wolf et al., EMNLP 2020 System Demonstrations), PEFT
  (S. Mangrulkar et al., 2022, https://github.com/huggingface/peft), Accelerate, huggingface_hub, PyTorch, NumPy.
- Bootstrap: B. Efron and R. Tibshirani, *An Introduction to the Bootstrap*, 1993; paired bootstrap for NLP
  comparisons: P. Koehn, *Statistical Significance Tests for Machine Translation Evaluation*, EMNLP 2004;
  T. Berg-Kirkpatrick, D. Burkett, D. Klein, *An Empirical Investigation of Statistical Significance in NLP*, EMNLP 2012.
- BIO handling follows seqeval's convention for orphan I- tags (H. Nakayama, https://github.com/chakki-works/seqeval).
- Gemma 3 fp16 overflow: reported by Unsloth when adding Gemma 3 support (https://unsloth.ai/blog/gemma3); we did not
  use the Unsloth library.
- Compute: Kaggle notebooks, free tier (2x NVIDIA T4).
- Coding agent: **Claude Code** (Anthropic) was used throughout to write and debug code, design the analyses and draft
  this report. Every number comes from the scripts and outputs in this repo. The design decisions and the hand-read
  error verdicts were reviewed by me, and I can explain them line by line.
- No other templates or notebooks were copied. The training loop is the Hugging Face `Trainer` with a custom
  `compute_loss`.
