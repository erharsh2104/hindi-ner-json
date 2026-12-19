---
base_model: google/gemma-3-1b-it
library_name: peft
license: gemma
language:
- hi
pipeline_tag: text-generation
datasets:
- erharsh21/naamapadam-hi-ner-json-clean
- ai4bharat/naamapadam
tags:
- lora
- named-entity-recognition
- hindi
- json
- gemma3
---

# gemma-3-1b-it Hindi NER -> JSON (LoRA adapter)

A LoRA adapter for [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it) that extracts named
entities from a Hindi sentence and answers with exactly this JSON:

```json
{"entities": [{"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]}
```

`type` is one of PER (person), ORG (organisation), LOC (location). A sentence without entities gives
`{"entities": []}`. The adapter was trained on 15,000 automatically cleaned rows of the machine-labelled
[naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) Hindi train split, and evaluated on its
human-labelled test split. Code, report and every number: https://github.com/erharsh2104/hindi-ner-json

## Results (naamapadam `hi` test, 867 sentences, strict JSON parsing)

| System | Invalid JSON | Precision | Recall | Micro F1 [95% bootstrap CI] | PER | ORG | LOC |
|---|---|---|---|---|---|---|---|
| gemma-3-1b-it, 4-shot prompt (no fine-tuning) | 16.0% | 0.463 | 0.496 | 0.479 [0.453, 0.505] | 0.568 | 0.371 | 0.457 |
| **this adapter** (cleaned data, seed 42) | **0.5%** | **0.737** | **0.775** | **0.755** [0.729, 0.781] | 0.788 | 0.678 | 0.782 |
| `runs/filtered_s1234` (same data, seed 1234) | 0.4% | 0.735 | 0.780 | 0.757 [0.735, 0.779] | 0.797 | 0.679 | 0.775 |
| `runs/unfiltered_s42` (original noisy labels, ablation) | 0.2% | 0.724 | 0.758 | 0.741 [0.717, 0.764] | 0.765 | 0.665 | 0.777 |
| `runs/filtered_s42_nogroup` (random batch order, post-hoc control) | 0.2% | 0.747 | 0.798 | 0.771 [0.749, 0.793] | 0.812 | 0.690 | 0.792 |

Gain over the 4-shot base model: +0.276 F1, paired bootstrap 95% CI [+0.244, +0.307].
Matching is an exact match on (normalised text, type) per sentence, with multiset counting of repeated mentions.
Normalisation is NFC, zero-width characters removed, whitespace collapsed and edge punctuation stripped.
An invalid output counts as no predictions. The full rules are in the repo's `src/scorer.py`.

## How to use

The prompt must be the one used in training: zero-shot, one user turn.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "unsloth/gemma-3-1b-it"        # ungated copy of google/gemma-3-1b-it (identical weights)
ADAPTER = "erharsh21/gemma-3-1b-it-hindi-ner-json-lora"

INSTRUCTION = (
    "Extract the named entities from the Hindi sentence below.\n"
    "Entity types: PER (person), ORG (organisation), LOC (location).\n"
    "Copy each entity's text exactly as it appears in the sentence.\n"
    'Answer with JSON only (no code fences), in this format: {"entities": [{"text": "...", "type": "PER"}]}\n'
    'If there are no entities, answer {"entities": []}.'
)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="eager")
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

sentence = "कांग्रेस नेता राहुल गांधी ने आज लखनऊ में एक रैली को संबोधित किया ।"
prompt = tok.apply_chat_template([{"role": "user", "content": f"{INSTRUCTION}\n\nSentence: {sentence}"}],
                                 tokenize=False, add_generation_prompt=True)
enc = tok(prompt, return_tensors="pt", add_special_tokens=False)   # the template already adds <bos>
eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")]
out = model.generate(**enc, max_new_tokens=256, do_sample=False, eos_token_id=eos)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

To reproduce the test scores, run `python src/infer.py --adapter erharsh21/gemma-3-1b-it-hindi-ner-json-lora --out outputs/repro`
from the GitHub repo (it reads the test split, batches with left padding, decodes greedily and scores).

## Training

| | |
|---|---|
| Base model | `google/gemma-3-1b-it` (1B parameters per its card), loaded from `unsloth/gemma-3-1b-it` |
| Data | [erharsh21/naamapadam-hi-ner-json-clean](https://huggingface.co/datasets/erharsh21/naamapadam-hi-ner-json-clean): 15,000 rows sampled from 793,185 rows that passed the label-noise rules; every train row that overlaps the test split (exactly or as a near-duplicate) was removed first |
| Method | LoRA r = 16, alpha = 32, dropout 0.05 on q/k/v/o/gate/up/down (13.0M trainable parameters) |
| Loss | cross-entropy on the answer tokens only |
| Schedule | 1 epoch (933 steps), AdamW, lr 2e-4, cosine, 3% warm-up, effective batch 16, max length 320 tokens |
| Precision / hardware | fp32 on one NVIDIA T4 (Kaggle), gradient checkpointing, 77 min, peak 8.05 GB |
| Checkpoint | step 900 of 933, chosen by strict F1 on 300 validation rows with all test-overlapping rows removed (the test split was never used for selection) |

Folders: the repository root is the main adapter. `runs/filtered_s1234` is a second seed, and `runs/unfiltered_s42` is
the ablation trained on the original labels. `runs/filtered_s42_nogroup` is a later control run: the main run with
random instead of length-grouped batch order. It trained more smoothly and scored 0.771 test F1 (+0.016, 95% CI
[-0.005, +0.037]). It is not the main adapter because it was run after the test scores were known.

## Limitations

- About 25% of the remaining disagreements with gold in a hand-read sample were gold errors or debatable
  conventions. Of the clear model errors, the most common are: tagging generic nouns or titles (प्रधानमंत्री,
  स्कूल), dropping part of a long name, and keeping religious titles inside PER spans (स्वामी, महंत).
- Very long lists of names can hit the 256-token generation limit and produce cut-off JSON. Use `max_new_tokens=512`.
- The training labels are machine-projected from English and still noisy after cleaning. Government schemes and
  similar names are often tagged ORG, while the test convention does not tag them.
- Trained on Hindi news-style text; other domains and other languages are untested.

## Licence and citation

Use of the adapter is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), since it modifies Gemma.
Data: naamapadam (Mhaske et al., ACL 2023, arXiv:2212.10168). Its card says CC0; its loading script says CC BY-NC 4.0.
