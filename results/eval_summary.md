# Test-set evaluation (867 sentences)

95% intervals: bootstrap over test sentences, 10,000 paired resamples (seed 0).
Strict = headline (whole output must be the exact JSON schema); lenient = fences stripped, items with unknown types dropped. An invalid output counts as no entities.

## Strict parsing

| System | Invalid JSON | Precision | Recall | Micro F1 [95% CI] | PER F1 | ORG F1 | LOC F1 |
|---|---|---|---|---|---|---|---|
| Base model, 0-shot prompt | 867 (100.0%) | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 |
| Base model, 4-shot prompt | 139 (16.0%) | 0.463 | 0.496 | 0.479 [0.453, 0.505] | 0.568 | 0.371 | 0.457 |
| LoRA, cleaned data, seed 42 (main) | 4 (0.5%) | 0.737 | 0.775 | 0.755 [0.729, 0.781] | 0.788 | 0.678 | 0.782 |
| LoRA, cleaned data, seed 1234 | 3 (0.4%) | 0.735 | 0.780 | 0.757 [0.735, 0.779] | 0.797 | 0.679 | 0.775 |
| LoRA, uncleaned data, seed 42 (ablation) | 2 (0.2%) | 0.724 | 0.758 | 0.741 [0.717, 0.764] | 0.765 | 0.665 | 0.777 |
| LoRA, cleaned data, seed 42, random batch order (control) | 2 (0.2%) | 0.747 | 0.798 | 0.771 [0.749, 0.793] | 0.812 | 0.690 | 0.792 |

## Lenient parsing

| System | Invalid JSON | Precision | Recall | Micro F1 [95% CI] | PER F1 | ORG F1 | LOC F1 |
|---|---|---|---|---|---|---|---|
| Base model, 0-shot prompt | 20 (2.3%) | 0.300 | 0.398 | 0.342 [0.318, 0.367] | 0.332 | 0.301 | 0.395 |
| Base model, 4-shot prompt | 2 (0.2%) | 0.454 | 0.566 | 0.504 [0.480, 0.528] | 0.586 | 0.387 | 0.505 |
| LoRA, cleaned data, seed 42 (main) | 4 (0.5%) | 0.737 | 0.775 | 0.755 [0.729, 0.781] | 0.788 | 0.678 | 0.782 |
| LoRA, cleaned data, seed 1234 | 3 (0.4%) | 0.735 | 0.780 | 0.757 [0.735, 0.779] | 0.797 | 0.679 | 0.775 |
| LoRA, uncleaned data, seed 42 (ablation) | 2 (0.2%) | 0.724 | 0.758 | 0.741 [0.717, 0.764] | 0.765 | 0.665 | 0.777 |
| LoRA, cleaned data, seed 42, random batch order (control) | 2 (0.2%) | 0.747 | 0.798 | 0.771 [0.749, 0.793] | 0.812 | 0.690 | 0.792 |

## Per-type F1 with 95% CI (strict)

| System | PER | ORG | LOC |
|---|---|---|---|
| Base model, 0-shot prompt | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Base model, 4-shot prompt | 0.568 [0.528, 0.608] | 0.371 [0.328, 0.414] | 0.457 [0.410, 0.503] |
| LoRA, cleaned data, seed 42 (main) | 0.788 [0.746, 0.831] | 0.678 [0.631, 0.721] | 0.782 [0.746, 0.815] |
| LoRA, cleaned data, seed 1234 | 0.797 [0.762, 0.832] | 0.679 [0.636, 0.720] | 0.775 [0.739, 0.809] |
| LoRA, uncleaned data, seed 42 (ablation) | 0.765 [0.725, 0.806] | 0.665 [0.624, 0.704] | 0.777 [0.742, 0.810] |
| LoRA, cleaned data, seed 42, random batch order (control) | 0.812 [0.773, 0.850] | 0.690 [0.651, 0.726] | 0.792 [0.758, 0.824] |

## Paired comparisons (difference in micro F1, A minus B)

| Comparison | Strict ΔF1 [95% CI] | p (A not better) | Lenient ΔF1 [95% CI] | p (A not better) |
|---|---|---|---|---|
| Fine-tuned (main) vs best baseline | +0.276 [+0.244, +0.307] | 0.0000 | +0.251 [+0.221, +0.281] | 0.0000 |
| Fine-tuned (seed 1234) vs best baseline | +0.278 [+0.252, +0.305] | 0.0000 | +0.253 [+0.228, +0.278] | 0.0000 |
| Ablation: cleaned vs uncleaned training data | +0.015 [-0.007, +0.036] | 0.0921 | +0.015 [-0.007, +0.036] | 0.0921 |
| Ablation, second seed of the cleaned run | +0.016 [-0.001, +0.034] | 0.0292 | +0.016 [-0.001, +0.034] | 0.0292 |
| Seed 42 vs seed 1234 (same data) | -0.002 [-0.020, +0.016] | 0.5683 | -0.002 [-0.020, +0.016] | 0.5683 |
| Control: random vs length-grouped batch order | +0.016 [-0.005, +0.037] | 0.0636 | +0.016 [-0.005, +0.037] | 0.0636 |

## Seed variance (cleaned data, 2 seeds)

- strict: F1 ft_filtered_s42 = 0.755, ft_filtered_s1234 = 0.757; mean 0.756, difference 0.002
- lenient: F1 ft_filtered_s42 = 0.755, ft_filtered_s1234 = 0.757; mean 0.756, difference 0.002

## Invalid-output reasons (strict)

| System | Reasons |
|---|---|
| Base model, 0-shot prompt | fenced 867 |
| Base model, 4-shot prompt | unknown_type 137, not_json 2 |
| LoRA, cleaned data, seed 42 (main) | not_json 4 |
| LoRA, cleaned data, seed 1234 | not_json 3 |
| LoRA, uncleaned data, seed 42 (ablation) | not_json 2 |
| LoRA, cleaned data, seed 42, random batch order (control) | not_json 2 |

## Cost (Kaggle T4, fp32, greedy decoding, 867 test sentences)

| System | Inference s | ms / sentence | Prompt tokens / sentence | Generated tokens / sentence | Training |
|---|---|---|---|---|---|
| Base model, 0-shot prompt | 358 | 413 | 125 | 62.9 | - |
| Base model, 4-shot prompt | 643 | 741 | 759 | 48.3 | - |
| LoRA, cleaned data, seed 42 (main) | 253 | 292 | 125 | 39.5 | 77 min, 933 steps, peak 8.05 GB |
| LoRA, cleaned data, seed 1234 | 254 | 293 | 125 | 39.3 | 77 min, 933 steps, peak 7.85 GB |
| LoRA, uncleaned data, seed 42 (ablation) | 226 | 261 | 125 | 39.1 | 82 min, 926 steps, peak 8.27 GB |
| LoRA, cleaned data, seed 42, random batch order (control) | 242 | 280 | 125 | 39.6 | 95 min, 933 steps, peak 6.11 GB |
