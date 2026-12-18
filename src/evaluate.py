"""Task 13: the test-set results table, with uncertainty, ablation, seed variance and cost.

For every system that has results/<system>/raw_outputs.jsonl (baseline prompts and fine-tuned adapters) it
re-scores the raw model text with src/scorer.py (strict = headline, lenient = best fair reading), so every
number comes from one scorer and one set of matching rules.

Uncertainty: bootstrap over test sentences (10,000 resamples, seed 0). The SAME resamples are used for all
systems, so differences between two systems are paired: their 95% interval and a one-sided p-value
(share of resamples in which system A is not better than B) come from the same draws.
Seed variance: two training seeds of the main configuration (only two, so the spread is indicative).

Writes results/eval_summary.json and results/eval_summary.md (tables used in the README).

Usage
  python src/evaluate.py                  # uses whatever systems exist under results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import ENTITY_TYPES, ROOT
from scorer import gold_for, invalid_reason, parse_output, read_jsonl, score_raw, sentence_counts

SYSTEMS = [
    ("baseline_0shot", "Base model, 0-shot prompt"),
    ("baseline_4shot", "Base model, 4-shot prompt"),
    ("ft_filtered_s42", "LoRA, cleaned data, seed 42 (main)"),
    ("ft_filtered_s1234", "LoRA, cleaned data, seed 1234"),
    ("ft_unfiltered_s42", "LoRA, uncleaned data, seed 42 (ablation)"),
    ("ft_filtered_s42_nogroup", "LoRA, cleaned data, seed 42, random batch order (control)"),
]
COMPARISONS = [
    ("ft_filtered_s42", "baseline_4shot", "Fine-tuned (main) vs best baseline"),
    ("ft_filtered_s1234", "baseline_4shot", "Fine-tuned (seed 1234) vs best baseline"),
    ("ft_filtered_s42", "ft_unfiltered_s42", "Ablation: cleaned vs uncleaned training data"),
    ("ft_filtered_s1234", "ft_unfiltered_s42", "Ablation, second seed of the cleaned run"),
    ("ft_filtered_s42", "ft_filtered_s1234", "Seed 42 vs seed 1234 (same data)"),
    ("ft_filtered_s42_nogroup", "ft_filtered_s42", "Control: random vs length-grouped batch order"),
]
TRAIN_RUN = {"ft_filtered_s42": "filtered_s42", "ft_filtered_s1234": "filtered_s1234",
             "ft_unfiltered_s42": "unfiltered_s42", "ft_filtered_s42_nogroup": "filtered_s42_nogroup"}
MODES = ("strict", "lenient")
N_BOOT = 10_000


def f1_of(c: np.ndarray) -> np.ndarray:
    """c[..., 0:3] = tp, fp, fn  ->  F1 = 2TP / (2TP + FP + FN)  (0 when undefined)."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def counts_matrix(golds, preds) -> np.ndarray:
    """(n_sentences, n_types, 3) array of tp, fp, fn."""
    out = np.zeros((len(golds), len(ENTITY_TYPES), 3))
    for i, (g, p) in enumerate(zip(golds, preds)):
        c = sentence_counts(g, p)
        for j, t in enumerate(ENTITY_TYPES):
            out[i, j] = (c[t]["tp"], c[t]["fp"], c[t]["fn"])
    return out


def ci(x: np.ndarray) -> list[float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def load_system(res_dir: Path, name: str, golds) -> dict | None:
    path = res_dir / name / "raw_outputs.jsonl"
    if not path.exists():
        return None
    raws = [r["raw"] for r in sorted(read_jsonl(path), key=lambda r: r["idx"])]
    assert len(raws) == len(golds), f"{name}: {len(raws)} outputs for {len(golds)} test rows"
    sysd = {"raws": raws, "meta": {}, "modes": {}}
    meta = res_dir / name / "meta.json"
    if meta.exists():
        sysd["meta"] = json.loads(meta.read_text(encoding="utf-8"))
    for mode in MODES:
        preds = [parse_output(r, mode) for r in raws]
        sysd["modes"][mode] = {"counts": counts_matrix(golds, preds),
                               "invalid": np.array([p is None for p in preds], dtype=float)}
    return sysd


def fmt_ci(point: float, c: list[float]) -> str:
    return f"{point:.3f} [{c[0]:.3f}, {c[1]:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    res_dir = Path(a.results)

    sents, golds = gold_for("test")
    n = len(golds)
    systems = {}
    for name, label in SYSTEMS:
        s = load_system(res_dir, name, golds)
        if s is None:
            print(f"(skip {name}: no raw_outputs.jsonl)")
            continue
        s["label"] = label
        systems[name] = s

    rng = np.random.default_rng(0)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=a.n_boot).astype(np.float64)   # (B, n) resample weights

    summary = {"n_test_sentences": n, "n_bootstrap": a.n_boot, "bootstrap_seed": 0, "systems": {}, "comparisons": []}
    boot_f1 = {}   # (system, mode) -> (B,) overall micro F1
    for name, s in systems.items():
        ref = score_raw(s["raws"], gold=(sents, golds))          # the scorer's own numbers (sanity check below)
        entry = {"label": s["label"], "invalid_reasons": ref["strict"].get("invalid_reasons", {})}
        for mode in MODES:
            C, inv = s["modes"][mode]["counts"], s["modes"][mode]["invalid"]
            tot = C.sum(0)                                           # (types, 3)
            overall = tot.sum(0)
            f1 = float(f1_of(overall))
            assert abs(f1 - ref[mode]["scores"]["overall_micro"]["f1"]) < 1e-3, (name, mode)
            B = (W @ C.reshape(n, -1)).reshape(-1, len(ENTITY_TYPES), 3)   # (B, types, 3)
            bf1 = f1_of(B.sum(1))
            boot_f1[(name, mode)] = bf1
            per_type = {}
            for j, t in enumerate(ENTITY_TYPES):
                per_type[t] = {**ref[mode]["scores"][t], "f1_ci95": ci(f1_of(B[:, j]))}
            entry[mode] = {
                "invalid_outputs": int(inv.sum()), "invalid_share": round(float(inv.mean()), 4),
                "invalid_share_ci95": ci(W @ inv / n),
                "overall_micro": {**ref[mode]["scores"]["overall_micro"], "f1_ci95": ci(bf1)},
                "macro_f1": ref[mode]["scores"]["macro_f1"],
                "per_type": per_type,
                "predicted_text_not_in_sentence": ref[mode]["diagnostics"]["predicted_text_not_in_sentence"],
                "predicted_entities": ref[mode]["diagnostics"]["predicted_entities"],
                "type_agnostic_f1": ref[mode]["diagnostics"]["type_agnostic"]["f1"],
            }
        m = s["meta"]
        if m:
            entry["cost"] = {k: m.get(k) for k in ("gpu", "dtype", "batch_size", "inference_seconds",
                                                   "prompt_tokens_total", "generated_tokens_total",
                                                   "avg_tokens_per_sentence")}
            entry["cost"]["ms_per_sentence"] = round(1000 * m["inference_seconds"] / n, 1)
            entry["cost"]["prompt_tokens_per_sentence"] = round(m["prompt_tokens_total"] / n, 1)
            entry["cost"]["generated_tokens_per_sentence"] = round(m["generated_tokens_total"] / n, 1)
        rc = res_dir / "runs" / TRAIN_RUN.get(name, "-") / "run_config.json"
        if rc.exists():
            r = json.loads(rc.read_text(encoding="utf-8"))
            entry["training"] = {k: r.get(k) for k in ("train_seconds", "peak_gpu_mem_gb", "global_steps",
                                                       "train_rows", "train_tokens_total", "dtype", "gpu", "seed")}
        sel = res_dir / "runs" / TRAIN_RUN.get(name, "-") / "selection.json"
        if sel.exists():
            entry["selected_checkpoint"] = json.loads(sel.read_text(encoding="utf-8"))["chosen"]
        summary["systems"][name] = entry

    for a_name, b_name, label in COMPARISONS:
        if a_name not in systems or b_name not in systems:
            continue
        comp = {"a": a_name, "b": b_name, "label": label}
        for mode in MODES:
            d = boot_f1[(a_name, mode)] - boot_f1[(b_name, mode)]
            point = (summary["systems"][a_name][mode]["overall_micro"]["f1"]
                     - summary["systems"][b_name][mode]["overall_micro"]["f1"])
            comp[mode] = {"delta_f1": round(point, 4), "ci95": ci(d), "p_a_not_better": round(float((d <= 0).mean()), 4)}
        summary["comparisons"].append(comp)

    seeds = [k for k in ("ft_filtered_s42", "ft_filtered_s1234") if k in systems]
    if len(seeds) == 2:
        summary["seed_variance"] = {}
        for mode in MODES:
            f = [summary["systems"][k][mode]["overall_micro"]["f1"] for k in seeds]
            summary["seed_variance"][mode] = {"f1_by_seed": dict(zip(seeds, f)), "mean": round(float(np.mean(f)), 4),
                                              "abs_diff": round(abs(f[0] - f[1]), 4)}

    (res_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(summary)
    (res_dir / "eval_summary.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(s: dict) -> str:
    L = [f"# Test-set evaluation ({s['n_test_sentences']} sentences)", "",
         f"95% intervals: bootstrap over test sentences, {s['n_bootstrap']:,} paired resamples (seed {s['bootstrap_seed']}).",
         "Strict = headline (whole output must be the exact JSON schema); lenient = fences stripped, "
         "items with unknown types dropped. An invalid output counts as no entities.", ""]
    for mode in MODES:
        L += [f"## {mode.capitalize()} parsing", "",
              "| System | Invalid JSON | Precision | Recall | Micro F1 [95% CI] | PER F1 | ORG F1 | LOC F1 |",
              "|---|---|---|---|---|---|---|---|"]
        for name, e in s["systems"].items():
            m = e[mode]
            o = m["overall_micro"]
            pt = " | ".join(f"{m['per_type'][t]['f1']:.3f}" for t in ENTITY_TYPES)
            L.append(f"| {e['label']} | {m['invalid_outputs']} ({100 * m['invalid_share']:.1f}%) | "
                     f"{o['precision']:.3f} | {o['recall']:.3f} | {fmt_ci(o['f1'], o['f1_ci95'])} | {pt} |")
        L.append("")
    L += ["## Per-type F1 with 95% CI (strict)", "", "| System | PER | ORG | LOC |", "|---|---|---|---|"]
    for name, e in s["systems"].items():
        pt = e["strict"]["per_type"]
        L.append(f"| {e['label']} | " + " | ".join(fmt_ci(pt[t]["f1"], pt[t]["f1_ci95"]) for t in ENTITY_TYPES) + " |")
    L.append("")
    if s["comparisons"]:
        L += ["## Paired comparisons (difference in micro F1, A minus B)", "",
              "| Comparison | Strict ΔF1 [95% CI] | p (A not better) | Lenient ΔF1 [95% CI] | p (A not better) |",
              "|---|---|---|---|---|"]
        for c in s["comparisons"]:
            st, le = c["strict"], c["lenient"]
            L.append(f"| {c['label']} | {st['delta_f1']:+.3f} [{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}] | "
                     f"{st['p_a_not_better']:.4f} | {le['delta_f1']:+.3f} [{le['ci95'][0]:+.3f}, {le['ci95'][1]:+.3f}] | "
                     f"{le['p_a_not_better']:.4f} |")
        L.append("")
    if "seed_variance" in s:
        L += ["## Seed variance (cleaned data, 2 seeds)", ""]
        for mode in MODES:
            v = s["seed_variance"][mode]
            L.append(f"- {mode}: F1 {', '.join(f'{k} = {f:.3f}' for k, f in v['f1_by_seed'].items())}; "
                     f"mean {v['mean']:.3f}, difference {v['abs_diff']:.3f}")
        L.append("")
    L += ["## Invalid-output reasons (strict)", "", "| System | Reasons |", "|---|---|"]
    for name, e in s["systems"].items():
        r = ", ".join(f"{k} {v}" for k, v in sorted(e["invalid_reasons"].items(), key=lambda x: -x[1])) or "none"
        L.append(f"| {e['label']} | {r} |")
    L.append("")
    L += ["## Cost (Kaggle T4, fp32, greedy decoding, 867 test sentences)", "",
          "| System | Inference s | ms / sentence | Prompt tokens / sentence | Generated tokens / sentence | Training |",
          "|---|---|---|---|---|---|"]
    for name, e in s["systems"].items():
        c = e.get("cost")
        if not c:
            continue
        tr = e.get("training")
        tr_s = f"{tr['train_seconds'] / 60:.0f} min, {tr['global_steps']} steps, peak {tr['peak_gpu_mem_gb']} GB" if tr else "-"
        L.append(f"| {e['label']} | {c['inference_seconds']:.0f} | {c['ms_per_sentence']:.0f} | "
                 f"{c['prompt_tokens_per_sentence']:.0f} | {c['generated_tokens_per_sentence']:.1f} | {tr_s} |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
