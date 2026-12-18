"""Task 12: pick the checkpoint of a run by entity F1 on the validation selection set. Needs a GPU.

Only validation data is used (data/processed/val_select.jsonl: 300 validation rows with test overlap
removed and labels repaired by the same rules as the training data). The test split is never read here.
Score = strict micro F1 (same scorer as the report); ties go to the earlier checkpoint.

Example
  python src/select_checkpoint.py --run runs/filtered_s42
Writes runs/<run>/selection.json and copies the chosen adapter to runs/<run>/best/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--val", default="data/processed/val_select.jsonl")
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()

    run = Path(a.run)
    ckpts = sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if (run / "final").exists():
        ckpts.append(run / "final")
    results = []
    for ck in ckpts:
        out = run / "val_eval" / ck.name
        if not (out / "scores.json").exists():
            subprocess.run([sys.executable, str(HERE / "infer.py"), "--model", a.model, "--adapter", str(ck),
                            "--data", a.val, "--batch-size", str(a.batch_size), "--out", str(out)], check=True)
        s = json.loads((out / "scores.json").read_text(encoding="utf-8"))["strict"]
        results.append({"checkpoint": ck.name, "val_f1": s["scores"]["overall_micro"]["f1"],
                         "val_invalid": s["invalid_outputs"],
                         **{f"val_f1_{t}": s["scores"][t]["f1"] for t in ("PER", "ORG", "LOC")}})
        print(results[-1], flush=True)

    best = max(results, key=lambda r: r["val_f1"])          # max() keeps the first of equal values
    (run / "selection.json").write_text(json.dumps({"chosen": best, "all": results}, indent=1))
    dst = run / "best"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(run / best["checkpoint"], dst)
    print("chosen:", best)


if __name__ == "__main__":
    main()
