"""Upload docs/model_card.md as the README of the adapter repo on the Hugging Face Hub.

Needs a write token (`hf auth login` or HF_TOKEN). The adapters themselves are pushed by notebooks/03 and 04.

Usage
  python src/publish_model_card.py [--repo erharsh21/gemma-3-1b-it-hindi-ner-json-lora]
"""
from __future__ import annotations

import argparse

from huggingface_hub import HfApi

from common import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="erharsh21/gemma-3-1b-it-hindi-ner-json-lora")
    a = ap.parse_args()
    HfApi().upload_file(path_or_fileobj=str(ROOT / "docs" / "model_card.md"), path_in_repo="README.md",
                        repo_id=a.repo, commit_message="Model card")
    print(f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
