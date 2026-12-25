#!/usr/bin/env python3
from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

DEFAULT_MODEL = "DeepChem/ChemBERTa-77M-MLM"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    location = snapshot_download(repo_id=args.model, local_dir=args.output_dir)
    print(f"Model available at: {location}")


if __name__ == "__main__":
    main()

