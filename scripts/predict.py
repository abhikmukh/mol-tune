#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from molecule_ft.data import canonicalize_smiles
from molecule_ft.device import training_device
from molecule_ft.modeling import load_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", nargs="+")
    source.add_argument("--input-csv", type=Path)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--output-csv", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smiles is not None:
        frame = pd.DataFrame({"smiles": args.smiles})
    else:
        frame = pd.read_csv(args.input_csv)
        if args.smiles_column not in frame.columns:
            raise ValueError(f"Missing column: {args.smiles_column}")
        frame = frame.rename(columns={args.smiles_column: "smiles"})

    frame["canonical_smiles"] = frame["smiles"].map(canonicalize_smiles)
    invalid_count = int(frame["canonical_smiles"].isna().sum())
    valid = frame.dropna(subset=["canonical_smiles"]).copy()
    if valid.empty:
        raise ValueError("No valid SMILES strings were provided.")

    model, tokenizer, config = load_adapter(args.model_dir)
    device = training_device()
    model.to(device)
    encoded = tokenizer(
        valid["canonical_smiles"].tolist(),
        padding=True,
        truncation=True,
        max_length=config["max_length"],
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        logits = model(**encoded).logits.cpu()

    if config["task"] == "regression":
        valid["prediction"] = logits.squeeze(-1).numpy()
    else:
        probabilities = torch.softmax(logits, dim=-1)[:, 1]
        valid["probability"] = probabilities.numpy()
        valid["prediction"] = (probabilities >= 0.5).int().numpy()

    print(valid.to_string(index=False))
    if invalid_count:
        print(f"Skipped {invalid_count} invalid SMILES.")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        valid.to_csv(args.output_csv, index=False)
        print(f"Predictions written to: {args.output_csv}")


if __name__ == "__main__":
    main()

