#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from molecule_ft.data import canonicalize_smiles, save_splits, scaffold_split

DATASETS = {
    "bbbp": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "smiles",
        "p_np",
    ),
    "esol": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/ESOL.csv",
        "smiles",
        "measured log solubility in mols per litre",
    ),
    "freesolv": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/freesolv.csv",
        "smiles",
        "expt",
    ),
    "lipophilicity": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        "smiles",
        "exp",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-csv", type=Path)
    source.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--smiles-column")
    parser.add_argument("--label-column")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset:
        source, smiles_column, label_column = DATASETS[args.dataset]
        frame = pd.read_csv(source)
    else:
        source = str(args.input_csv)
        smiles_column = args.smiles_column or "smiles"
        label_column = args.label_column or "label"
        frame = pd.read_csv(args.input_csv)

    missing = {smiles_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")

    cleaned = frame[[smiles_column, label_column]].copy()
    cleaned.columns = ["smiles", "label"]
    cleaned["smiles"] = cleaned["smiles"].map(canonicalize_smiles)
    cleaned["label"] = pd.to_numeric(cleaned["label"], errors="coerce")
    cleaned = cleaned.dropna().drop_duplicates("smiles").reset_index(drop=True)
    if len(cleaned) < 10:
        raise ValueError("At least 10 valid, unique molecules are required for splitting.")

    train, validation, test = scaffold_split(cleaned, seed=args.seed)
    if min(map(len, (train, validation, test))) == 0:
        raise ValueError("Scaffold split produced an empty partition; add more diverse molecules.")

    save_splits(train, validation, test, args.output_dir)
    print(f"Source: {source}")
    print(
        f"Prepared {len(cleaned)} molecules: "
        f"train={len(train)}, validation={len(validation)}, test={len(test)}"
    )
    print(f"Files written to: {args.output_dir}")


if __name__ == "__main__":
    main()

