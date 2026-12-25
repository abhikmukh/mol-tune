from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def canonicalize_smiles(smiles: object) -> str | None:
    if not isinstance(smiles, str):
        return None
    molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None:
        return None
    try:
        return Chem.MolToSmiles(molecule, canonical=True)
    except ValueError:
        return None


def scaffold_key(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)


def scaffold_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, smiles in frame["smiles"].items():
        groups[scaffold_key(smiles)].append(index)

    buckets = list(groups.values())
    rng = np.random.default_rng(seed)
    buckets.sort(key=len, reverse=True)
    for bucket in buckets:
        if len(bucket) == 1:
            continue
        rng.shuffle(bucket)

    total = len(frame)
    targets = np.array(
        [
            total * train_fraction,
            total * validation_fraction,
            total * (1.0 - train_fraction - validation_fraction),
        ]
    )
    selected: list[list[int]] = [[], [], []]
    counts = np.zeros(3, dtype=int)

    for bucket in buckets:
        deficit = targets - counts
        destination = int(np.argmax(deficit))
        selected[destination].extend(bucket)
        counts[destination] += len(bucket)

    return tuple(frame.loc[indices].reset_index(drop=True) for indices in selected)


def save_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

