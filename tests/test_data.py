from molecule_ft.data import canonicalize_smiles, scaffold_split

import pandas as pd


def test_canonicalize_smiles() -> None:
    assert canonicalize_smiles("OCC") == "CCO"
    assert canonicalize_smiles("not-smiles") is None


def test_scaffold_split_partitions_every_row() -> None:
    frame = pd.DataFrame(
        {
            "smiles": [f"C{'C' * index}" for index in range(20)],
            "label": [index % 2 for index in range(20)],
        }
    )
    partitions = scaffold_split(frame)
    assert sum(map(len, partitions)) == len(frame)
    partitioned_smiles = pd.concat(partitions)["smiles"].tolist()
    assert sorted(partitioned_smiles) == sorted(frame["smiles"].tolist())

