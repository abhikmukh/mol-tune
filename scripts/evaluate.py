#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from molecule_ft.data import canonicalize_smiles
from molecule_ft.device import training_device
from molecule_ft.modeling import load_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, config = load_adapter(args.model_dir)
    device = training_device()
    model.to(device)

    frame = pd.read_csv(args.test_file)
    frame["smiles"] = frame["smiles"].map(canonicalize_smiles)
    frame = frame.dropna(subset=["smiles", "label"])
    labels = frame["label"].to_numpy()
    logits: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, len(frame), args.batch_size):
            batch = tokenizer(
                frame["smiles"].iloc[start : start + args.batch_size].tolist(),
                padding=True,
                truncation=True,
                max_length=config["max_length"],
                return_tensors="pt",
            ).to(device)
            logits.append(model(**batch).logits.detach().cpu().numpy())

    all_logits = np.concatenate(logits)
    if config["task"] == "regression":
        predictions = all_logits.squeeze()
        print(f"MAE:  {mean_absolute_error(labels, predictions):.6f}")
        print(f"RMSE: {mean_squared_error(labels, predictions) ** 0.5:.6f}")
        print(f"R²:   {r2_score(labels, predictions):.6f}")
        return

    probabilities = torch.softmax(torch.from_numpy(all_logits), dim=-1)[:, 1].numpy()
    predictions = (probabilities >= 0.5).astype(int)
    print(f"ROC-AUC:  {roc_auc_score(labels, probabilities):.6f}")
    print(f"Accuracy: {accuracy_score(labels, predictions):.6f}")
    print(f"F1:       {f1_score(labels, predictions, zero_division=0):.6f}")


if __name__ == "__main__":
    main()

