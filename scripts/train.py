#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from molecule_ft.device import training_device
from molecule_ft.modeling import DEFAULT_MODEL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_dataset(path: Path, task: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if not {"smiles", "label"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain smiles and label columns.")
    if task == "classification" and not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("Binary classification labels must be 0 or 1.")
    frame["label"] = frame["label"].astype(float if task == "regression" else int)
    return frame


def main() -> None:
    args = parse_args()
    device = training_device()
    print(f"Training device: {device}")

    train_frame = read_dataset(args.data_dir / "train.csv", args.task)
    validation_frame = read_dataset(args.data_dir / "validation.csv", args.task)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch: dict[str, list]) -> dict[str, list]:
        return tokenizer(
            batch["smiles"],
            truncation=True,
            padding=False,
            max_length=args.max_length,
        )

    train_dataset = Dataset.from_pandas(train_frame).rename_column("label", "labels")
    validation_dataset = Dataset.from_pandas(validation_frame).rename_column("label", "labels")
    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["smiles"])
    validation_dataset = validation_dataset.map(
        tokenize, batched=True, remove_columns=["smiles"]
    )

    num_labels = 1 if args.task == "regression" else 2
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=num_labels,
        problem_type=(
            "regression" if args.task == "regression" else "single_label_classification"
        ),
    )
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=["query", "value"],
        bias="none",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def compute_metrics(evaluation) -> dict[str, float]:
        logits, labels = evaluation.predictions, evaluation.label_ids
        if args.task == "regression":
            predictions = logits.squeeze()
            return {
                "mae": float(mean_absolute_error(labels, predictions)),
                "rmse": float(mean_squared_error(labels, predictions) ** 0.5),
            }
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
        }

    metric = "rmse" if args.task == "regression" else "f1"
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        greater_is_better=False if metric == "rmse" else True,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        fp16=False,
        bf16=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "task": args.task,
                "num_labels": num_labels,
                "max_length": args.max_length,
            },
            indent=2,
        )
    )
    print(f"Best LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

