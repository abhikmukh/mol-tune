# Molecule Property Fine-Tuning

A small, runnable project for fine-tuning a SMILES language model with LoRA for
binary classification or regression on a MacBook.

The default model is
[`DeepChem/ChemBERTa-77M-MLM`](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM),
a chemistry-oriented 77M-parameter model. It is small enough to fine-tune
locally on Apple Silicon. A general chat model such as Qwen can answer in text,
but ChemBERTa is a better baseline for molecular property prediction.

## Can this run on a MacBook?

Yes. The scripts use Apple Metal (`mps`) automatically on Apple Silicon and fall
back to CPU elsewhere. Start with `--batch-size 8` or `4`.

QLoRA is intentionally not used: `bitsandbytes` 4-bit quantization is not a
reliable macOS/MPS workflow. LoRA is enough for this small model and keeps the
base weights frozen.

## Setup

```bash
cd molecule-finetune
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

If Hugging Face requires authentication for a model in the future:

```bash
huggingface-cli login
```

## 1. Download the model

The scripts download automatically on first use, but you can download explicitly:

```bash
python scripts/download_model.py
```

The model is fetched from
[`DeepChem/ChemBERTa-77M-MLM`](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM)
and stored in Hugging Face's local cache.

To keep it inside this project:

```bash
python scripts/download_model.py --output-dir models/base-model
```

## 2. Prepare data

Download a MoleculeNet starter dataset:

```bash
# Binary classification: blood-brain barrier penetration
python scripts/prepare_data.py --dataset bbbp --output-dir data/processed/bbbp

# Regression: aqueous solubility
python scripts/prepare_data.py --dataset esol --output-dir data/processed/esol
```

Or prepare your own CSV:

```bash
python scripts/prepare_data.py \
  --input-csv my_data.csv \
  --smiles-column smiles \
  --label-column property \
  --output-dir data/processed/my_property
```

The input must contain a SMILES column and a numeric label column. Preparation
canonicalizes SMILES with RDKit, removes invalid rows, creates train/validation/
test sets, and uses a **scaffold split** so structurally similar molecules do not
leak across splits.

For your own tiny dry run:

```bash
python scripts/prepare_data.py \
  --input-csv examples/example.csv \
  --smiles-column smiles \
  --label-column label \
  --output-dir data/processed/example
```

## 3. Fine-tune with LoRA

### Classification

```bash
python scripts/train.py \
  --data-dir data/processed/bbbp \
  --task classification \
  --output-dir outputs/chemberta-bbbp \
  --epochs 3 \
  --batch-size 8 \
  --learning-rate 2e-4
```

### Regression

```bash
python scripts/train.py \
  --data-dir data/processed/esol \
  --task regression \
  --output-dir outputs/chemberta-esol \
  --epochs 5 \
  --batch-size 8 \
  --learning-rate 2e-4
```

For classification the class labels must be `0` and `1`. Regression labels are
continuous values. The adapter—not a full copy of the base model—is written to
the output directory.

## 4. Evaluate

Classification reports ROC-AUC, accuracy, and F1. Regression reports MAE, RMSE,
and R-squared.

```bash
python scripts/evaluate.py \
  --model-dir outputs/chemberta-bbbp \
  --test-file data/processed/bbbp/test.csv
```

## 5. Predict new molecules

```bash
python scripts/predict.py \
  --model-dir outputs/chemberta-bbbp \
  --smiles "CCO" "c1ccccc1O" "CC(=O)Oc1ccccc1C(=O)O"
```

Or from a CSV:

```bash
python scripts/predict.py \
  --model-dir outputs/chemberta-bbbp \
  --input-csv molecules.csv \
  --output-csv predictions.csv
```

## Practical recommendations

- Start with at least several hundred clean examples; several thousand is
  preferable.
- Use scaffold splitting for the main evaluation. This better estimates how the
  model behaves on unseen chemical series.
- Compare against a random-forest or XGBoost baseline on Morgan fingerprints.
- Inspect validation curves and use the best epoch/checkpoint rather than
  assuming the last checkpoint is best.
- Do not use raw random train/test splitting for molecular benchmarks.
- For imbalanced classes, inspect per-class precision/recall in addition to
  ROC-AUC.
- A MacBook is suitable for this 77M model. Multi-billion-parameter QLoRA models
  are generally better trained on a CUDA GPU.

## Useful next model

After establishing this baseline, a stronger but larger option is
[`ibm-research/MoLFormer-XL-both-10pct`](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct).

