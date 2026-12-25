from __future__ import annotations

import json
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "DeepChem/ChemBERTa-77M-MLM"


def load_adapter(model_dir: Path):
    config_path = model_dir / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing training metadata: {config_path}")
    run_config = json.loads(config_path.read_text())
    base_model = run_config.get("base_model", DEFAULT_MODEL)
    base_model_dir = model_dir / "base_model"
    if base_model_dir.exists():
        base_model = str(base_model_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=int(run_config["num_labels"]),
    )
    model = PeftModel.from_pretrained(model, model_dir)
    model.eval()
    return model, tokenizer, run_config

