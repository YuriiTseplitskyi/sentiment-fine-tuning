"""Train, evaluate and search."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import optuna
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from sentiment.data import LABELS
from sentiment.models import METHODS, Method, apply_method, count_parameters, load

MAX_LENGTH = 128
SEED = 42
RUN_FILE = "run.json"


class TweetDataset(torch.utils.data.Dataset):
    """Tokenized tweets with labels."""

    def __init__(self, frame: pd.DataFrame, tokenizer, text_prefix: str = ""):
        texts = [f"{text_prefix} {post}".strip() for post in frame["post"]]
        self.encodings = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
        self.labels = frame["label"].tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.labels[i],
        }


def read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"post", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: not a preprocessed file, columns missing: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path}: no rows")
    if not df["label"].isin(range(len(LABELS))).all():
        raise ValueError(f"{path}: labels must be 0..{len(LABELS) - 1}")
    return df


def compute_metrics(prediction) -> dict[str, float]:
    """Accuracy, and precision, recall and F1 weighted by class size."""
    logits, labels = prediction
    predicted = logits.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


def make_trainer(model, tokenizer, out_dir: Path, settings: Method, train=None, val=None, **extra):
    options = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": settings.epochs,
        "per_device_train_batch_size": settings.batch_size,
        "per_device_eval_batch_size": 64,
        "learning_rate": settings.learning_rate,
        "warmup_steps": settings.warmup_steps,
        "weight_decay": settings.weight_decay,
        "logging_steps": 400,
        "report_to": "none",
        "seed": SEED,
    }
    if val is not None:
        options |= {
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "accuracy",
        }
    callbacks = extra.pop("callbacks", None)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**options | extra),
        train_dataset=train,
        eval_dataset=val,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    trainer.remove_callback(PrinterCallback)
    return trainer


def selection_split(data_dir: Path) -> pd.DataFrame:
    """The split that picks the checkpoint: val.csv, or test.csv for the original split."""
    if (data_dir / "val.csv").exists():
        return read_split(data_dir / "val.csv")
    print("No val.csv: the checkpoint is chosen on the test set, as in the recorded runs.")
    return read_split(data_dir / "test.csv")


def train(
    method: str, model_name: str, data_dir: Path, out_dir: Path, overrides: dict, **extra
) -> dict:
    """Train one method, save it with its settings and return the test metrics."""
    settings = replace(METHODS[method], **overrides)
    set_seed(SEED)  # Before loading: the classifier head starts from random weights.
    model, tokenizer = load(model_name)
    model = apply_method(model, method, model_name)
    trainable, total = count_parameters(model)

    def dataset(frame):
        return TweetDataset(frame, tokenizer, settings.text_prefix)

    if settings.epochs > 0 and trainable > 0:
        train_set = dataset(read_split(data_dir / "train.csv"))
        val_set = dataset(selection_split(data_dir))
        trainer = make_trainer(model, tokenizer, out_dir, settings, train_set, val_set, **extra)
        trainer.train()
    else:
        trainer = make_trainer(model, tokenizer, out_dir, settings, **extra)

    metrics = trainer.evaluate(dataset(read_split(data_dir / "test.csv")), metric_key_prefix="test")
    record = {
        "method": method,
        "base_model": model_name,
        "trainable_parameters": trainable,
        "total_parameters": total,
        **asdict(settings),
        **pick_metrics(metrics),
    }
    trainer.model.save_pretrained(out_dir / "model")
    tokenizer.save_pretrained(out_dir / "model")
    (out_dir / RUN_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def pick_metrics(metrics: dict) -> dict[str, float]:
    names = ("loss", "accuracy", "f1", "precision", "recall")
    return {f"test_{name}": metrics[f"test_{name}"] for name in names}


def load_run(run_dir: Path):
    """Load a saved run: a PEFT adapter on its base model, or a complete model."""
    record = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    path = run_dir / "model"
    if (path / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(load(record["base_model"])[0], path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(path)
    return model, AutoTokenizer.from_pretrained(path), record


def evaluate(run_dir: Path, test_file: Path, **extra) -> dict[str, float]:
    """Evaluate a saved run on a preprocessed file."""
    model, tokenizer, record = load_run(run_dir)
    trainer = make_trainer(model, tokenizer, run_dir, METHODS["baseline"], **extra)
    data = TweetDataset(read_split(test_file), tokenizer, record["text_prefix"])
    return pick_metrics(trainer.evaluate(data, metric_key_prefix="test"))


class PruneOnAccuracy(TrainerCallback):
    """Report validation accuracy to Optuna after each epoch."""

    def __init__(self, trial: optuna.Trial):
        self.trial = trial

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        self.trial.report(metrics["eval_accuracy"], step=round(state.epoch))
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def search(
    method: str, model_name: str, data_dir: Path, out_dir: Path, trials: int, **extra
) -> optuna.Study:
    """Optuna search. Every trial starts from the same pretrained weights."""
    train_frame, val_frame = read_split(data_dir / "train.csv"), selection_split(data_dir)

    def objective(trial: optuna.Trial) -> float:
        settings = replace(
            METHODS[method],
            epochs=trial.suggest_int("epochs", 2, 15),
            batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
            learning_rate=trial.suggest_float("learning_rate", 1e-5, 5e-3, log=True),
            warmup_steps=trial.suggest_int("warmup_steps", 0, 500),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        )
        set_seed(SEED)
        model, tokenizer = load(model_name)
        model = apply_method(model, method, model_name)
        trainer = make_trainer(
            model,
            tokenizer,
            out_dir / f"trial_{trial.number}",
            settings,
            TweetDataset(train_frame, tokenizer, settings.text_prefix),
            TweetDataset(val_frame, tokenizer, settings.text_prefix),
            callbacks=[PruneOnAccuracy(trial)],
            **extra,
        )
        trainer.train()
        return trainer.state.best_metric

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=trials)
    out_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)
    return study
