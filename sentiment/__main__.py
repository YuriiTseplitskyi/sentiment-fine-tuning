"""Command line: python -m sentiment <command>."""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from transformers.utils import logging as hf_logging

from sentiment import data
from sentiment.models import METHODS, build_tiny
from sentiment.training import evaluate, search, train

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TRAIN = ROOT / "data" / "twitter_training_sample.csv"
SAMPLE_TEST = ROOT / "data" / data.TEST_FILE
DEFAULT_MODEL = "distilbert-base-uncased"
OVERRIDES = {
    "epochs": int,
    "batch_size": int,
    "learning_rate": float,
    "warmup_steps": int,
    "weight_decay": float,
    "text_prefix": str,
}


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sentiment")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("demo", help="CPU smoke run on sample tweets with a tiny random model")

    p = commands.add_parser("download", help="download the raw Kaggle files")
    p.add_argument("--out", type=Path, default=Path("data/raw"))

    p = commands.add_parser("preprocess", help="clean the tweets and write the splits")
    p.add_argument(
        "--raw", type=Path, default=Path("data/raw"), help="folder with the Kaggle files"
    )
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument(
        "--split",
        choices=["clean", "original"],
        default="clean",
        help="clean: no tweet is in both train and test, plus a validation set; "
        "original: the overlapping Kaggle split of the recorded runs",
    )

    for name, text in (("train", "train one method"), ("search", "Optuna hyperparameter search")):
        p = commands.add_parser(name, help=text)
        choices = [m for m in METHODS if name == "train" or m != "baseline"]
        p.add_argument("--method", choices=choices, required=True)
        p.add_argument("--model", default=DEFAULT_MODEL, help="DistilBERT or ModernBERT checkpoint")
        p.add_argument("--data", type=Path, default=Path("data/processed"))
        p.add_argument(
            "--out", type=Path, help=f"default: runs/{'search_' * (name == 'search')}<method>"
        )
        if name == "search":
            p.add_argument("--trials", type=positive_int, default=40)
        else:
            for option, kind in OVERRIDES.items():
                p.add_argument("--" + option.replace("_", "-"), type=kind)

    p = commands.add_parser("evaluate", help="evaluate a saved run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    return parser


def demo() -> pd.DataFrame:
    """Train every method for a few steps on a tiny random model."""
    print("SMOKE RUN: tiny model with random weights, 48 train and 24 test tweets, 6 steps.")
    print("It shows that the pipeline works. The metrics mean nothing.")
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    options = {
        "disable_tqdm": True,
        "use_cpu": True,
        "log_level": "error",
        "logging_strategy": "no",
    }
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        data.preprocess(SAMPLE_TRAIN, SAMPLE_TEST, work / "data", "clean")
        for name, size in (("train", 48), ("val", 24), ("test", 24)):
            path = work / "data" / f"{name}.csv"
            pd.read_csv(path).head(size).to_csv(path, index=False)
        texts = pd.read_csv(work / "data" / "train.csv")["post"].tolist()
        tiny = build_tiny(work / "tiny", texts)
        for method in METHODS:
            epochs = 0 if method == "baseline" else 2
            overrides = {"batch_size": 16, "warmup_steps": 0, "epochs": epochs}
            record = train(method, tiny, work / "data", work / method, overrides, **options)
            again = evaluate(work / method, work / "data" / "test.csv", **options)
            rows.append(
                {
                    "method": method,
                    "trainable": record["trainable_parameters"],
                    "total": record["total_parameters"],
                    "smoke_accuracy": round(record["test_accuracy"], 3),
                    "same_after_reload": abs(record["test_loss"] - again["test_loss"]) < 1e-4,
                }
            )
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    return table


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


def run(args: argparse.Namespace) -> None:
    if args.command == "demo":
        demo()
    elif args.command == "download":
        data.download(args.out)
        print(f"Saved {data.TRAIN_FILE} and {data.TEST_FILE} to {args.out}")
    elif args.command == "preprocess":
        counts = data.preprocess(
            args.raw / data.TRAIN_FILE, args.raw / data.TEST_FILE, args.out, args.split
        )
        print(
            f"In the raw files {counts['same_text']} of {counts['test_rows']} test tweets have the "
            f"same cleaned text and {counts['same_id']} the same tweet id as a train tweet."
        )
        sizes = {k: v for k, v in counts.items() if k.endswith("_rows")}
        print(f"Split {args.split!r}: {sizes}")
    elif args.command == "train":
        overrides = {k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None}
        out = args.out or Path("runs") / args.method
        record = train(args.method, args.model, args.data, out, overrides)
        for key, value in record.items():
            print(f"{key}: {value}")
    elif args.command == "search":
        out = args.out or Path("runs") / f"search_{args.method}"
        study = search(args.method, args.model, args.data, out, args.trials)
        print(f"Best validation accuracy {study.best_value:.4f} with {study.best_params}")
    else:
        for key, value in evaluate(args.run, args.test).items():
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
