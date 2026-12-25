"""Download, clean, label and split the Kaggle "Twitter Sentiment Analysis" tweets."""

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/jp797498e/twitter-entity-sentiment-analysis"
)
TRAIN_FILE = "twitter_training.csv"
TEST_FILE = "twitter_validation.csv"

RAW_COLUMNS = ["id", "entity", "sentiment", "post"]
LABELS = ["Negative", "Neutral", "Positive"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def download(out_dir: Path) -> None:
    """Fetch both Kaggle files. The set is public, no account is needed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(KAGGLE_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in (TRAIN_FILE, TEST_FILE):
        (out_dir / name).write_bytes(archive.read(name))


def load_raw(path: Path) -> pd.DataFrame:
    """Read a Kaggle file (it has no header row)."""
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS)
    unknown = set(df["sentiment"]) - set(LABELS) - {"Irrelevant"}
    if unknown:
        raise ValueError(f"{path}: unknown sentiment values {sorted(map(str, unknown))}")
    return df


def clean_text(text: str) -> str:
    """Lower-case the text and keep only ASCII letters, underscores and spaces."""
    text = re.sub(r"\W", " ", text.lower())
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\d", "", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"http\S+", "", text)


def prepare(raw: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Drop "Irrelevant" and empty tweets, shuffle, clean the text and add the label id."""
    df = raw[raw["sentiment"] != "Irrelevant"].sample(frac=1, random_state=seed)
    df = df.dropna(subset=["post"])
    df["post"] = df["post"].map(clean_text)
    df = df[df["post"].str.strip() != ""].reset_index(drop=True)
    df["label"] = df["sentiment"].map(LABEL_TO_ID)
    return df


def overlap(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, int]:
    """Count test tweets that are also in train, by identical text and by tweet id."""
    return {
        "test_rows": len(test),
        "same_text": int(test["post"].isin(train["post"]).sum()),
        "same_id": int(test["id"].isin(train["id"]).sum()),
    }


def remove_overlap(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop train rows that share a tweet id or the exact text with a test row."""
    leaked = train["id"].isin(test["id"]) | train["post"].isin(test["post"])
    return train[~leaked].reset_index(drop=True)


def split_validation(
    train: pd.DataFrame, fraction: float = 0.1, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole tweet ids; validation rows whose text is also in train are dropped."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    train_rows, val_rows = next(splitter.split(train, groups=train["id"]))
    kept, val = train.iloc[train_rows], train.iloc[val_rows]
    val = val[~val["post"].isin(kept["post"])]
    return kept.reset_index(drop=True), val.reset_index(drop=True)


def preprocess(train_raw: Path, test_raw: Path, out_dir: Path, split: str) -> dict[str, int]:
    """Write train.csv and test.csv, and for the clean split also val.csv."""
    train, test = prepare(load_raw(train_raw)), prepare(load_raw(test_raw))
    counts = overlap(train, test)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "val.csv").unlink(missing_ok=True)
    if split == "clean":
        train, val = split_validation(remove_overlap(train, test))
        val.to_csv(out_dir / "val.csv", index=False)
        counts["val_rows"] = len(val)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    return counts | {"train_rows": len(train)}
