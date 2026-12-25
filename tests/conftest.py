import pandas as pd
import pytest

from sentiment.__main__ import SAMPLE_TEST, SAMPLE_TRAIN
from sentiment.data import preprocess
from sentiment.models import build_tiny

CPU = {"disable_tqdm": True, "use_cpu": True, "log_level": "error", "logging_strategy": "no"}


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """A small preprocessed clean split made from the bundled files."""
    out = tmp_path_factory.mktemp("data")
    preprocess(SAMPLE_TRAIN, SAMPLE_TEST, out, "clean")
    for name in ("train", "val", "test"):
        path = out / f"{name}.csv"
        pd.read_csv(path).head(32).to_csv(path, index=False)
    return out


@pytest.fixture(scope="session")
def tiny(tmp_path_factory, data_dir):
    """Folders of one tiny random model per supported architecture."""
    texts = pd.read_csv(data_dir / "train.csv")["post"].tolist()
    return {
        kind: build_tiny(tmp_path_factory.mktemp(kind), texts, kind)
        for kind in ("distilbert", "modernbert")
    }
