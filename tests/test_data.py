import pandas as pd
import pytest

from sentiment import data
from sentiment.__main__ import SAMPLE_TEST, SAMPLE_TRAIN


def raw(*rows):
    return pd.DataFrame(rows, columns=data.RAW_COLUMNS)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I LOVE It", "i love it"),
        ("so good!!! 10/10", "so good  "),
        ("can't  wait\n\nfor PS5", "can t wait for ps"),
        ("wow 🤣 café", "wow caf"),
        ("see https://t.co/x #fun", "see  t co x fun"),
        ("snake_case stays", "snake_case stays"),
    ],
)
def test_clean_text(text, expected):
    assert data.clean_text(text) == expected


def test_prepare_drops_irrelevant_and_empty_and_maps_labels():
    df = data.prepare(
        raw(
            (1, "a", "Negative", "bad"),
            (2, "a", "Neutral", "so so"),
            (3, "a", "Positive", "good"),
            (4, "a", "Irrelevant", "other"),
            (5, "a", "Positive", None),
            (6, "a", "Positive", "123 !!!"),
        )
    )
    assert dict(zip(df["post"], df["label"])) == {"bad": 0, "so so": 1, "good": 2}


def test_load_raw_rejects_unknown_labels(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("1,a,Angry,text\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Angry"):
        data.load_raw(path)


def test_remove_overlap_uses_id_and_text():
    test = pd.DataFrame({"id": [1, 2], "post": ["one", "two"]})
    train = pd.DataFrame({"id": [1, 8, 9], "post": ["one variant", "two", "three"]})
    assert data.overlap(train, test) == {"test_rows": 2, "same_text": 1, "same_id": 1}
    assert data.remove_overlap(train, test)["post"].tolist() == ["three"]


def test_bundled_test_set_has_the_reported_size():
    assert len(data.prepare(data.load_raw(SAMPLE_TEST))) == 828


def test_original_split_keeps_overlap_and_writes_no_validation_file(tmp_path):
    counts = data.preprocess(SAMPLE_TRAIN, SAMPLE_TEST, tmp_path, "original")
    assert counts["same_id"] > 0
    assert not (tmp_path / "val.csv").exists()


def test_clean_split_has_no_shared_tweets(tmp_path):
    data.preprocess(SAMPLE_TRAIN, SAMPLE_TEST, tmp_path, "clean")
    train, val, test = (pd.read_csv(tmp_path / f"{n}.csv") for n in ("train", "val", "test"))
    assert min(len(train), len(val), len(test)) > 0
    for left, right in ((train, test), (val, test), (train, val)):
        counts = data.overlap(left, right)
        assert (counts["same_text"], counts["same_id"]) == (0, 0)


def test_original_after_clean_removes_the_old_validation_file(tmp_path):
    data.preprocess(SAMPLE_TRAIN, SAMPLE_TEST, tmp_path, "clean")
    data.preprocess(SAMPLE_TRAIN, SAMPLE_TEST, tmp_path, "original")
    assert not (tmp_path / "val.csv").exists()
