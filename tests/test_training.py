import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import CPU

from sentiment.__main__ import main
from sentiment.models import METHODS, load
from sentiment.training import compute_metrics, evaluate, read_split, search, selection_split, train

FAST = {"epochs": 1, "batch_size": 16, "warmup_steps": 0}


def test_compute_metrics_on_a_known_case():
    logits = np.eye(3)[[0, 0, 1, 2]]
    metrics = compute_metrics((logits, np.array([0, 1, 1, 2])))
    # Weighted by class size 1, 2, 1: precision 1/2, 1, 1; recall 1, 1/2, 1; F1 2/3, 2/3, 1.
    assert metrics == pytest.approx(
        {"accuracy": 0.75, "f1": 0.75, "precision": 0.875, "recall": 0.75}
    )


def test_compute_metrics_when_one_class_is_predicted():
    metrics = compute_metrics((np.eye(3)[[1, 1, 1]], np.array([0, 1, 2])))
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["precision"] == pytest.approx(1 / 9)


@pytest.mark.parametrize("kind", ["distilbert", "modernbert"])
@pytest.mark.parametrize("method", list(METHODS))
def test_saved_run_gives_the_same_metrics_after_loading(tiny, data_dir, tmp_path, kind, method):
    record = train(method, tiny[kind], data_dir, tmp_path, FAST, **CPU)
    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert saved == record
    again = evaluate(tmp_path, data_dir / "test.csv", **CPU)
    for name, value in again.items():
        assert value == pytest.approx(record[name], abs=1e-4)


def test_search_runs_and_writes_the_trials(tiny, data_dir, tmp_path):
    study = search("classifier", tiny["distilbert"], data_dir, tmp_path, trials=2, **CPU)
    assert len(study.trials) == 2
    assert len(pd.read_csv(tmp_path / "trials.csv")) == 2


def test_selection_uses_validation_file_and_falls_back_to_test(data_dir, tmp_path, capsys):
    assert selection_split(data_dir).equals(read_split(data_dir / "val.csv"))
    shutil.copy(data_dir / "test.csv", tmp_path)
    assert selection_split(tmp_path).equals(read_split(tmp_path / "test.csv"))
    assert "chosen on the test set" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "message"),
    [("a,b\n1,2\n", "missing"), ("post,label\n", "no rows"), ("post,label\nx,7\n", "labels")],
)
def test_read_split_rejects_bad_files(tmp_path, content, message):
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_split(path)


def test_cli_trains_and_evaluates(tiny, data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    run_dir = str(tmp_path / "run")
    model = ["--model", tiny["distilbert"], "--data", str(data_dir), "--out", run_dir]
    main(["train", "--method", "lora", "--epochs", "1", "--learning-rate", "0.01", *model])
    assert json.loads((tmp_path / "run" / "run.json").read_text())["learning_rate"] == 0.01
    capsys.readouterr()
    main(["evaluate", "--run", run_dir, "--test", str(data_dir / "test.csv")])
    assert "test_accuracy: " in capsys.readouterr().out


def test_cli_reports_a_missing_run(tmp_path):
    with pytest.raises(SystemExit, match="error: .*run.json"):
        main(["evaluate", "--run", str(tmp_path / "none"), "--test", "x.csv"])


def test_random_head_is_the_same_in_every_run(tiny, data_dir, tmp_path):
    """Pretrained checkpoints have no classifier head, so it gets random weights on loading."""
    model, tokenizer = load(tiny["distilbert"])
    encoder = str(tmp_path / "encoder")
    model.base_model.save_pretrained(encoder)
    tokenizer.save_pretrained(encoder)
    runs = [train("baseline", encoder, data_dir, tmp_path / n, FAST, **CPU) for n in "ab"]
    assert runs[0] == runs[1]
