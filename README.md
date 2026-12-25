# Sentiment fine-tuning

Compares ways to fine-tune a small encoder model, DistilBERT, for three-class tweet sentiment (negative, neutral,
positive): training only the classifier head, a hyperparameter search, and prompt tuning. LoRA, IA3 and full
fine-tuning, and ModernBERT as a second model, are implemented and tested but have no recorded results.

[PEFT-sentiment](https://github.com/YuriiTseplitskyi/PEFT-sentiment) is a different experiment: it trains ModernBERT on
YouTube comments or financial news and then adapts it to tweets. This project stays on one tweet data set and compares
which parts of the model to train.

![Accuracy by method](results/methods.png)

## Result

Recorded in September 2024 with `distilbert-base-uncased`, measured on the 828 test tweets of the Kaggle set.
**These numbers are too optimistic:** 592 of the 828 test tweets (71.5 %) are word for word in the training set after
cleaning, and 826 share their tweet id with a training tweet. They compare the methods on this split; they do not
show how the model does on new tweets.

| Method | Trainable parameters | Accuracy | Weighted F1 | Training time |
|---|---:|---:|---:|---:|
| Nothing trained (random classifier head) | 0 | 0.322 | 0.159 | none |
| Classifier head, default settings | 592,899 | 0.709 | 0.706 | 3,298 s |
| Classifier head, best of 40 search trials | 592,899 | 0.795 | 0.793 | 2,073 s |
| Prompt tuning + classifier head | 604,419 | **0.919** | **0.919** | 5,123 s |

- Always answering "Neutral" gives 0.344 (285 of 828).
- Prompt tuning was run with three text prefixes: 0.894, 0.900 and 0.919. The table has the best one,
  "Sentiment classification of this message:".
- The 2,073 s is that one trial. The 17 trials that finished took 37,040 s together.
- All runs are in `results/runs.csv`, and the metrics after each epoch in `results/eval_history.csv`.

## How it works

1. `preprocess` drops the "Irrelevant" class, cleans the text and maps the labels to 0, 1, 2.
2. `train` loads a pretrained encoder with a new classifier head, freezes it, and unfreezes what the method trains:

| `--method` | Trains |
|---|---|
| `baseline` | nothing, only evaluates |
| `classifier` | the classifier head |
| `lora` | rank 16 updates of the attention projections, and the head |
| `ia3` | scaling vectors on attention and feed-forward outputs, and the head |
| `prompt` | 15 virtual tokens before the tweet, and the head |
| `full` | all weights |

3. The checkpoint with the best validation accuracy is kept, then measured once on the test set.

## Structure

```
sentiment/data.py         download, cleaning, labels, splits
sentiment/models.py       methods, target modules per model, tiny model for tests
sentiment/training.py     training, metrics, evaluation, Optuna search
sentiment/__main__.py     command line
scripts/plot_results.py   draws results/methods.png from results/runs.csv
results/                  metrics of the recorded runs
data/                     test set and a small training sample
docs/report.pdf           report from 2024 (see Limits for corrections)
tests/                    offline tests on tiny random models
```

## Run

Python 3.12. The first `pip` line installs the CPU build of torch; skip it to get the default build.

```bash
git clone https://github.com/YuriiTseplitskyi/sentiment-fine-tuning
cd sentiment-fine-tuning
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m sentiment demo
```

The demo is a smoke run: a tiny model with random weights takes 6 training steps per method on 48 bundled tweets.
It shows that training, saving and loading work. Its metrics mean nothing.

Full training needs a GPU and downloads the pretrained model from Hugging Face:

```bash
python -m sentiment download
python -m sentiment preprocess
python -m sentiment train --method lora
python -m sentiment train --method lora --model answerdotai/ModernBERT-base --out runs/lora_modernbert
python -m sentiment evaluate --run runs/lora
python -m sentiment search --method classifier --trials 40
```

`preprocess` makes a clean split by default: training tweets that share an id or text with a test tweet are removed,
and a validation set is held out by tweet id (50,190 train, 5,392 validation, 828 test). For the split of the
recorded runs:

```bash
python -m sentiment preprocess --split original --out data/original
python -m sentiment train --method prompt --data data/original
```

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

## Data

[Twitter Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) on Kaggle,
licence CC0. The repository has the complete test file (1,000 tweets, 828 after dropping "Irrelevant") and a sample of
360 training rows. `python -m sentiment download` gets the rest (74,682 training rows, 10 MB) without an account.

## Limits

- **Train and test overlap** in the recorded runs, as described under Result. No model has been trained on the clean
  split yet, so there is no honest accuracy for new tweets.
- The recorded runs had no validation set. The best epoch, search trial and text prefix were picked on the test set.
- The recorded search had two faults, both fixed in this code. All trials continued from the same model instead of
  starting fresh, so they are not independent. Pruning compared the training loss as if higher were better, so it
  stopped 23 of 40 trials for the wrong reason.
- `docs/report.pdf` differs from the logs. The logs are used here:
  - Baseline accuracy is 0.360 in the report and 0.322 in the log. The random head was not seeded, so it differed
    between runs. The current code seeds it.
  - The search result in the report (0.7295) is the last finished trial. The best trial, whose settings the report
    lists as best, reached 0.795.
  - The report says prompt tuning trains only the prompt and is the cheapest method. The PEFT library also trained the
    classifier head, and it took 2.5 times as long as the head alone with the same epochs and batch size.
  - The report calls DistilBERT a large language model. It is a small encoder with 67 million parameters.
- With the current code and library versions only the smoke run, the tests and `train --method baseline` were run
  (the last one with the pretrained DistilBERT on a CPU). No method was trained on the full data.
  The recorded runs used transformers 4.44.2 and peft 0.12.0, and results will not match exactly.
- The original TensorBoard logs and notebooks are in the git history (commit `62b5c33`).

## License

MIT, see [LICENSE](LICENSE). The data set is CC0.
