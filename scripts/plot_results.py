"""Draw results/methods.png from results/runs.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
ACCENT, GREY, INK = "#1f6f8b", "#b8bfc6", "#24292f"
MAJORITY = 285 / 828  # share of the largest class (Neutral) in the test set


def main() -> None:
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs = runs[runs["status"] == "completed"]
    best = runs.loc[runs.groupby("method")["accuracy"].idxmax()].set_index("method")
    rows = [
        ("baseline", "Nothing trained"),
        ("classifier", "Classifier head, default settings"),
        ("classifier_search", "Classifier head, best of 40 search trials"),
        ("prompt", "Prompt tuning + classifier head"),
    ]
    values = [best.loc[method, "accuracy"] for method, _ in rows]
    colors = [ACCENT if value == max(values) else GREY for value in values]

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=160)
    ax.barh([label for _, label in rows], values, color=colors, height=0.6)
    for y, value in enumerate(values):
        # Keep the label clear of the dashed line.
        x = MAJORITY if value < MAJORITY else value
        ax.text(x + 0.01, y, f"{value:.3f}", va="center", color=INK, fontsize=10)
    ax.axvline(MAJORITY, color=INK, linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    ax.text(MAJORITY + 0.008, -0.62, "always Neutral: 0.344", color=INK, fontsize=8.5, va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(3.5, -0.85)
    ax.xaxis.set_visible(False)
    ax.tick_params(left=False, labelcolor=INK, labelsize=10)
    ax.spines[:].set_visible(False)
    fig.suptitle(
        "Accuracy on 828 test tweets, 592 of which are also in the training set",
        x=0.02,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "methods.png", facecolor="white")
    print(f"Saved {RESULTS / 'methods.png'}")


if __name__ == "__main__":
    main()
