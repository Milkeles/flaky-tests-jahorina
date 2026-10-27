"""
Figures for the results section: the MCC of every model and strategy with its
spread over repository bootstrap draws, how often each cause is detected and
named, and which cause the models give for each recorded one.

Author: H. Hristov
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

DATASET = "../data/dataset/flaky_dataset.jsonl"
MODEL_ANSWERS = "../data/outputs.csv"
FIGURES = Path("../paper_latex/figures")

# Same resampling as data_analysis.py: whole repositories, 10,000 draws.
DRAWS = 10_000
SEED = 42

MODELS = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-opus-5-5": "Opus 5.5",
          "gpt-6.1-sol": "GPT-6.1-Sol", "qwen3-coder:30b": "Qwen3-Coder"}
# Causes with at least eight flaky tests; the rest are too few to show a rate.
CAUSES = ["test order dependency", "unknown", "unordered collection", "async wait", "concurrency", "time", "randomness"]
# Short names so the labels fit a column.
SHORT = {"test order dependency": "order dependency", "unordered collection": "unordered coll."}
SHOWN_ANSWERS = ["test order dependency", "async wait", "concurrency", "time", "randomness", "unordered collection", "none"]

# White to a softened version of the emerald green used for zero-shot in Fig. 1.
EMERALD = LinearSegmentedColormap.from_list("emerald", ["#ffffff", "#61bb95"])

# INFOTEH asks for 8 pt Times New Roman in figure labels.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8, "pdf.fonttype": 42})

data = pd.read_json(DATASET, lines=True, dtype=False).set_index("id")
answers = pd.read_csv(MODEL_ANSWERS)
lines = answers["answer"].str.split("\n")
answers["flaky"] = lines.str[0].str.strip() == "FLAKY: yes"
answers["cause"] = lines.str[1].fillna("").str.removeprefix("CAUSE:").str.strip().str.lower()
answers["real"] = answers["id"].map(data["is_flaky"]).astype(bool)
answers["category"] = answers["id"].map(data["category"])
answers["correct"] = answers["flaky"] == answers["real"]
answers["repository"] = answers["id"].map(data["cluster"])


def bootstrap_mcc(group):
    """MCC of each bootstrap draw. Counting the four outcomes per repository
    first lets one matrix product redo all draws at once."""
    outcomes = pd.DataFrame({
        "tp": group["flaky"] & group["real"], "fp": group["flaky"] & ~group["real"],
        "fn": ~group["flaky"] & group["real"], "tn": ~group["flaky"] & ~group["real"],
    }).groupby(group["repository"]).sum()
    rng = np.random.default_rng(SEED)
    # How often each repository is drawn in each of the draws.
    times_drawn = rng.multinomial(len(outcomes), np.full(len(outcomes), 1 / len(outcomes)), size=DRAWS)
    tp, fp, fn, tn = (times_drawn @ outcomes.to_numpy()).T.astype(float)
    return (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))


def mcc_figure():
    colours = {"zero-shot": "#1e9e68", "sequence": "#8c6bb1"}
    fig, ax = plt.subplots(figsize=(2.6, 1.5))
    for offset, (strategy, colour) in zip([-0.16, 0.16], colours.items()):
        boxes = []
        for model in MODELS:
            draws = bootstrap_mcc(answers[(answers["model"] == model) & (answers["strategy"] == strategy)])
            low, q1, median, q3, high = np.percentile(draws, [2.5, 25, 50, 75, 97.5])
            boxes.append({"whislo": low, "q1": q1, "med": median, "q3": q3, "whishi": high, "fliers": []})
        ax.bxp(boxes, positions=np.arange(len(MODELS)) + offset, widths=0.26, patch_artist=True,
               boxprops={"facecolor": colour, "alpha": 0.35, "edgecolor": colour},
               medianprops={"color": colour}, whiskerprops={"color": colour}, capprops={"color": colour})
        ax.plot([], [], "s", color=colour, alpha=0.6, label=strategy.capitalize())
    ax.set_xticks(range(len(MODELS)), ["Haiku", "Sonnet", "Opus", "GPT", "Qwen"])
    ax.set_ylabel("Matthews correlation\ncoefficient")
    ax.grid(axis="y", ls=":", lw=0.5)
    # A lane per model keeps its two boxes visibly together.
    for edge in np.arange(0.5, len(MODELS) - 1):
        ax.axvline(edge, color="0.6", lw=0.6)
    ax.set_xlim(-0.5, len(MODELS) - 0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False, borderaxespad=0, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "mcc.pdf")


def cause_figure():
    flaky = answers[answers["real"]].copy()
    flaky["named"] = flaky["flaky"] & (flaky["cause"] == flaky["category"])
    rates = flaky.groupby("category")[["flaky", "named"]].mean().loc[CAUSES]
    tests = flaky.groupby("category")["id"].nunique().loc[CAUSES]
    rows = np.arange(len(CAUSES))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.barh(rows - 0.2, rates["flaky"], height=0.4, color="0.6", label="Detected as flaky")
    ax.barh(rows + 0.2, rates["named"], height=0.4, color="0.2", label="Detected, recorded cause")
    ax.set_yticks(rows, [f"{SHORT.get(cause, cause)} ({n})" for cause, n in tests.items()])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of answers on flaky tests")
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "causes.pdf")


def confusion_figure():
    known = answers[answers["real"] & (answers["category"] != "unknown")].copy()
    known["given"] = known["cause"].where(known["flaky"], "none")
    known["given"] = known["given"].where(known["given"].isin(SHOWN_ANSWERS), "other answers")
    recorded = CAUSES[:1] + CAUSES[2:]
    # Columns in the same order as the rows, so the diagonal holds the correct causes.
    table = pd.crosstab(known["category"], known["given"], normalize="index").loc[recorded, recorded + ["none", "other answers"]]
    fig, ax = plt.subplots(figsize=(3.45, 1.4))
    ax.imshow(table, cmap=EMERALD, vmin=0, vmax=1, aspect="auto")
    for (i, j), share in np.ndenumerate(table.to_numpy()):
        if share >= 0.005:
            ax.text(j, i, f"{share:.2f}".lstrip("0"), ha="center", va="center", fontsize=6)
    # Short labels, so that the column labels fit horizontally at 8 pt.
    rows = {"test order dependency": "order dep.", "unordered collection": "unord. coll."}
    columns = {"test order dependency": "order\ndep.", "unordered collection": "unord.\ncoll.", "async wait": "async\nwait",
               "concurrency": "conc.", "time": "time", "randomness": "rand.", "none": "none",
               "other answers": "other"}
    ax.set_xticks(range(table.shape[1]), [columns[c] for c in table.columns], linespacing=0.9)
    ax.set_yticks(range(table.shape[0]), [rows.get(c, c) for c in table.index])
    ax.tick_params(length=2, pad=2)
    ax.set_xlabel("Cause given by the models", labelpad=2)
    ax.set_ylabel("Recorded cause")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion.pdf")


FIGURES.mkdir(parents=True, exist_ok=True)
mcc_figure()
cause_figure()
confusion_figure()
