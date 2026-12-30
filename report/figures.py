"""Figures of the report. Run from the repository root after dvc pull."""

from collections import Counter

import dvc.api
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GREY, LIGHT, BLUE, ORANGE = "#2d3142", "#7a8399", "#c9cdd6", "#2e5aa8", "#eb6c36"
MODELS = {"naive_bayes": "Naive Bayes", "logreg": "Logistic Regression", "lstm": "LSTM"}
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
WIDTH = 6.5
TOP = dict(loc="outside upper center", frameon=False, handletextpad=0.4, columnspacing=1.6)

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LIGHT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    }
)


def save(fig, name):
    fig.savefig(f"report/figures/{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def data():
    versions = {}
    for tag in ("data-v1", "data-v2", "data-v3"):
        with dvc.api.open("data/raw/bbc-text.csv", rev=tag) as file:
            versions[tag] = pd.read_csv(file)["category"].value_counts()
    counts = pd.DataFrame(versions).sort_values("data-v1")
    rows = range(len(counts))
    fig, ax = plt.subplots(figsize=(4.6, 1.75))
    ax.hlines(rows, counts["data-v3"], counts["data-v1"], color=LIGHT, lw=2, zorder=1)
    ax.scatter(counts["data-v1"], rows, s=34, fc="white", ec=GREY, label="data-v1", zorder=3)
    ax.scatter(
        counts["data-v2"], rows, s=110, marker="|", color=ORANGE, lw=1.8, label="data-v2", zorder=4
    )
    ax.scatter(counts["data-v3"], rows, s=34, color=BLUE, label="data-v3", zorder=3)
    ax.set(
        yticks=rows,
        yticklabels=counts.index,
        ylim=(-0.5, 4.5),
        xlim=(335, 525),
        xticks=[350, 400, 450, 500],
        xlabel="Articles (axis starts at 335)",
    )
    fig.legend(ncols=3, **TOP)
    save(fig, "data")


def models(tables):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.15), width_ratios=[1.1, 1])
    reference = {"naive_bayes": 94.97, "logreg": 96.58, "lstm": 99.22}
    for y, name in enumerate(reversed(MODELS)):
        good = tables[name]["label"] == tables[name]["predicted"]
        ci = binomtest(int(good.sum()), len(good)).proportion_ci(method="wilson")
        left.plot([ci.low * 100, ci.high * 100], [y, y], color=BLUE, lw=2, alpha=0.4)
        left.plot(good.mean() * 100, y, "o", color=BLUE, ms=6)
        left.text(good.mean() * 100, y + 0.17, f"{good.mean() * 100:.2f}", ha="center", color=BLUE)
        left.plot(reference[name], y, "D", mfc="white", mec=GREY, ms=5)
    left.set(
        yticks=range(3),
        yticklabels=list(MODELS.values())[::-1],
        ylim=(-0.5, 2.5),
        xlim=(94, 100),
        xlabel="Test accuracy, % (axis starts at 94)",
        title="Accuracy",
    )
    left.grid(axis="x", color=LIGHT, lw=0.4)

    wrong = {n: set(t.loc[t["label"] != t["predicted"], "id"]) for n, t in tables.items()}
    sets = Counter(
        tuple(n in wrong and i in wrong[n] for n in MODELS) for i in set.union(*wrong.values())
    ).most_common()
    sets.sort(key=lambda s: (-s[1], -sum(s[0])))
    for x, (members, count) in enumerate(sets):
        color = ORANGE if all(members) else BLUE
        right.bar(x, count, color=color, width=0.6)
        right.text(x, count + 0.2, count, ha="center", color=color)
        rows = [-1.2 - 1.3 * i for i in range(3)]
        right.plot([x] * 3, rows, "o", color=LIGHT, ms=5)
        used = [r for r, m in zip(rows, members, strict=True) if m]
        right.plot([x] * len(used), used, "o-", color=color, ms=5, lw=1.5)
    right.set(
        xticks=[],
        yticks=rows,
        yticklabels=MODELS.values(),
        ylim=(-4.6, 9.4),
        title="Errors shared between models",
    )
    right.spines[["left", "bottom"]].set_visible(False)
    interval, point, reference = left.get_lines()[:3]
    fig.legend(
        [point, interval, reference, right.patches[0], right.patches[2]],
        [
            "Accuracy",
            "95% interval",
            "Reference (brief)",
            "Articles, 1 or 2 models wrong",
            "Articles, all 3 wrong",
        ],
        ncols=5,
        **TOP,
    )
    save(fig, "models")


def confusions(tables):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), sharey=True)
    for ax, (name, title) in zip(axes, MODELS.items(), strict=True):
        counts = confusion_matrix(tables[name]["label"], tables[name]["predicted"], labels=CLASSES)
        diagonal = np.eye(5, dtype=bool)
        text = np.where(counts == 0, "", counts.astype(str))
        style = dict(
            ax=ax,
            cbar=False,
            square=True,
            linewidths=1,
            linecolor="white",
            fmt="",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
        )
        sns.heatmap(
            np.ones((5, 5)),
            mask=~diagonal,
            cmap=["#eceef2"],
            annot=text,
            annot_kws={"color": GREY},
            **style,
        )
        sns.heatmap(counts, mask=diagonal, cmap="Oranges", vmin=0, vmax=6, annot=text, **style)
        ax.set_title(f"{title}: {counts[~diagonal].sum()} errors")
        ax.set_xlabel("Predicted")
        ax.tick_params(axis="x", rotation=40)
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    axes[0].set_ylabel("True")
    save(fig, "confusions")


if __name__ == "__main__":
    tables = {name: pd.read_csv(f"models/{name}/predictions.csv") for name in MODELS}
    data()
    models(tables)
    confusions(tables)
