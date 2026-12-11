import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud


def save(fig, path):
    # Software=None: no version string in the PNG, so the hash is stable
    fig.savefig(path, dpi=130, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def plot_confusion(y_true, y_pred, labels, title, path):
    labels = list(labels)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        confusion_matrix(y_true, y_pred, labels=labels), annot=True, fmt="d", cmap="Blues",
        cbar=False, ax=ax, xticklabels=labels, yticklabels=labels, linewidths=0.5,
    )
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.tick_params(axis="x", rotation=30)
    save(fig, path)


def plot_wordclouds(train, max_words, seed, path):
    groups = train.groupby("label")["text"]
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3.2))
    for ax, (label, texts) in zip(axes, groups, strict=True):
        cloud = WordCloud(
            width=600, height=440, background_color="white", colormap="viridis",
            max_words=max_words, random_state=seed, collocations=False,
        ).generate(" ".join(texts))
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(label)
        ax.axis("off")
    save(fig, path)
