"""
Report, the tables of a set of runs and plots of them, and from_predictions, which recomputes
classification metrics per group from cvbench's predictions file.
"""

import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .metrics import compute_classification_metrics


def from_predictions(predictions, by=("model", "fold", "selection"), confusion=False):
    """
    Recompute metrics per group from predictions (a DataFrame or a CSV path, e.g.
    cvbench_predictions.csv), using their y_true and p_* columns.
    """
    df = predictions if isinstance(predictions, pd.DataFrame) else pd.read_csv(predictions)
    p_cols = [c for c in df.columns if re.fullmatch(r"p_\d+", c)]
    rows = []
    for key, group in df.groupby(list(by)):
        probs = group[p_cols].to_numpy()
        y_true = group["y_true"].to_numpy()
        metrics = compute_classification_metrics(
            probs, probs.argmax(1), y_true, compute_confusion=confusion
        )
        rows.append({**dict(zip(by, key)), **metrics})
    return pd.DataFrame(rows)


class Report:
    """
    The tables of a set of runs, each row labelled by the key columns that name its run, and
    plots of them:
        - history: a row per epoch of each run (its epochs.csv);
        - tests: a row per run and selection (its tests.csv), with the test scores;
        - predictions: a row per run, selection and test sample (its predictions.csv);
        - keys: the columns that name a run, e.g. ["model", "fold"]; meta: settings, if any.
    Report.from_runs() reads the tables from run folders (cvbench's, tune's or one
    experiment's), and cvbench returns one for its fits.
    """

    def __init__(self, history, tests, predictions, keys, meta=None):
        self.history, self.tests, self.predictions = history, tests, predictions
        self.keys, self.meta = list(keys), dict(meta or {})

    @classmethod
    def from_runs(cls, root, levels=()):
        """
        Read the run folders under root, <root>/<level>/.../split_NN, into a report whose keys
        are the levels and "split", e.g. from_runs("results/runs", levels=["model"]) for
        cvbench's runs, or from_runs(logdir) for one experiment's.
        """
        files = {"history": "epochs.csv", "tests": "tests.csv", "predictions": "predictions.csv"}
        tables = {name: [] for name in files}
        for run in sorted(glob.glob(os.path.join(root, *["*"] * len(levels), "split_*"))):
            *names, split = os.path.relpath(run, root).split(os.sep)
            labels = {**dict(zip(levels, names)), "split": int(split.removeprefix("split_"))}
            for name, file in files.items():
                if os.path.exists(os.path.join(run, file)):
                    table = pd.read_csv(os.path.join(run, file))
                    tables[name].append(pd.concat(
                        [pd.DataFrame(labels, index=table.index), table], axis=1
                    ))
        frames = {name: pd.concat(found, ignore_index=True) if found else pd.DataFrame()
                  for name, found in tables.items()}
        return cls(**frames, keys=[*levels, "split"])

    def plot_scores(self, metric, by=None, selection=None, horizontal=False, chance=None,
                    show_outliers=False, show=True):
        """
        Box-plot a test score per group across runs, best median first.
            - metric: a tests column, e.g. "test_auc";
            - by: the column whose values make the groups (default: the first key);
            - selection: which selection's tests (default: the first);
            - horizontal: a row per group, for many groups;
            - chance: a reference line, e.g. 0.5 for an AUC.
        """
        tests, by = self._selected(self.tests, selection), by or self.keys[0]
        order = tests.groupby(by)[metric].median().sort_values(ascending=False).index.tolist()
        scores = [tests.loc[tests[by] == group, metric].dropna().to_numpy() for group in order]

        # boxes left to right, or top to bottom when horizontal
        height = max(4.0, 0.5 * len(order) + 1.5) if horizontal else 4.5
        fig, ax = plt.subplots(figsize=(7.5, height))
        positions = np.arange(len(order), 0, -1) if horizontal else np.arange(1, len(order) + 1)
        ax.boxplot(scores, positions=positions, orientation="horizontal" if horizontal else "vertical", showfliers=show_outliers,
                   patch_artist=True, boxprops=dict(facecolor="white", edgecolor="black"))
        (ax.set_yticks if horizontal else ax.set_xticks)(positions, order)
        (ax.set_xlabel if horizontal else ax.set_ylabel)(metric)
        if chance is not None:
            line = ax.axvline if horizontal else ax.axhline
            line(chance, color="lightblue", linestyle="dashed", linewidth=1)
        ax.grid(True, axis="x" if horizontal else "y", linestyle=":", linewidth=0.5)
        return _finish(fig, show)

    def plot_curves(self, metric="loss", by=None, show=True):
        """
        Plot a metric's train and valid curves over epochs: a panel per group (by, default the
        first key), a line per run. Runs of a single epoch (e.g. LR's one fit) are left out.
        """
        by = by or self.keys[0]
        columns = [f"{part}_{metric}" for part in ("train", "valid")]
        if not set(columns) & set(self.history.columns):
            raise KeyError(f"no {columns} in the history; it has {list(self.history.columns)}")
        runs = [run for _, run in self.history.groupby(self.keys, sort=False) if len(run) > 1]
        groups = list(dict.fromkeys(run[by].iloc[0] for run in runs))

        fig, axs = plt.subplots(len(groups), 1, figsize=(7.5, max(3.0 * len(groups), 3.5)),
                                squeeze=False)
        for ax, group in zip(axs[:, 0], groups):
            for run in (run for run in runs if run[by].iloc[0] == group):
                for column, color, style in zip(columns, ("C0", "C1"), ("-", "--")):
                    if column in run:
                        ax.plot(run["epoch"], run[column], color=color, linestyle=style,
                                alpha=0.4, linewidth=1.2)
            ax.set_title(f"{group}: {metric}")
            ax.set_xlabel("epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, linestyle=":", linewidth=0.5)
        handles = [Line2D([0], [0], color="C0", label="train"),
                   Line2D([0], [0], color="C1", linestyle="--", label="valid")]
        fig.legend(handles=handles, loc="upper right")
        return _finish(fig, show, rect=(0, 0, 0.88, 1))

    def plot_confusion(self, by=None, true="label", scores="logits", selection=None,
                       normalize="true", max_cols=3, show=True):
        """
        Plot confusion matrices, a panel per group (by, default the first key), pooled over its
        runs' test samples: the true classes (column `true`) against the predicted ones, the
        argmax of the scores_0, scores_1, ... columns (e.g. logits_0, logits_1).
            - normalize: "true" (rows sum to 1: recall on the diagonal), "pred" (columns sum
              to 1: precision) or None (counts); the cells always show counts.
        """
        if normalize not in ("true", "pred", None):
            raise ValueError(f"normalize must be 'true', 'pred' or None; got {normalize!r}")
        predictions, by = self._selected(self.predictions, selection), by or self.keys[0]
        columns = [c for c in predictions.columns if re.fullmatch(rf"{scores}_\d+", c)]
        if true not in predictions or not columns:
            raise KeyError(f"plot_confusion needs {true!r} and {scores}_* columns; the "
                           f"predictions have {list(predictions.columns)}")

        # a panel per group: counts of (true, predicted) pairs, shaded as normalized
        groups = predictions.groupby(by, sort=False)
        n_classes, n_cols = len(columns), min(max_cols, groups.ngroups)
        n_rows = -(-groups.ngroups // n_cols)
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.9 * n_rows),
                                squeeze=False)
        for ax, (group, rows) in zip(axs.ravel(), groups):
            counts = np.zeros((n_classes, n_classes), dtype=int)
            np.add.at(counts, (rows[true].to_numpy(int), rows[columns].to_numpy().argmax(1)), 1)
            total = {"true": counts.sum(1, keepdims=True), "pred": counts.sum(0, keepdims=True)}
            shown = counts / np.maximum(total[normalize], 1) if normalize else counts
            image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else shown.max())
            for i in range(n_classes):
                for j in range(n_classes):
                    dark = shown[i, j] > 0.6 * shown.max()
                    ax.text(j, i, f"{counts[i, j]:d}", ha="center", va="center", fontsize=9,
                            color="white" if dark else "black")
            ax.set_xticks(range(n_classes))
            ax.set_yticks(range(n_classes))
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{group} (acc {np.trace(counts) / max(counts.sum(), 1):.2f})")
            fig.colorbar(image, ax=ax, fraction=0.046)
        for ax in axs.ravel()[groups.ngroups:]:
            ax.axis("off")
        return _finish(fig, show)

    def _selected(self, table, selection=None):
        """Return a table's rows of one selection (default: the tests' first)."""
        if "selection" not in table or table.empty:
            return table
        return table[table["selection"] == (selection or self.tests["selection"].iloc[0])]


def _finish(fig, show, rect=(0, 0, 1, 1)):
    """Lay the figure out, then show it (and return None) or return it."""
    fig.tight_layout(rect=rect)
    if show:
        plt.show()
        return None
    return fig
