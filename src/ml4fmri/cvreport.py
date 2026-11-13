"""
Cross-validation benchmark of ml4fmri models, and the report object for its results.

Use example:
```python
from ml4fmri import cvbench
report = cvbench(data, labels, models=["meanMLP", "LSTM"], n_folds=8,
                 sample_ids=subject_ids, save_dir="results/mdd_vs_hc")
report.plot_scores()
report.plot_training_curves()
report.plot_confusion()
df_test = report.get_test_dataframe()          # model,fold,selection: best epoch's scores
df_pred = report.get_predictions_dataframe()   # test-fold probabilities
```

Results are written as the run proceeds, so an interrupted run leaves usable partial
results behind. Layout of a results directory:

```
<save_dir>/
├── cvbench_meta.json            # version, seeds, settings, status
├── cvbench_train.csv            # model,fold,epoch,...: every epoch of every fit
├── cvbench_test.csv             # model,fold,selection,...: best epoch's valid and test scores
├── cvbench_predictions.csv      # model,fold,selection,sample_id,y_true,y_pred,p_0,...,p_{C-1}
├── references.bib               # BibTeX of the models run
├── fold_records/
│   ├── sample_order.csv         # pos,sample_id: decodes indices.json; only with sample_ids=
│   └── fold_00/indices.json     # positional train/valid/test indices
└── runs/<model>/fold_00/        # the Trainer's logs: config.yaml, epochs.csv, checkpoints/...
```

Notes
-----
- Data are time series (B, T, D) with integer labels (B,); models get input_size=D,
  output_size=n_classes, and their inputs from ml4fmri.data.make_inputs.
- devices=[0, 1, ...] runs (model, fold) fits in parallel, one worker process per GPU;
  custom models must then be importable (not defined in a notebook or __main__).
  Under torchrun keep devices=None: each fit then runs DDP across the launched processes.
"""

import builtins
import json
import logging
import os
import warnings
from collections import OrderedDict
from datetime import datetime
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from accelerate import PartialState
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .cv import fit_fold, make_splits
from .data import make_inputs
from .models import MODELS as REGISTRY, cite, input_names
from .utils import run_jobs

logging.basicConfig(
    format="%(name)s %(levelname)s: %(message)s",
    level=logging.INFO,
)

# -----------------------------
# CV runner (cvbench)
# -----------------------------

MODELS = [
    'LR',
    'meanMLP',
    'MILC',
    'Transformer',
    'meanTransformer',
    'BNT',
    'BrainNetCNN',
    'LSTM',
    'meanLSTM',
    'FBNetGen',
    'DICE',
    'Glacier',
    'BolT'
]

LITE_MODELS = [
    'LR',
    'meanMLP',
    'MILC',
    'BNT',
]

TS_MODELS = [
    'meanMLP',
    'MILC',
    'Transformer',
    'meanTransformer',
    'LSTM',
    'meanLSTM',
    'DICE',
    'Glacier',
    'BolT'
]

FNC_MODELS = [
    'LR',
    'BNT',
    'BrainNetCNN',
    'FBNetGen',
]


def _order_columns(df, first=("model", "fold", "selection")):
    """Move identifier columns to the front, preserving the order of the rest."""
    lead = [c for c in first if c in df.columns]
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest]


def cvbench(
    data,
    labels,
    models=None,
    custom_models=None,
    params=None,
    n_folds: int = 10,
    val_ratio: float = 0.2,
    cv_seed: int = 42,
    val_seed: int = 42,
    init_seed: int = 42,
    selection=(("valid_loss", "min"),),
    devices=None,
    sample_ids=None,
    save_dir=None,
    save_checkpoints: bool = True,
    **trainer_kwargs,
):
    """
    Run cross-validation across models and return a Report.

    Parameters
    ----------
    data : array (B, T, D)
    labels : array (B,)
    models : "lite" | "all" | "ts" | "fnc" | a model name | list of names. Default: "lite"
        on CPU, "all" when a GPU or Apple MPS is available.
    custom_models : model class (or list) following the ml4fmri model contract (see
        ml4fmri.models.meanMLP); run alongside the bundled ones, or replacing same-named ones.
    params : flat params for every model, or {model name: params}: model hyperparameters,
        lr, weight_decay, scheduler and its arguments, epochs (200), patience (30),
        batch_size (64); see ml4fmri.cv.resolve. Model defaults are their papers'.
    n_folds, val_ratio, cv_seed, val_seed : stratified folds; valid is val_ratio of each
        fold's training part.
    init_seed : fold k seeds with init_seed + k (model init, batch order, dropout).
    selection : valid columns that pick best epochs, each one tested, e.g.
        [("valid_loss", "min"), ("valid_auc", "max")].
    devices : GPU ids for parallel (model, fold) fits, one worker process per GPU; None runs
        the fits one by one in this process.
    sample_ids : unique ids (B,) logged with the predictions; default: sample indices.
    save_dir : results directory; default ./cvbench_<timestamp>/, False keeps results in memory.
    save_checkpoints : keep each fit's best-weight checkpoints.
    trainer_kwargs : extra Trainer arguments, e.g. mixed_precision="bf16", compile=True.
    """
    LOGGER = logging.getLogger("cvbench")
    state = PartialState()  # process info (rank, main or not), across processes under torchrun

    # check data
    data = np.asarray(data)
    labels = np.asarray(labels)
    assert data.shape[0] == labels.shape[0], f"data and labels batch dimensions mismatch (data {data.shape}[0] != labels {labels.shape[0]})"
    assert data.ndim == 3, f"Expected data with 3 dimensions (Batch, Time, (D)Features); got {data.shape}"
    # check for NaNs
    if np.isnan(data).any():
        warnings.warn("Found NaN values in 'data' array", UserWarning)
    if np.isnan(labels).any():
        warnings.warn("Found NaN values in 'labels' array", UserWarning)

    B, T, D = data.shape
    C = np.unique(labels).shape[0]
    assert C >= 2, f"Expected at least 2 classes in labels; got {C}"

    ## sample identifiers: default to positional, but let the caller supply real IDs
    sample_ids_provided = sample_ids is not None
    if sample_ids is None:
        sample_ids = np.arange(B)
    else:
        sample_ids = np.asarray(sample_ids)
        assert sample_ids.shape[0] == B, \
            f"sample_ids has {sample_ids.shape[0]} entries but data has {B} samples"
        assert len(np.unique(sample_ids)) == B, \
            "sample_ids must be unique; duplicates would make logged predictions ambiguous"

    LOGGER.info(f"Got DATA in shape {data.shape} and LABELS in shape {labels.shape}")
    LOGGER.info(f"Unique labels: {np.unique(labels)}, Counts: {np.bincount(labels)}")
    LOGGER.info(f"Assuming that (#Samples = {B}, Time = {T}, #Features = {D})")

    # pick default models: all on a GPU or Apple MPS, the lite ones otherwise
    if models is None:
        accelerated = torch.cuda.is_available() or torch.backends.mps.is_available()
        models = "all" if accelerated else "lite"

    # model discovery and selection routine
    chosen_model_dict = {}

    available_model_dict = dict(REGISTRY)
    if models == 'all' or models == builtins.all: # second option for users who forget to put quotes
        chosen = MODELS
    elif models == 'lite':
        chosen = LITE_MODELS
    elif models == 'ts':
        chosen = TS_MODELS
    elif models == 'fnc':
        chosen = FNC_MODELS
    elif isinstance(models, str):
        chosen = [models]
        assert models in available_model_dict, f"Model '{models}' not found among available models: {list(available_model_dict.keys())}"
    elif isinstance(models, list):
        chosen = models
        missing = [m for m in models if m not in available_model_dict]
        assert not missing, f"Models {missing} not found among available models: {list(available_model_dict.keys())}"
    else:
        raise ValueError(f"{models} (type {type(models)}) is not a valid model specification")
    chosen_model_dict = {m: available_model_dict[m] for m in chosen}

    # handle custom models passed by the user
    custom_models_list = [] if custom_models is None else custom_models if isinstance(custom_models, list) else [custom_models]
    # rough check; it doesn't guarantee that the models will work yet, but it's a start for debugging
    for model_class in custom_models_list:
        assert isinstance(model_class, type), f"Custom model '{model_class}' is not a class"
        assert hasattr(model_class, "forward") and hasattr(model_class, "criterion"), \
            f"Custom model '{model_class}' needs forward() and criterion(); " \
            "see ml4fmri.models.meanMLP for the model contract"
        if model_class.__name__ in chosen_model_dict:
            LOGGER.warning(
                f"Custom model '{model_class.__name__}' has the same name as one of the bundled models; it will replace it"
            )
        chosen_model_dict[model_class.__name__] = model_class
    custom_model_dict = {model_class.__name__: model_class for model_class in custom_models_list}

    final_model_dict = OrderedDict()
    final_model_dict.update(custom_model_dict)
    for k, v in chosen_model_dict.items():
        if k not in final_model_dict:
            final_model_dict[k] = v

    LOGGER.info(
        f"Running models: {list(final_model_dict.keys())}"
    )

    if any(fnc_model in final_model_dict for fnc_model in FNC_MODELS):
        if D*D > 10000:
            LOGGER.warning(f"HIGH DIM FNC: Given input time series with {D} features, the FNC matrices derived for FNC models will have {D*D} elements")


    # split samples into folds: train/valid/test sample indices per fold
    splits = make_splits(labels, n_folds, val_ratio, cv_seed, val_seed)
    if devices is not None and state.num_processes > 1:
        raise ValueError("devices= starts its own workers; run plain python, not torchrun")

    # create the results directory (rank 0 writes)
    started = datetime.now()
    out_dir = None
    if save_dir is not False:
        stamp = started.strftime("%Y%m%d_%H%M%S")
        save_dir = save_dir or os.path.join(os.getcwd(), f"cvbench_{stamp}")
        out_dir = os.fspath(save_dir)
    write = out_dir is not None and state.is_main_process
    if write:
        os.makedirs(out_dir, exist_ok=True)
        LOGGER.info(f"Saving results to: {out_dir}")

        # save fold records and sample order
        records_dir = os.path.join(out_dir, "fold_records")
        for fold_idx, split in enumerate(splits):
            fold_dir = os.path.join(records_dir, f"fold_{fold_idx:02d}")
            os.makedirs(fold_dir, exist_ok=True)
            with open(os.path.join(fold_dir, "indices.json"), "w") as f:
                json.dump({k: v.tolist() for k, v in split.items()}, f, indent=2)
        if sample_ids_provided:
            pd.DataFrame({"pos": np.arange(B), "sample_id": sample_ids}).to_csv(
                os.path.join(records_dir, "sample_order.csv"), index=False)

        with open(os.path.join(out_dir, "references.bib"), "w") as f:
            f.write(cite(*final_model_dict.values()))

    # write the run's meta information
    meta = {
        "status": "running",
        "ml4fmri_version": version("ml4fmri"),
        "created": started.isoformat(timespec="seconds"),
        "finished": None,
        "elapsed_seconds": None,
        "models": list(final_model_dict.keys()),
        "custom_models": list(custom_model_dict.keys()),
        "data": {
            "n_samples": int(B),
            "n_timepoints": int(T),
            "input_size": int(D),
            "n_classes": int(C),
            "class_counts": {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
            "sample_ids_provided": bool(sample_ids_provided),
        },
        "cv": {"n_folds": int(n_folds), "val_ratio": float(val_ratio)},
        "seeds": {"cv_seed": int(cv_seed), "val_seed": int(val_seed), "init_seed": int(init_seed)},
        "training": {
            "params": params,
            "selection": [list(s) for s in selection],
            "devices": devices,
            "world_size": state.num_processes,
            "trainer_kwargs": trainer_kwargs,
        },
        "save_checkpoints": bool(save_checkpoints),
    }
    _write_meta(meta, out_dir if write else None)

    # build each input once (timeseries, fnc), shared by the models that use it
    names = sorted({name for model in final_model_dict.values() for name in input_names(model)})
    inputs = make_inputs(data, names)

    # run one job per (model, fold): here, or in one worker per GPU
    jobs = [(name, fold_idx) for name in final_model_dict for fold_idx in range(n_folds)]
    shared = {
        "models": dict(final_model_dict),
        "inputs": inputs,
        "labels": labels,
        "splits": splits,
        "params": params or {},
        "n_classes": int(C),
        "init_seed": int(init_seed),
        "selection": [tuple(s) for s in selection],
        "out_dir": out_dir,
        "keep": bool(save_checkpoints),
        "trainer_kwargs": trainer_kwargs,
    }
    results = run_jobs(_run_job, jobs, shared, devices)

    train_logs, test_logs, prediction_logs = [], [], []
    for (model_name, fold_idx), result in results:
        stamp = {"model": model_name, "fold": fold_idx}

        # collect the fit's epochs, test scores per selection and test predictions by sample id
        train_logs.append(pd.DataFrame(result["history"]).assign(**stamp))
        test_logs.append(pd.DataFrame(result["tests"]).assign(
            **stamp, n_params=result["n_params"], minutes=result["minutes"]))
        predictions = pd.concat(result["predictions"], ignore_index=True).assign(**stamp)
        sample_indices = predictions.pop("sample_index").to_numpy()
        predictions.insert(0, "sample_id", sample_ids[sample_indices])
        prediction_logs.append(predictions)

        # rewrite the CSVs after every fit, so a crash keeps the finished folds
        if write:
            _order_columns(pd.concat(train_logs, ignore_index=True)).to_csv(
                os.path.join(out_dir, "cvbench_train.csv"), index=False)
            _order_columns(pd.concat(test_logs, ignore_index=True)).to_csv(
                os.path.join(out_dir, "cvbench_test.csv"), index=False)
            _order_columns(pd.concat(prediction_logs, ignore_index=True)).to_csv(
                os.path.join(out_dir, "cvbench_predictions.csv"), index=False)

        if state.is_main_process:
            first = result["tests"][0]
            LOGGER.getChild(model_name).info(
                f"Fold {fold_idx + 1:02d}/{n_folds:02d}: {first['selection']} best at epoch "
                f"{first['epoch']} | test AUC {first.get('test_auc', float('nan')):.3f} | "
                f"{result['minutes'] * 60:.1f} s"
            )

    # sort rows by (model, fold): parallel workers finish in any order
    def collect(logs):
        df = pd.concat(logs, ignore_index=True).sort_values(["model", "fold"], kind="stable")
        return _order_columns(df.reset_index(drop=True))

    finished = datetime.now()
    meta["status"] = "completed"
    meta["finished"] = finished.isoformat(timespec="seconds")
    meta["elapsed_seconds"] = round((finished - started).total_seconds(), 1)
    _write_meta(meta, out_dir if write else None)

    return Report(collect(train_logs), collect(test_logs), collect(prediction_logs), meta)


def _write_meta(meta, out_dir):
    """Write cvbench_meta.json, when there is a results directory."""
    if out_dir is not None:
        with open(os.path.join(out_dir, "cvbench_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)


def _run_job(job, models, inputs, labels, splits, params, n_classes, init_seed, selection,
             out_dir, keep, trainer_kwargs):
    """Fit one (model, fold) job; module-level so worker processes can run it."""
    name, fold_idx = job
    model = models[name]
    per_model = bool(params) and all(isinstance(v, dict) for v in params.values())
    logdir = None
    if out_dir is not None:
        logdir = os.path.join(out_dir, "runs", name, f"fold_{fold_idx:02d}")
    return fit_fold(
        model, {name: inputs[name] for name in input_names(model)}, labels, splits[fold_idx],
        params=params.get(name, {}) if per_model else params,
        n_classes=n_classes, logdir=logdir, selection=selection, seed=init_seed + fold_idx,
        keep_checkpoints=keep, **trainer_kwargs,
    )


# -----------------------------
# Public Report object
# -----------------------------

class Report(object):
    """
    Results of a `cvbench` run: the logs, the raw test-fold predictions, and the
    plotting helpers.
    """

    def __init__(self, train_df, test_df, predictions_df, meta):
        self.train_df = pd.DataFrame(train_df).copy()
        self.test_df = pd.DataFrame(test_df).copy()
        self.predictions_df = pd.DataFrame(predictions_df).copy()
        self.meta = dict(meta)

        # plots use the first selection's tests; the dataframes keep them all
        self._tests = self.test_df
        if "selection" in self.test_df and len(self.test_df):
            first = self.test_df["selection"].iloc[0]
            self._tests = self.test_df[self.test_df["selection"] == first]

    def get_train_dataframe(self):
        return self.train_df.copy()

    def get_test_dataframe(self):
        return self.test_df.copy()

    def get_predictions_dataframe(self):
        return self.predictions_df.copy()

    def get_meta(self):
        return self.meta.copy()
    
    def plot_confusion(self, normalize="true", show=True, max_cols=3):
        """
        Confusion matrix heatmap per model, pooled across folds.

        Parameters
        ----------
        normalize : "true" (row-normalised, recall on the diagonal), 
                    "pred" (column-normalised, precision), 
                    or None for raw counts. 
                    Cells are always annotated with raw counts.
        show : call plt.show() instead of returning the figure.
        max_cols : maximum panels per row.
        """
        # sum the per-fold cm_true{i}_pred{j} counts already in the test log. Summing
        # is exact, not an average: every sample is tested exactly once across folds.
        cells = {c: tuple(int(v) for v in c.removeprefix("test_cm_true").split("_pred"))
                 for c in self._tests.columns if c.startswith("test_cm_true")}
        if not cells:
            raise KeyError("No test_cm_true*_pred* columns in this report's test log")
        n_classes = 1 + max(i for i, _ in cells.values())

        matrices = {}
        for model, g in self._tests.groupby("model"):
            cm = np.zeros((n_classes, n_classes), dtype=int)
            for col, (i, j) in cells.items():
                cm[i, j] = g[col].sum()
            matrices[model] = cm

        # best first, matching plot_scores' ordering where a metric is available
        if "test_auc" in self._tests.columns:
            order = (self._tests.groupby("model")["test_auc"].median()
                     .sort_values(ascending=False).index)
            matrices = {m: matrices[m] for m in order if m in matrices}

        n = len(matrices)
        n_cols = min(max_cols, n)
        n_rows = int(np.ceil(n / n_cols))
        fig, axs = plt.subplots(n_rows, n_cols,
                                figsize=(3.6 * n_cols, 3.9 * n_rows), squeeze=False)

        for ax, (model, cm) in zip(axs.ravel(), matrices.items()):
            counts = cm
            if normalize == "true":
                denom = cm.sum(axis=1, keepdims=True)
            elif normalize == "pred":
                denom = cm.sum(axis=0, keepdims=True)
            elif normalize is None:
                denom = None
            else:
                raise ValueError(f"normalize must be 'true', 'pred' or None; got {normalize!r}")
            shown = counts / np.maximum(denom, 1) if denom is not None else counts

            im = ax.imshow(shown, cmap="Blues",
                           vmin=0, vmax=1 if denom is not None else shown.max())
            n_classes = cm.shape[0]
            ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
            ax.set_xlabel("predicted"); ax.set_ylabel("true")
            acc = np.trace(cm) / max(cm.sum(), 1)
            ax.set_title(f"{model} (acc {acc:.2f})")

            # annotate with raw counts, flipping text colour on dark cells
            hi = shown.max() if shown.size else 1
            for i in range(n_classes):
                for j in range(n_classes):
                    ax.text(j, i, f"{counts[i, j]:d}", ha="center", va="center",
                            fontsize=9,
                            color="white" if shown[i, j] > 0.6 * hi else "black")
            fig.colorbar(im, ax=ax, fraction=0.046)

        for ax in axs.ravel()[n:]:
            ax.axis("off")

        fig.tight_layout()
        if show:
            plt.show()
            return None
        return fig

    def plot_scores(self, metric="test_auc", show=True, show_outliers=False):
        """Boxplots of a test metric per model across folds (default: 'test_auc')."""
        if metric not in self._tests.columns:
            raise KeyError("Metric '%s' not found in test_df columns: %s" % (metric, list(self._tests.columns)))
        order = (
            self._tests.groupby("model")[metric]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        data = [self._tests[self._tests["model"] == m][metric].dropna().values for m in order]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))

        # draw blue dashed line at y = 0.5 if plotting an AUC metric
        if 'auc' in metric:
            all_vals = np.concatenate(data)
            if np.nanmin(all_vals) <= 0.5 <= np.nanmax(all_vals):
                ax.axhline(y=0.5, color='lightblue', linestyle='dashed', linewidth=1)

        bp = ax.boxplot(
            data, 
            tick_labels=order, 
            showfliers=show_outliers, 
            patch_artist=True,
            boxprops=dict(facecolor='white', edgecolor='black')
        )
        for patch, model in zip(bp['boxes'], order):
            if model in FNC_MODELS:
                patch.set_hatch('//')

        ax.set_ylabel("Test AUC" if metric == "test_auc" else metric)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5)

        # stagger x tick labels to avoid overlap
        for i, lbl in enumerate(ax.get_xticklabels()):
            offset = 0.05
            x, y = lbl.get_position()
            lbl.set_position((x, y if i % 2 == 0 else y - offset))

        fig.tight_layout()

        if show:
            plt.show()
            return None
        return fig
    
    def plot_scores_h(self, metric="test_auc", show=True, show_outliers=False):
        """
        Horizontal boxplots of a test metric per model across folds.
        """

        if metric not in self._tests.columns:
            raise KeyError("Metric '%s' not found in test_df columns: %s"
                        % (metric, list(self._tests.columns)))

        # Order models by median score (desc) → best first.
        order = (
            self._tests.groupby("model")[metric]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        # Data arrays per model, in that order.
        data = [self._tests.loc[self._tests["model"] == m, metric].dropna().values
                for m in order]

        n = len(order)
        # Positions reversed so the first (best) ends up at the TOP.
        positions = np.arange(n, 0, -1)

        # Figure height scales with number of models.
        fig_h = max(4.0, 0.5 * n + 1.5)
        fig, ax = plt.subplots(figsize=(7.5, fig_h))

        bp = ax.boxplot(
            data,
            vert=False,
            positions=positions,
            showfliers=show_outliers,
            manage_ticks=False,   # we'll manage ticks/labels ourselves
            patch_artist=True,
            boxprops=dict(facecolor='white', edgecolor='black'),
        )
        for patch, model in zip(bp['boxes'], order):
            if model in FNC_MODELS:
                patch.set_hatch('//')

        # draw blue dashed line at x = 0.5 if plotting an AUC metric
        if 'auc' in metric:
            all_vals = np.concatenate(data)
            if np.nanmin(all_vals) <= 0.5 <= np.nanmax(all_vals):
                ax.axvline(x=0.5, color='lightblue', linestyle='dashed', linewidth=1)

        ax.set_xlabel("Test AUC" if metric == "test_auc" else metric)
        ax.set_yticks([])  # hide default tick labels
        ax.grid(True, axis="x", linestyle=":", linewidth=0.5)
        ax.set_ylim(0.5, n + 0.5)

        # Add labels inside the plot, left-aligned, slightly above each box.
        # Use a blended transform: x in axes-coords (0..1), y in data-coords.
        trans = ax.get_yaxis_transform()
        y_offset = 0.15  # how much above the box center
        x_inset = 0.01   # 1% from the left edge inside the axes

        for y, label in zip(positions, order):
            ax.text(x_inset, y + y_offset, label,
                    transform=trans, ha="left", va="bottom")

        fig.tight_layout()

        if show:
            plt.show()
            return None
        return fig
        

    def plot_training_curves(self, show=True, per_model=True):
        """
        Plot train/val curves across epochs for all models & folds.
        Creates TWO figures: (1) loss, (2) AUC (if available).
        """

        train_color, train_style = "blue", "-"
        val_color,   val_style   = "orange", "--"

        df = self.train_df.copy()
        if "model" not in df or "fold" not in df or "epoch" not in df:
            raise KeyError("train_df must contain 'model', 'fold', and 'epoch' columns.")

        models = list(df["model"].unique())
        models = [m for m in models if m != 'LR'] # LR training logs aren't really logs

        plots = [
            ("loss",  "train_loss", "valid_loss"),
            ("auc",   "train_auc",  "valid_auc"),
        ]

        figs = []

        for name, train_key, val_key in plots:
            # skip figure if columns are absent entirely
            if train_key not in df.columns or val_key not in df.columns:
                continue

            if per_model:
                n = len(models)
                fig, axs = plt.subplots(n, 1, figsize=(7.5, max(3.0 * n, 3.5)), sharex=False)
                if n == 1:
                    axs = [axs]
                for ax, model in zip(axs, models):
                    d = df[df["model"] == model]
                    # plot each fold without adding labels (we’ll use custom legend)
                    for _, g in d.groupby("fold"):
                        if train_key in g.columns and val_key in g.columns:
                            ax.plot(g["epoch"], g[train_key],
                                color=train_color, linestyle=train_style,
                                alpha=0.4, linewidth=1.2)
                            ax.plot(g["epoch"], g[val_key],
                                color=val_color,   linestyle=val_style,
                                alpha=0.4, linewidth=1.2)
        
                    ax.set_title(f"{model} – {name}")
                    ax.set_ylabel(name)
                    ax.grid(True, linestyle=":", linewidth=0.5)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax.set_xlabel("epoch")

                # then update the legend handles accordingly:
                handles = [
                    Line2D([0], [0],
                    color=train_color, linestyle=train_style,
                    linewidth=1.5, label="train"),
                    Line2D([0], [0],
                    color=val_color, linestyle=val_style,
                    linewidth=1.5, label="val"),
                ]
                fig.legend(handles=handles, loc="upper right")
                fig.tight_layout(rect=[0, 0, 0.9, 1])
            else:
                fig, ax = plt.subplots(figsize=(7.5, 4.5))
                for _, d in df.groupby("model"):
                    for _, g in d.groupby("fold"):
                        if train_key in g.columns and val_key in g.columns:
                            ax.plot(g["epoch"], g[train_key], color="C0", alpha=0.4, linewidth=1.2)
                            ax.plot(g["epoch"], g[val_key], color="C0", alpha=0.9, linestyle="--", linewidth=1.2)
                ax.set_title(f"Training/Validation {name}")
                ax.set_xlabel("epoch")
                ax.set_ylabel(name)
                ax.grid(True, linestyle=":", linewidth=0.5)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                # custom legend
                handles = [
                    Line2D([0], [0], color="black", linestyle="-", linewidth=1.5, label="train"),
                    Line2D([0], [0], color="black", linestyle="--", linewidth=1.5, label="val"),
                ]
                fig.legend(handles=handles, loc="upper right")
                fig.tight_layout()

            figs.append(fig)

        if show:
            for f in figs:
                plt.show(f)
            return (None, None) if len(figs) == 2 else (None,) * len(figs)

        # return (loss_fig, auc_fig) when both exist; otherwise whatever is available
        return tuple(figs)
