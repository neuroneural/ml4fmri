"""
Cross-validation benchmark of ml4fmri models on fMRI time series, with the model inputs it
builds from them by name: "timeseries" (z-scored) and "fnc" (functional connectivity
matrices). Its results come back as a report.Report.

Use example:
```python
from ml4fmri import cvbench
report = cvbench(data, labels, models=["meanMLP", "LSTM"], n_folds=8,
                 sample_ids=subject_ids, save_dir="results/mdd_vs_hc")
report.plot_scores("test_auc", chance=0.5)
report.plot_curves("loss")
report.plot_confusion()
report.tests          # model,fold,selection: best epoch's scores
report.predictions    # model,fold,selection,part,sample_id: test-fold logits and labels
```

The run folders are written as the fits finish, the cvbench_*.csv tables at the end; after an
interruption, Report.from_runs("<save_dir>/runs", levels=["model"]) reads the finished runs.
Layout of a results directory:

```
<save_dir>/
├── cvbench_meta.json            # version, seeds, settings, status
├── cvbench_train.csv            # model,fold,epoch,...: every epoch of every fit
├── cvbench_test.csv             # model,fold,selection,...: best epoch's valid and test scores
├── cvbench_predictions.csv      # model,fold,selection,part,sample_id,y_true,y_pred,p_0,...
├── references.bib               # BibTeX of the models run
├── fold_records/
│   ├── sample_order.csv         # pos,sample_id: decodes indices.json; only with sample_ids=
│   └── fold_00/indices.json     # positional train/valid/test indices
└── runs/<model>/split_00/       # the Trainer's logs: config.yaml, epochs.csv, checkpoints/...
```

Notes
-----
- Data are time series (B, T, D) with integer labels (B,); models get input_size=D,
  output_size=n_classes, and their inputs from make_inputs.
- devices=[0, 1, ...] runs (model, fold) fits in parallel, one worker process per GPU;
  custom models reach the workers by value, so a notebook or script can define them.
  Under torchrun keep devices=None: each fit then runs DDP across the launched processes.
"""

import json
import logging
import os
import warnings
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from scipy.special import softmax

from .data import ArrayDataset
from .experiment import Experiment
from .metrics import confusion_counts
from .models import MODELS, cite, input_names, select_models
from .report import Report
from .splits import make_splits
from .utils import nested, run_jobs

logging.basicConfig(
    format="%(name)s %(levelname)s: %(message)s",
    level=logging.INFO,
)


def zscore(x, axis=1, eps=1e-8):
    """Z-score along `axis` (time, for [batch, time, features])."""
    x = np.asarray(x)
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + eps)


def corrcoef(x, eps=1e-8):
    """Compute Pearson correlations between features over time: [B, T, D] -> [B, D, D]."""
    z = zscore(x, axis=1, eps=eps)
    c = np.einsum("btd,bte->bde", z, z) / z.shape[1]

    # make it exactly symmetric, with a unit diagonal
    c = 0.5 * (c + c.transpose(0, 2, 1))
    c[:, np.arange(c.shape[1]), np.arange(c.shape[1])] = 1.0
    return c


def make_inputs(data, names):
    """Build model inputs by name (the fields a model's forward takes), as {name: array}."""
    builders = {"timeseries": zscore, "fnc": corrcoef}
    unknown = [name for name in names if name not in builders]
    if unknown:
        raise ValueError(f"unknown inputs {unknown}; available: {list(builders)}")
    return {name: builders[name](data) for name in names}


def _order_columns(df, first=("model", "fold", "selection", "part")):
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
    splits=None,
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
    params : config overrides as dotted keys (see ml4fmri/config.yaml), for every model or
        as {model name: overrides}, e.g. {"experiment.epochs": 100, "optimizer.params.lr":
        1e-3, "model.params.hidden_size": 64}. Model defaults are their papers'.
    n_folds, val_ratio, cv_seed, val_seed : stratified folds; valid is val_ratio of each
        fold's training part.
    splits : ready folds instead, from splits.make_splits, e.g. stratified by label and site or
        leaving one site out (groups=sites, n_folds=None); n_folds, val_ratio, cv_seed and
        val_seed are then unused.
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
    if data.shape[0] != labels.shape[0]:
        raise ValueError(f"data has {data.shape[0]} samples but labels has {labels.shape[0]}")
    if data.ndim != 3:
        raise ValueError(f"data needs 3 dimensions (samples, time, features); got {data.shape}")
    # check for NaNs
    if np.isnan(data).any():
        warnings.warn("Found NaN values in 'data' array", UserWarning)
    if np.isnan(labels).any():
        warnings.warn("Found NaN values in 'labels' array", UserWarning)

    B, T, D = data.shape
    C = np.unique(labels).shape[0]
    if C < 2:
        raise ValueError(f"labels need at least 2 classes; got {C}")

    ## sample identifiers: default to positional, but let the caller supply real IDs
    sample_ids_provided = sample_ids is not None
    if sample_ids is None:
        sample_ids = np.arange(B)
    else:
        sample_ids = np.asarray(sample_ids)
        if sample_ids.shape[0] != B:
            raise ValueError(f"sample_ids has {sample_ids.shape[0]} entries but data has "
                             f"{B} samples")
        if len(np.unique(sample_ids)) != B:
            raise ValueError("sample_ids must be unique; duplicates would make the logged "
                             "predictions ambiguous")

    LOGGER.info(f"Got DATA in shape {data.shape} and LABELS in shape {labels.shape}")
    LOGGER.info(f"Unique labels: {np.unique(labels)}, Counts: {np.bincount(labels)}")
    LOGGER.info(f"Assuming that (#Samples = {B}, Time = {T}, #Features = {D})")

    # the models: a set, names or custom classes; by default all on a GPU or Apple MPS, the
    # lite ones otherwise
    if models is None:
        accelerated = torch.cuda.is_available() or torch.backends.mps.is_available()
        models = "all" if accelerated else "lite"
    final_model_dict = select_models(models, custom_models)
    LOGGER.info(f"Running models: {list(final_model_dict)}")
    if D * D > 10000 and any("fnc" in input_names(cls) for cls in final_model_dict.values()):
        LOGGER.warning(f"HIGH DIM FNC: Given input time series with {D} features, the FNC matrices derived for FNC models will have {D*D} elements")

    # split samples into folds (train/valid/test sample indices), unless they're given;
    # the dataset checks them
    splits_given = splits is not None
    if splits_given:
        n_folds = len(splits)
    else:
        splits = make_splits(
            labels, n_folds=n_folds, val_ratio=val_ratio, cv_seed=cv_seed, val_seed=val_seed
        )
    if devices is not None and state.num_processes > 1:
        raise ValueError("devices= starts its own workers; run plain python, not torchrun")

    # the results directory, which rank 0 writes
    started = datetime.now()
    out_dir = None
    if save_dir is not False:
        stamp = started.strftime("%Y%m%d_%H%M%S")
        save_dir = save_dir or os.path.join(os.getcwd(), f"cvbench_{stamp}")
        out_dir = os.fspath(save_dir)
    write = out_dir is not None and state.is_main_process

    # one dataset of the folds and the inputs the models take (timeseries, fnc), each built once
    names = sorted({name for model in final_model_dict.values() for name in input_names(model)})
    dataset = ArrayDataset(splits, **make_inputs(data, names), label=labels)

    # one experiment per model: cvbench's settings, then the params, over the package defaults
    per_model = bool(params) and all(isinstance(v, dict) for v in params.values())
    experiments = {}
    for name, model_cls in final_model_dict.items():
        config = OmegaConf.create({
            "model": {"params": {"input_size": int(D), "output_size": int(C)}},
            "experiment": {
                "selection": [list(s) for s in selection],
                "metrics": ["classification"],
                "predictions_csv": ["logits", "label"],
                "seed": int(init_seed),
                "logdir": out_dir and os.path.join(out_dir, "runs", name),
                "keep_checkpoints": bool(save_checkpoints),
                "trainer": trainer_kwargs,
            },
        })
        overrides = nested(params.get(name, {}) if per_model else params or {})
        experiments[name] = Experiment(OmegaConf.merge(config, overrides), dataset, model=model_cls)

    # create the results directory once the configs are checked
    if write:
        os.makedirs(out_dir, exist_ok=True)
        LOGGER.info(f"Saving results to: {out_dir}")
        _write_records(out_dir, splits, sample_ids if sample_ids_provided else None,
                       final_model_dict.values())

    # write the run's meta information
    meta = {
        "status": "running",
        "ml4fmri_version": version("ml4fmri"),
        "created": started.isoformat(timespec="seconds"),
        "finished": None,
        "elapsed_seconds": None,
        "models": list(final_model_dict.keys()),
        "custom_models": [m for m, cls in final_model_dict.items() if cls is not MODELS.get(m)],
        "data": {
            "n_samples": int(B),
            "n_timepoints": int(T),
            "input_size": int(D),
            "n_classes": int(C),
            "class_counts": {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
            "sample_ids_provided": bool(sample_ids_provided),
        },
        "cv": {"n_folds": int(n_folds), "val_ratio": float(val_ratio),
               "splits_given": splits_given},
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

    # run one job per (model, fold): here, or in one worker per GPU
    jobs = [(name, fold_idx) for name in experiments for fold_idx in range(n_folds)]
    shared = {"experiments": experiments, "n_classes": int(C)}
    results = run_jobs(_run_job, jobs, shared, devices)

    # one table per log, rows by (model, fold): parallel workers finish in any order
    def collect(logs):
        if not logs:
            return pd.DataFrame()
        df = pd.concat(logs, ignore_index=True).sort_values(["model", "fold"], kind="stable")
        return _order_columns(df.reset_index(drop=True))

    train_logs, test_logs, prediction_logs = [], [], []
    for (model_name, fold_idx), result in results:
        stamp = {"model": model_name, "fold": fold_idx}
        train_logs.append(pd.DataFrame(result["history"]).assign(**stamp))

        # its test scores per selection, and test predictions by sample id; none when the
        # valid metric was never finite (the Experiment warns)
        if result["tests"]:
            test_logs.append(pd.DataFrame(result["tests"]).assign(
                **stamp, n_params=result["n_params"], minutes=result["minutes"]))
            predictions = result["predictions"].assign(**stamp)
            sample_indices = predictions.pop("sample_index").to_numpy()
            predictions.insert(0, "sample_id", sample_ids[sample_indices])
            prediction_logs.append(predictions)

        if state.is_main_process and result["tests"]:
            first = result["tests"][0]
            LOGGER.getChild(model_name).info(
                f"Fold {fold_idx + 1:02d}/{n_folds:02d}: {first['selection']} best at epoch "
                f"{first['epoch']} | test AUC {first.get('test_auc', float('nan')):.3f} | "
                f"{result['minutes'] * 60:.1f} s"
            )

    finished = datetime.now()
    meta["status"] = "completed"
    meta["finished"] = finished.isoformat(timespec="seconds")
    meta["elapsed_seconds"] = round((finished - started).total_seconds(), 1)
    report = Report(collect(train_logs), collect(test_logs), collect(prediction_logs),
                    keys=["model", "fold"], meta=meta)

    # the tables, once: the predictions file with y_true, y_pred and probabilities
    _write_meta(meta, out_dir if write else None)
    if write:
        report.history.to_csv(os.path.join(out_dir, "cvbench_train.csv"), index=False)
        report.tests.to_csv(os.path.join(out_dir, "cvbench_test.csv"), index=False)
        _probabilities(report.predictions, int(C)).to_csv(
            os.path.join(out_dir, "cvbench_predictions.csv"), index=False)
    return report


def _write_records(out_dir, splits, sample_ids, models):
    """
    Write the folds' sample indices (fold_records/fold_NN/indices.json), the sample order
    with the sample ids, if given (fold_records/sample_order.csv), and the models' BibTeX.
    """
    records_dir = os.path.join(out_dir, "fold_records")
    for fold_idx, split in enumerate(splits):
        fold_dir = os.path.join(records_dir, f"fold_{fold_idx:02d}")
        os.makedirs(fold_dir, exist_ok=True)
        with open(os.path.join(fold_dir, "indices.json"), "w") as f:
            json.dump({k: v.tolist() for k, v in split.items()}, f, indent=2)
    if sample_ids is not None:
        pd.DataFrame({"pos": np.arange(len(sample_ids)), "sample_id": sample_ids}).to_csv(
            os.path.join(records_dir, "sample_order.csv"), index=False)
    with open(os.path.join(out_dir, "references.bib"), "w") as f:
        f.write(cite(*models))


def _write_meta(meta, out_dir):
    """Write cvbench_meta.json, when there is a results directory."""
    if out_dir is not None:
        with open(os.path.join(out_dir, "cvbench_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)


def _run_job(job, experiments, n_classes):
    """
    Fit one (model, fold) job and add each test's confusion counts, from its predictions;
    module-level so worker processes can run it.
    """
    name, fold_idx = job
    result = experiments[name].fit(fold_idx)
    if not result["tests"]:  # no best epoch, so nothing tested
        return result

    # each test's confusion counts: labels against the argmax of the logits
    table = result["predictions"]
    predicted = table[[f"logits_{c}" for c in range(n_classes)]].to_numpy().argmax(1)
    table = table.assign(predicted=predicted, label=table["label"].astype(int))
    for row in result["tests"]:
        tables = table[table["selection"] == row["selection"]].groupby("part")
        for part, part_table in tables:
            counts = confusion_counts(part_table["predicted"], part_table["label"], n_classes)
            row.update({f"{part}_{k}": v for k, v in counts.items()})
    return result


def _probabilities(predictions, n_classes):
    """
    Return cvbench's predictions file: the predictions with y_true, y_pred and p_0, p_1, ...
    (the softmax of the logits) in place of the labels and logits.
    """
    if predictions.empty:
        return predictions
    logits = [f"logits_{c}" for c in range(n_classes)]
    probs = softmax(predictions[logits].to_numpy(np.float64), axis=1)
    return predictions.drop(columns=["label", *logits]).assign(
        y_true=predictions["label"].astype(int), y_pred=probs.argmax(1),
        **{f"p_{c}": probs[:, c] for c in range(n_classes)},
    )
