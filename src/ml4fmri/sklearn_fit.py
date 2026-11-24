"""
Scikit-learn-style models (e.g. LR), fitted on an Experiment's splits without the Trainer:
Experiment.fit hands models without forward to fit_sklearn. Such a model has (see models/LR.py):
    - fit(inputs, label) -> self and predict(inputs) -> {"logits": ...}, taking batch fields
      by argument name, as a torch model's forward does;
    - criterion(logits, label) -> the loss it is scored with, and n_params, its fitted weights.
The fit reads the train part into memory, as scikit-learn needs; scoring reads every part
batch by batch, so it works with sources too large for memory.
"""

import os
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf

from .metrics import Meter, Metric, merge_metrics
from .utils import arg_names, pick


def fit_sklearn(experiment, split_idx):
    """
    Fit a scikit-learn-style model on a split's train part, score it on every part and return
    what Experiment.fit returns; with experiment.logdir, write the run's folder. The one fit
    stands for the best epoch of every selection.
    """
    from .experiment import _predictions_table  # here: experiment.py imports this module

    started = time.time()
    settings, split = experiment.config.experiment, experiment.dataset.splits[split_idx]
    set_seed(settings.seed + split_idx)
    model = experiment.model_cls(**OmegaConf.to_container(experiment.config.model.params))
    name, inputs = type(model).__name__, arg_names(model.predict)
    loss_inputs = arg_names(model.criterion)
    model_metrics = getattr(model, "metrics", None) or {}
    metrics = merge_metrics(experiment.metrics, model_metrics, f"model {name}")
    loader_for = partial(experiment.dataset.loader_for, batch_size=settings.batch_size,
                         fields=experiment.fields)
    names = settings.predictions_csv  # values per test sample; None: all

    # fit on the train part, read into memory as scikit-learn needs
    batches = list(loader_for(split["train"]))
    train = {k: np.concatenate([np.asarray(batch[k]) for batch in batches]) for k in batches[0]}
    model.fit(*pick(train, arg_names(model.fit), needed_by=name))

    # score every part batch by batch, as a pass does: the loss, then the metrics
    scores, tables = {}, []
    for part, spec in split.items():
        loader = loader_for(spec)
        meter = Meter({"loss": Metric(per_batch_fn=lambda loss: loss), **metrics},
                      collect=[*loss_inputs, *(names or [])])
        for batch in loader:
            arrays = [np.asarray(value) for value in pick(batch, inputs, needed_by=name)]
            batch.update({k: torch.as_tensor(v) for k, v in model.predict(*arrays).items()})
            batch["loss"] = model.criterion(*pick(batch, loss_inputs, needed_by="the loss"))
            meter.update(batch)
        meter.sync()
        scores.update({f"{part}_{k}": v for k, v in meter.compute().items()})

        # a test part's predictions, by sample index (the loader's ids, if any)
        if part.startswith("test") and (names is None or len(names) > 0):
            values, ids = meter.sample_values, getattr(loader.dataset, "ids", None)
            sample_indices = values["index"] if ids is None else ids[values["index"]]
            tables += [_predictions_table(values, names, selection, part, sample_indices)
                       for selection, _ in settings.selection]

    # one history row, and the same test row under every selection
    history = [{"epoch": 0, **{k: v for k, v in scores.items() if not k.startswith("test")}}]
    tests = [{"selection": selection, "epoch": 0, "epochs_run": 1,
              **{k: v for k, v in scores.items() if not k.startswith("train")}}
             for selection, _ in settings.selection]
    predictions = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    # the run's folder, as Experiment.fit writes one
    logdir = experiment._split_logdir(split_idx)
    if logdir is not None:
        os.makedirs(logdir, exist_ok=True)
        runtime = {"runtime": {"split_idx": split_idx, "seed": settings.seed + split_idx}}
        OmegaConf.save(OmegaConf.merge(experiment.config, runtime),
                       os.path.join(logdir, "config.yaml"))
        pd.DataFrame(history).to_csv(os.path.join(logdir, "epochs.csv"), index=False)
        pd.DataFrame(tests).to_csv(os.path.join(logdir, "tests.csv"), index=False)
        if tables:
            predictions.to_csv(os.path.join(logdir, "predictions.csv"), index=False)
    return {"history": history, "tests": tests, "predictions": predictions,
            "n_params": model.n_params, "minutes": round((time.time() - started) / 60, 3)}
