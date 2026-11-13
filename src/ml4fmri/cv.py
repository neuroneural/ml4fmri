"""
Cross-validation building blocks shared by cvbench and tuning: stratified splits, flat
params routed to the model, optimizer, scheduler and trainer, and one model fit on one fold.
"""

import inspect
import os
import shutil
import tempfile
import time
from functools import partial

import numpy as np
import torch
from accelerate.utils import set_seed
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR

from .data import make_loader
from .metrics import (
    Metric, classification, compute_classification_metrics, confusion_counts, prediction_rows,
)
from .models import MODELS, input_names
from .trainer import Trainer

# trainer settings of cv runs, with their defaults (see resolve)
CV_TRAINING_DEFAULTS = {"epochs": 200, "patience": 30, "batch_size": 64}


def make_splits(labels, n_folds=10, val_ratio=0.2, cv_seed=42, val_seed=42):
    """
    Split samples into stratified folds, each a dict of sample indices (into `labels`):
    "test", and "train"/"valid" carved from the rest of the fold.
    """
    labels = np.asarray(labels)
    fold_splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    valid_splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=val_seed
    )

    splits = []
    for rest, test in fold_splitter.split(np.arange(len(labels)), labels):
        train, valid = next(valid_splitter.split(rest, labels[rest]))
        splits.append({"train": rest[train], "valid": rest[valid], "test": test})
    return splits


# ===== LR schedules, stepped every batch =====

def onecycle(optimizer, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=1e4):
    """
    Build torch's OneCycleLR around the optimizer's lr, which it replaces from the first step:
        - start at lr / div_factor;
        - rise to lr over the first pct_start of the steps;
        - anneal to lr / (div_factor * final_div_factor).
    """
    max_lr = [group["lr"] for group in optimizer.param_groups]  # one peak per parameter group
    return OneCycleLR(
        optimizer, max_lr, total_steps=total_steps, pct_start=pct_start,
        div_factor=div_factor, final_div_factor=final_div_factor,
    )


def cosine(optimizer, total_steps, warmup=0.0, min_factor=0.0):
    """Build a warmup over a `warmup` fraction of steps, then cosine decay to lr * min_factor."""
    warmup_steps = int(warmup * total_steps)
    eta_min = optimizer.param_groups[0]["lr"] * min_factor
    decay = CosineAnnealingLR(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=eta_min
    )
    if warmup_steps == 0:
        return decay
    ramp = LinearLR(optimizer, start_factor=1e-3, total_iters=warmup_steps)
    return SequentialLR(optimizer, [ramp, decay], milestones=[warmup_steps])


SCHEDULERS = {"onecycle": onecycle, "cosine": cosine}


def resolve(model_cls, params=None):
    """
    Route flat params, e.g. a cvbench params entry or a tune trial, to the trainer, optimizer,
    scheduler and model; fit_fold builds each from the returned settings. For example for params:
        {
            "hidden_size": 128,       # model
            "lr": 1e-3,               # optimizer
            "scheduler": "onecycle",  # scheduler
            "pct_start": 0.2,         # scheduler: onecycle's argument
            "epochs": 100,            # trainer
        }
    Each place takes:
        - trainer: epochs, patience, batch_size (defaults in CV_TRAINING_DEFAULTS)
        - optimizer: Adam's arguments (lr, weight_decay, ...), over the model's OPTIMIZER
        - scheduler: a SCHEDULERS name ("none" for none), plus its function's arguments
        - model: everything else, checked against its __init__
    A prefix sets the place explicitly, e.g. "model.dropout" or "optimizer.lr"; a flat name
    that fits two places raises.
    """
    params = dict(params or {})
    scheduler_name = params.pop("scheduler", None)
    schedule = SCHEDULERS[scheduler_name] if scheduler_name not in (None, "none") else None

    # list the names each place takes; the model's come from its __init__
    model_args = inspect.signature(model_cls.__init__).parameters
    open_ended = any(p.kind is p.VAR_KEYWORD for p in model_args.values())
    named = {k for k, p in model_args.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    places = {
        "trainer": set(CV_TRAINING_DEFAULTS),
        "optimizer": set(inspect.signature(torch.optim.Adam).parameters) - {"params"},
        "scheduler": set(list(inspect.signature(schedule).parameters)[2:]) if schedule else set(),
        "model": named - {"self", "input_size", "output_size"},
    }

    # route each param by its prefix, or to the one place its flat name fits (default: model)
    routed = {place: {} for place in places}
    for key, value in params.items():
        place, _, arg = key.rpartition(".")
        if not place:
            matches = [p for p, names in places.items() if arg in names]
            if len(matches) > 1:
                raise ValueError(
                    f"{arg!r} fits {matches}; prefix it, e.g. '{matches[0]}.{arg}'"
                )
            place = matches[0] if matches else "model"
        if place not in places:
            raise ValueError(f"unknown prefix in {key!r}; use one of {list(places)}")
        routed[place][arg] = value

    # reject names a place doesn't take; a model with **kwargs takes any
    for place, args in routed.items():
        unknown = sorted(set(args) - places[place])
        if unknown and not (place == "model" and open_ended):
            who = model_cls.__name__ if place == "model" else place
            raise ValueError(f"{who} takes no params {unknown}")

    trainer = routed["trainer"]
    settings = {key: trainer.get(key, default) for key, default in CV_TRAINING_DEFAULTS.items()}
    settings["optimizer"] = {**getattr(model_cls, "OPTIMIZER", {}), **routed["optimizer"]}
    settings["scheduler"] = (
        {"name": scheduler_name, **routed["scheduler"]} if schedule else None
    )
    settings["scheduler_fn"] = partial(schedule, **routed["scheduler"]) if schedule else None
    settings["model"] = routed["model"]
    return settings


def fit_fold(
    model,
    inputs,
    labels,
    split,
    params=None,
    n_classes=None,
    logdir=None,
    selection=(("valid_loss", "min"),),
    seed=0,
    test=True,
    keep_checkpoints=True,
    verbose=False,
    **trainer_kwargs,
):
    """
    Fit one model on one fold and test it: torch models with the Trainer, scikit-learn-style
    models (LR) on train and valid merged. cvbench runs it per (model, fold), tune per
    (trial, fold).
        - model: a model name (a MODELS key) or class;
        - inputs: the model's named inputs for the whole dataset, e.g. {"timeseries": array}
          (data.make_inputs); # TODO please check the mongo examples again. can we in theory pass mongo dataset here, and will it be handled gracefully? feels like mongo works better if we pass dataloaders to it maybe, but I am not sure. in other words, will it work if our inputs are a dataset or a dict of torch datasets or other stuff, not arrays?
        - labels: one class per sample, for the whole dataset; # TODO if dataset works, then we won't need labels. can potentially make whole logic more flexible and adjustable to not just single classificaton in theory. 
        - split: sample indices per part, "train", "valid" and "test" (make_splits);
        - params: flat hyperparameters, e.g. {"lr": 1e-3, "dropout": 0.2, "epochs": 100};
          resolve routes them to the model, Adam, the scheduler, the Trainer (epochs,
          patience) and the loaders (batch_size);
        - n_classes: the model's output size; default: the largest label + 1; # TODO I see a lot assumes classes, can this class fit other tasks too? related to the 2 datasets discussion points above. answer them all together
        - logdir: the Trainer's logdir; default: a temporary one, deleted at the end;
        - selection: the Trainer's selection: valid columns that pick best epochs, each tested;
        - seed: seeds this fit (initial weights, shuffling);
        - test: set False to skip testing each selection's best weights on the test part; # TODO what if we set its logic to always True? sounds like with fit fold thats what we want to do.
        - keep_checkpoints: keep the checkpoints after testing (also the Trainer's save_last);
        - verbose, trainer_kwargs: passed to the Trainer (e.g. mixed_precision, compile).
    Returns a dict:
        - history: the epoch rows;
        - tests: per selection, its best epoch's valid scores and the test scores;
        - predictions: test rows per selection (metrics.prediction_rows);
        - n_params, minutes.
    """
    model_cls = MODELS[model] if isinstance(model, str) else model
    settings = resolve(model_cls, params)
    labels = np.asarray(labels)
    n_classes = n_classes or int(labels.max()) + 1
    started = time.time()
    set_seed(seed)
    if not hasattr(model_cls, "forward"):  # scikit-learn-style: fit and predict_proba
        return _fit_sklearn(
            model_cls, settings, inputs, labels, split, n_classes, selection, test, started
        )

    # loader for a part of this fold (train, valid, test); its ids are the sample indices
    def loader(part, shuffle=False):
        sample_indices = split[part]
        fields = {name: array[sample_indices] for name, array in inputs.items()}
        fields["label"] = labels[sample_indices]
        return make_loader(fields, settings["batch_size"], shuffle, ids=sample_indices)

    # no logdir given: log to a temporary directory, deleted at the end (all processes use rank 0's)
    tmp_logdir = tempfile.mkdtemp(prefix="ml4fmri_") if logdir is None else None
    logdir = logdir or tmp_logdir
    net = model_cls(next(iter(inputs.values())).shape[-1], n_classes, **settings["model"])

    # log the loss terms too, for models whose loss has several
    metrics = {"classification": Metric(per_set_fn=classification)}
    if hasattr(net, "loss_terms"):
        metrics["loss_terms"] = Metric(per_batch_fn=net.loss_terms)

    trainer = Trainer(
        net, loader("train", shuffle=True), loader("valid"),
        optimizer=torch.optim.Adam(net.parameters(), **settings["optimizer"]),
        loss=net.criterion,
        metrics=metrics,
        epochs=settings["epochs"],
        patience=settings["patience"],
        scheduler_fn=settings["scheduler_fn"],
        selection=selection,
        logdir=logdir,
        ddp_kwargs=getattr(model_cls, "DDP", None),
        save_last=keep_checkpoints,
        verbose=verbose,
        config={
            "model_class": model_cls.__name__,
            "params": params,
            "seed": seed,
            **{k: v for k, v in settings.items() if k != "scheduler_fn"},
        },
        **trainer_kwargs,
    )
    report = trainer.fit()
    result = {
        "history": trainer.history,
        "tests": [],
        "predictions": [],
        "n_params": sum(p.numel() for p in net.parameters()),
    }

    # test each selection's best weights on the test part
    if test:
        test_loader = loader("test")
        for selection_metric, best in report["bests"].items():
            if best["epoch"] is None:  # the valid metric was never finite: no checkpoint to test
                continue # TODO what is this check doing? I feel like valid metrcs always should be finite, as long as at least one epoch ran? can "report = trainer.fit()" not run any epochs somehow and not trow errors?
            values = trainer.predict(test_loader, selection=selection_metric)
            test_scores = trainer.evaluate(values)
            probs = softmax(values["logits"].astype(np.float64), axis=1)
            test_scores.update(confusion_counts(probs.argmax(1), values["label"], n_classes))
            valid_scores = {k: v for k, v in best["row"].items() if k.startswith("valid_")}
            result["tests"].append({
                "selection": selection_metric,
                "epoch": best["epoch"],
                "epochs_run": report["epochs_run"],
                **valid_scores,
                **{f"test_{k}": v for k, v in test_scores.items()},
            })

            # map the test loader's index to sample indices, for the predictions table
            sample_indices = test_loader.dataset.ids[values["index"]]
            rows = prediction_rows(selection_metric, sample_indices, values["label"], probs)
            result["predictions"].append(rows)

    # clean up once all processes are done: checkpoints (unless kept) and the temporary logdir
    trainer.accelerator.wait_for_everyone()
    if trainer.accelerator.is_main_process and not keep_checkpoints:
        shutil.rmtree(os.path.join(trainer.logdir, "checkpoints"), ignore_errors=True)
    if tmp_logdir is not None:
        shutil.rmtree(tmp_logdir, ignore_errors=True)
    result["minutes"] = round((time.time() - started) / 60, 3)
    return result


def _fit_sklearn(
    model_cls, settings, inputs, labels, split, n_classes, selection, test, started
):
    """
    Fit a scikit-learn-style model on train and valid merged, as it has no epochs to select;
    return a history row and test rows. # TODO I guess dataset stuff will get in conflict with this if we implement it. sklearn models also have regression though, so it would be nice to have them both supported. can we make datasets try to work with sklearn models somehow, and maybe allow them to fail ahndle them gracefully if they couldn't read the inputs and labels off the dataset?
    """
    train_indices = np.concatenate([split["train"], split["valid"]])  # train and valid merged
    input_fields = input_names(model_cls)
    model = model_cls(next(iter(inputs.values())).shape[-1], n_classes, **settings["model"])
    model.fit(*[inputs[name][train_indices] for name in input_fields], labels[train_indices])

    # probabilities and scores for some samples, by sample index
    def scores(sample_indices, confusion):
        probs = model.predict_proba(*[inputs[name][sample_indices] for name in input_fields])
        loss = log_loss(labels[sample_indices], probs, labels=list(range(n_classes)))
        metrics = compute_classification_metrics(
            probs, probs.argmax(1), labels[sample_indices], compute_confusion=confusion
        )
        return probs, {"loss": loss, **metrics}

    _, train_scores = scores(train_indices, confusion=False)
    result = {
        "history": [{"epoch": 0, **{f"train_{k}": v for k, v in train_scores.items()}}],
        "tests": [],
        "predictions": [],
        "n_params": model.n_params,
    }
    if test:
        probs, test_scores = scores(split["test"], confusion=True)
        # no epochs: the one fit is reported under every selection
        for selection_metric, _ in selection:
            result["tests"].append({
                "selection": selection_metric, "epoch": 0, "epochs_run": 1,
                **{f"test_{k}": v for k, v in test_scores.items()},
            })
            result["predictions"].append(
                prediction_rows(selection_metric, split["test"], labels[split["test"]], probs)
            )
    result["minutes"] = round((time.time() - started) / 60, 3)
    return result

