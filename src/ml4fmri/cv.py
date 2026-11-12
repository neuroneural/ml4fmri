"""
Cross-validation building blocks shared by cvbench and tuning: stratified splits, flat
params routed to the model, optimizer, scheduler and trainer, and one model fit on one fold.
"""

import inspect
import multiprocessing as mp
import os
import queue
import shutil
import tempfile
import time
import traceback
from functools import partial

import numpy as np
import pandas as pd
import torch
from accelerate.utils import set_seed
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR

from .data import make_loader
from .metrics import Metric, classification, compute_classification_metrics, confusion_counts
from .models import LR, MODELS
from .trainer import Trainer

TRAINER_DEFAULTS = {"epochs": 200, "patience": 30, "batch_size": 64} # TODO what are these defaults, the defaults of cv runs? let's call them CV_TRAINING_DEFAULTS then. besides, it seems to me that I tend to remove constants like this from the code. what is their role, does removing them makes anything simpler?


def make_splits(labels, n_folds=10, val_ratio=0.2, cv_seed=42, val_seed=42, indices=None): # TODO what uses indices and when? wonder if we can remove it
    """
    Split `indices` (default: all samples) into stratified folds, each a dict of dataset positions:
    "test", and "train"/"valid" carved from the rest of the fold.
    """
    labels = np.asarray(labels)
    indices = np.arange(len(labels)) if indices is None else np.asarray(indices)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    inner = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=val_seed)

    splits = []
    for rest, test in folds.split(indices, labels[indices]):
        rest, test = indices[rest], indices[test]
        train, valid = next(inner.split(rest, labels[rest]))
        splits.append({"train": rest[train], "valid": rest[valid], "test": test})
    return splits


# ===== LR schedules, stepped every batch =====

def onecycle(optimizer, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=1e4):
    """Build torch's OneCycleLR, peaking at the optimizer's lr."""
    max_lr = [group["lr"] for group in optimizer.param_groups] # TODO strange way to get max_lr, why is that? it gets the LR written into optimizer? I am thining whethert we dan also add it as an input arg that is set to none by defaulkt. when none, it gets this maxlr from optimizer. oncecycleLR overrides the optimizer LR, right?
    return OneCycleLR(
        optimizer, max_lr, total_steps=total_steps, pct_start=pct_start,
        div_factor=div_factor, final_div_factor=final_div_factor,
    )


def cosine(optimizer, total_steps, warmup=0.0, min_factor=0.0):
    """Build a warmup over a `warmup` fraction of steps, then cosine decay to lr * min_factor."""
    warm = int(warmup * total_steps)
    eta_min = optimizer.param_groups[0]["lr"] * min_factor
    decay = CosineAnnealingLR(optimizer, T_max=max(total_steps - warm, 1), eta_min=eta_min)
    if warm == 0:
        return decay
    ramp = LinearLR(optimizer, start_factor=1e-3, total_iters=warm)
    return SequentialLR(optimizer, [ramp, decay], milestones=[warm])


SCHEDULERS = {"onecycle": onecycle, "cosine": cosine}


def resolve(model_cls, params=None): # TODO this looks like a util function to me, I am missing its full context. where is it used and what for? is it something like a routing functon for the config? where is its output used?
    """
    Route flat params to the trainer, optimizer, scheduler and model, e.g. {"hidden_size": 128,
    "lr": 1e-3, "scheduler": "onecycle", "pct_start": 0.2, "epochs": 100}: # TODO please structure the example dict per line, it's a bit dense as it)
        - trainer: epochs, patience, batch_size (defaults in TRAINER_DEFAULTS)
        - optimizer: Adam's arguments (lr, weight_decay, ...), over the model's OPTIMIZER
        - scheduler: a SCHEDULERS name ("none" for none), plus its function's arguments
        - model: everything else, checked against its __init__
    A prefix sets the place explicitly, e.g. "model.dropout" or "optimizer.lr"; a flat name
    that fits two places raises.
    """
    params = dict(params or {})
    name = params.pop("scheduler", None)
    function = SCHEDULERS[name] if name not in (None, "none") else None

    # list the names each place takes; the model's come from its __init__
    model_args = inspect.signature(model_cls.__init__).parameters
    open_ended = any(p.kind is p.VAR_KEYWORD for p in model_args.values())
    named = {k for k, p in model_args.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    places = {
        "trainer": set(TRAINER_DEFAULTS),
        "optimizer": set(inspect.signature(torch.optim.Adam).parameters) - {"params"},
        "scheduler": set(list(inspect.signature(function).parameters)[2:]) if function else set(),
        "model": named - {"self", "input_size", "output_size"},
    }

    # route each param by its prefix, or to the one place its flat name fits (default: model)
    routed = {place: {} for place in places}
    for key, value in params.items():
        place, _, arg = key.rpartition(".")
        if not place:
            fits = [p for p, names in places.items() if arg in names]
            if len(fits) > 1:
                raise ValueError(f"{arg!r} fits {fits}; prefix it, e.g. '{fits[0]}.{arg}'")
            place = fits[0] if fits else "model"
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
    settings = {key: trainer.get(key, default) for key, default in TRAINER_DEFAULTS.items()}
    settings["optimizer"] = {**getattr(model_cls, "OPTIMIZER", {}), **routed["optimizer"]}
    settings["scheduler"] = {"name": name, **routed["scheduler"]} if function else None
    settings["scheduler_fn"] = partial(function, **routed["scheduler"]) if function else None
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
    selection=(("valid_loss", "min"),), # TODO we changed the trainer, it's also its default behavior when validation is present, right?
    seed=0,
    test=True,
    keep_checkpoints=True,
    verbose=False,
    **trainer_kwargs,
):
    """
    Fit one model on one fold: torch models with the Trainer, LR (scikit-learn) on train and
    valid merged.
        - model: a model name or class;
        - inputs: the model's named inputs for the whole dataset (data.make_inputs);
        - split: dataset positions per part, "train", "valid" and "test".
    Returns a dict:
        - history: the epoch rows;
        - tests: per selection, its best epoch's valid scores and the test scores;
        - predictions: test rows per selection;
        - n_params, minutes.
    """
    model_cls = MODELS[model] if isinstance(model, str) else model
    settings = resolve(model_cls, params)
    labels = np.asarray(labels)
    n_classes = n_classes or int(labels.max()) + 1
    started = time.time()
    set_seed(seed)
    if issubclass(model_cls, LR):
        return _fit_lr(
            model_cls, settings, inputs["fnc"], labels, split, n_classes, selection, test, started
        )

    # loader for a part of this fold (train, valid, test); its ids are dataset positions
    def loader(part, shuffle=False):
        positions = split[part]
        fields = {name: array[positions] for name, array in inputs.items()}
        fields["label"] = labels[positions]
        return make_loader(fields, settings["batch_size"], shuffle, ids=positions)

    # no logdir given: log to a temporary directory, deleted at the end (all processes use rank 0's)
    tmp = tempfile.mkdtemp(prefix="ml4fmri_") if logdir is None else None
    logdir = logdir or tmp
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
        for metric, best in report["bests"].items():
            if best["epoch"] is None:  # the valid metric was never finite: no checkpoint to test
                continue
            values = trainer.predict(test_loader, selection=metric)
            scores = trainer.evaluate(values)
            probs = softmax(values["logits"].astype(np.float64), axis=1)
            scores.update(confusion_counts(probs.argmax(1), values["label"], n_classes))
            valid = {k: v for k, v in best["row"].items() if k.startswith("valid_")}
            result["tests"].append({
                "selection": metric,
                "epoch": best["epoch"],
                "epochs_run": report["epochs_run"],
                **valid,
                **{f"test_{k}": v for k, v in scores.items()},
            })
            # map test-loader positions to dataset positions, for the predictions table
            positions = test_loader.dataset.ids[values["index"]]
            rows = _prediction_rows(metric, positions, values["label"], probs)
            result["predictions"].append(rows)

    # clean up once all processes are done: checkpoints (unless kept) and the temporary logdir
    trainer.accelerator.wait_for_everyone()
    if trainer.accelerator.is_main_process and not keep_checkpoints:
        shutil.rmtree(os.path.join(trainer.logdir, "checkpoints"), ignore_errors=True)
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    result["minutes"] = round((time.time() - started) / 60, 3)
    return result


def _fit_lr(model_cls, settings, fnc, labels, split, n_classes, selection, test, started): 
    """Fit LR (scikit-learn) on train and valid merged; return a history row and test rows.
    # TODO I feel like this can be made part of the LR model module that can be pulled in here automatically? 
    # how can it be designed, by dynamically scanning model modules? 
    # my idea is that we can define functions like that in the model modules, 
    # and then be able to insert it into the pipeline wihtout editing this fule. we'll need to change this piece in fit fold to achive that:
        if issubclass(model_cls, LR):
        return _fit_lr(
            model_cls, settings, inputs["fnc"], labels, split, n_classes, selection, test, started
        )
    """
    fit = np.concatenate([split["train"], split["valid"]])
    lr = model_cls(fnc.shape[-1], n_classes, **settings["model"]).fit(fnc[fit], labels[fit])

    def scores(idx, confusion):
        probs = lr.predict_proba(fnc[idx])
        metrics = compute_classification_metrics(
            probs, probs.argmax(1), labels[idx], compute_confusion=confusion
        )
        return probs, {"loss": log_loss(labels[idx], probs, labels=list(range(n_classes))), **metrics}

    _, train = scores(fit, confusion=False)
    result = {
        "history": [{"epoch": 0, **{f"train_{k}": v for k, v in train.items()}}],
        "tests": [],
        "predictions": [],
        "n_params": int(lr.model.coef_.size),
    }
    if test:
        probs, tested = scores(split["test"], confusion=True)
        # LR has no epochs: its one fit is reported under every selection
        for metric, _ in selection:
            result["tests"].append({
                "selection": metric, "epoch": 0, "epochs_run": 1,
                **{f"test_{k}": v for k, v in tested.items()},
            })
            result["predictions"].append(
                _prediction_rows(metric, split["test"], labels[split["test"]], probs)
            )
    result["minutes"] = round((time.time() - started) / 60, 3)
    return result


def _prediction_rows(selection, positions, targets, probs): # TODO maybe make it part of utils?
    """Tabulate one selection's test predictions: position, y_true, y_pred, p_0..p_{C-1}."""
    rows = pd.DataFrame({
        "selection": selection,
        "position": np.asarray(positions),
        "y_true": np.asarray(targets).astype(int),
        "y_pred": probs.argmax(1),
    })
    for c in range(probs.shape[1]):
        rows[f"p_{c}"] = probs[:, c]
    return rows


# ===== Jobs: here one by one, or in one worker process per GPU =====

def run_jobs(function, jobs, shared, devices=None): # TODO maybe utils?
    """
    Yield (job, function(job, **shared)) for each job: in this process, or, with `devices`,
    in one spawned worker per GPU id (results then come in completion order). `function`
    must be importable, and so must what `shared` holds.
    """
    if not devices:
        for job in jobs:
            yield job, function(job, **shared)
        return
    yield from _run_parallel(function, jobs, shared, devices)


def _run_parallel(function, jobs, shared, devices): # TODO maybe utils?
    """Yield (job, result) as workers, one per GPU, finish them."""
    ctx = mp.get_context("spawn")
    todo, done = ctx.Queue(), ctx.Queue()
    for job in jobs:
        todo.put(job)

    # start one worker per device, each seeing only its own GPU
    workers, visible = [], os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for device in devices:
            todo.put(None)  # one stop signal per worker, queued after all jobs
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
            worker = ctx.Process(target=_worker, args=(function, todo, done, shared))
            worker.start()
            workers.append(worker)
    finally:
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible

    # collect results as workers finish; a dead worker or a failed job stops the run
    try:
        for _ in jobs:
            while True:
                try:
                    job, result, error = done.get(timeout=10)
                    break
                except queue.Empty:
                    if not any(worker.is_alive() for worker in workers):
                        raise RuntimeError("workers exited before finishing their jobs")
            if error is not None:
                raise RuntimeError(f"job {job} failed in its worker:\n{error}")
            yield job, result
    finally:
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()


def _worker(function, todo, done, shared): # TODO maybe utils?
    """Run jobs on the one GPU this process sees, until a stop signal."""
    for job in iter(todo.get, None):
        try:
            done.put((job, function(job, **shared), None))
        except Exception:
            done.put((job, None, traceback.format_exc()))
