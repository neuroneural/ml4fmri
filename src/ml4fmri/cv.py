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
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.nn.functional import cross_entropy
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR

from .data import make_loader
from .metrics import classification, compute_metrics, confusion_counts
from .models import LR, MODELS
from .trainer import Metric, Trainer
from .utils import _seed_everything

TRAINER_DEFAULTS = {"epochs": 200, "patience": 30, "batch_size": 64}
OPTIMIZER_KEYS = ("lr", "weight_decay", "eps", "betas")


def make_splits(labels, n_folds=10, val_ratio=0.2, cv_seed=42, val_seed=42, indices=None):
    """
    Stratified folds over `indices` (default: all samples), each a dict of dataset positions:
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
    """torch's OneCycleLR, peaking at the optimizer's lr."""
    max_lr = [group["lr"] for group in optimizer.param_groups]
    return OneCycleLR(
        optimizer, max_lr, total_steps=total_steps, pct_start=pct_start,
        div_factor=div_factor, final_div_factor=final_div_factor,
    )


def cosine(optimizer, total_steps, warmup=0.0, min_factor=0.0):
    """Linear warmup over a `warmup` fraction of steps, then cosine decay to lr * min_factor."""
    warm = int(warmup * total_steps)
    eta_min = optimizer.param_groups[0]["lr"] * min_factor
    decay = CosineAnnealingLR(optimizer, T_max=max(total_steps - warm, 1), eta_min=eta_min)
    if warm == 0:
        return decay
    ramp = LinearLR(optimizer, start_factor=1e-3, total_iters=warm)
    return SequentialLR(optimizer, [ramp, decay], milestones=[warm])


SCHEDULERS = {"onecycle": onecycle, "cosine": cosine}


def resolve(model_cls, params=None):
    """
    Route flat params, e.g. {"hidden_size": 128, "lr": 1e-3, "scheduler": "onecycle",
    "pct_start": 0.2, "epochs": 100}:
        - trainer: epochs, patience, batch_size (defaults in TRAINER_DEFAULTS)
        - Adam: lr, weight_decay, eps, betas, over the model's OPTIMIZER
        - scheduler: a SCHEDULERS name ("none" for none), plus its function's arguments
        - the model: everything else, checked against its __init__
    """
    params = dict(params or {})
    settings = {key: params.pop(key, default) for key, default in TRAINER_DEFAULTS.items()}
    settings["optimizer"] = {**getattr(model_cls, "OPTIMIZER", {}), **_take(params, OPTIMIZER_KEYS)}

    # pick the scheduler by name, with its arguments from params
    name = params.pop("scheduler", None)
    settings["scheduler"], settings["scheduler_fn"] = None, None
    if name not in (None, "none"):
        function = SCHEDULERS[name]
        kwargs = _take(params, list(inspect.signature(function).parameters)[2:])
        settings["scheduler"] = {"name": name, **kwargs}
        settings["scheduler_fn"] = partial(function, **kwargs)

    # pass the rest to the model, rejecting unknown names
    accepted = inspect.signature(model_cls.__init__).parameters
    open_ended = any(p.kind is p.VAR_KEYWORD for p in accepted.values())
    unknown = sorted(key for key in params if key not in accepted and not open_ended)
    if unknown:
        raise ValueError(f"{model_cls.__name__} takes no params {unknown}")
    settings["model"] = params
    return settings


def _take(params, keys):
    """Pop the present `keys` out of params into a new dict."""
    return {key: params.pop(key) for key in list(keys) if key in params}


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
    Fit one model (name or class) on one fold: torch models with the Trainer, LR
    (scikit-learn) on train and valid merged. `inputs` are the model's named inputs for the
    whole dataset (data.make_inputs), `split` holds dataset positions per "train"/"valid"/"test".

    Returns {"history": epoch rows, "tests": per selection, its best epoch's valid scores and
    test scores, "predictions": test rows per selection, "n_params", "minutes"}.
    """
    model_cls = MODELS[model] if isinstance(model, str) else model
    settings = resolve(model_cls, params)
    labels = np.asarray(labels)
    n_classes = n_classes or int(labels.max()) + 1
    started = time.time()
    _seed_everything(seed)
    if issubclass(model_cls, LR):
        return _fit_lr(
            model_cls, settings, inputs["fnc"], labels, split, n_classes, selection, test, started
        )

    # loader for a part of this fold (train, valid, test); batches carry dataset positions
    def loader(part, shuffle=False):
        idx = split[part]
        fields = {name: x[idx] for name, x in inputs.items()} | {"label": labels[idx], "index": idx}
        return make_loader(fields, settings["batch_size"], shuffle)

    # no logdir given: log to a temporary directory, deleted at the end (all processes use rank 0's)
    tmp = tempfile.mkdtemp(prefix="ml4fmri_") if logdir is None else None
    logdir = logdir or tmp
    net = model_cls(next(iter(inputs.values())).shape[-1], n_classes, **settings["model"])
    criterion = getattr(net, "criterion", None)
    trainer = Trainer(
        net, loader("train", shuffle=True), loader("valid"),
        optimizer=torch.optim.Adam(net.parameters(), **settings["optimizer"]),
        loss=Metric(criterion) if criterion else Metric(cross_entropy, ["logits", "label"]),
        metrics={"classification": Metric(classification, mode="gather")},
        epochs=settings["epochs"],
        patience=settings["patience"],
        scheduler_fn=settings["scheduler_fn"],
        selection=selection,
        logdir=logdir,
        ddp_kwargs=getattr(model_cls, "DDP", None),
        save_last=keep_checkpoints,
        verbose=verbose,
        config={
            "model": model_cls.__name__,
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
            scores = trainer.evaluate(test_loader, selection=metric)
            out = trainer.predict(test_loader, selection=metric, keep=["logits", "label"])
            probs = softmax(out["logits"].astype(np.float64), axis=1)
            scores.update(confusion_counts(probs.argmax(1), out["label"], n_classes))
            valid = {k: v for k, v in best["row"].items() if k.startswith("valid_")}
            result["tests"].append({
                "selection": metric,
                "epoch": best["epoch"],
                "epochs_run": report["epochs_run"],
                **valid,
                **{f"test_{k}": v for k, v in scores.items()},
            })
            rows = _prediction_rows(metric, out["index"], out["label"], probs)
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
    """scikit-learn LR on train and valid merged; one history row, test rows per selection."""
    fit = np.concatenate([split["train"], split["valid"]])
    lr = model_cls(fnc.shape[-1], n_classes, **settings["model"]).fit(fnc[fit], labels[fit])

    def scores(idx, confusion):
        probs = lr.predict_proba(fnc[idx])
        metrics = compute_metrics(probs, probs.argmax(1), labels[idx], compute_confusion=confusion)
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


def _prediction_rows(selection, index, targets, probs):
    """Test predictions of one selection: index, y_true, y_pred, p_0..p_{C-1}."""
    rows = pd.DataFrame({
        "selection": selection,
        "index": np.asarray(index),
        "y_true": np.asarray(targets).astype(int),
        "y_pred": probs.argmax(1),
    })
    for c in range(probs.shape[1]):
        rows[f"p_{c}"] = probs[:, c]
    return rows


# ===== Jobs: here one by one, or in one worker process per GPU =====

def run_jobs(function, jobs, shared, devices=None):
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


def _run_parallel(function, jobs, shared, devices):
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


def _worker(function, todo, done, shared):
    """Run jobs on the one GPU this process sees, until a stop signal."""
    for job in iter(todo.get, None):
        try:
            done.put((job, function(job, **shared), None))
        except Exception:
            done.put((job, None, traceback.format_exc()))
