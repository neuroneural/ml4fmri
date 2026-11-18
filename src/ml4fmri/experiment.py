"""
Experiment trains and tests one model on each split of a dataset (CV folds, or runs of its
own), set up by a config (config.yaml). Its LR schedules come from schedulers.py.
Overview with a diagram: docs/experiment.md in the repository.
"""

import copy
import importlib
import inspect
import json
import os
import shutil
import tempfile
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf

from .metrics import METRICS
from .models import MODELS
from .schedulers import SCHEDULERS
from .trainer import Trainer
from .utils import pick, run_jobs

# package defaults that an experiment config is merged over; a key they lack raises (a
# typo), except in the sections of free-form arguments
DEFAULTS = OmegaConf.load(os.path.join(os.path.dirname(__file__), "config.yaml"))
OmegaConf.set_struct(DEFAULTS, True)
for section in ("data.params", "model.params", "loss.params", "optimizer.params",
                "scheduler.params", "experiment.trainer", "run"):
    OmegaConf.set_struct(OmegaConf.select(DEFAULTS, section), False)


class Experiment:
    """
    A command center for one model's runs on the splits of a dataset, set up by a config whose
    sections config.yaml describes: data, model, loss, optimizer, scheduler, experiment.
    It needs a dataset and a model, either in input args or in the config;
    the other inputs are optional: they can be derived from model or dataset,
    or from the config's defaults (see __init__).

    Its tools come in three layers.
        - Setup:
            - __init__ builds what every run uses from the config and inputs.
            - replace(overrides, **inputs) returns a copy of the experiment with other
              settings or inputs, e.g. for a tuning trial, or on a dataset with other splits.
        - One run, on the split dataset.splits[split_idx]:
            - fit(split_idx) trains, then tests the run, and returns the test results
              with the training history.
            - train(split_idx, logdir) trains a fresh model on the train part, keeps
              each selection's best weights (picked on valid) and returns the Trainer.
            - test(split_idx, trainer) scores those best weights on the test* parts and
              writes tests.csv and predictions.csv; without a trainer, it reloads them
              from logdir.
        - Multiple runs:
            - run(devices) fits each split in experiment.target_splits: in this process
              (devices=None), or in parallel, one worker per GPU id in devices, e.g. [0, 1].
    A single train/test experiment is one run: its dataset holds one split.

    With experiment.logdir, each run logs to its split_NN folder: the Trainer's
    files, plus tests.csv and predictions.csv.

    Curricula: the scheduler changes the learning rate every batch, and the Trainer
    passes each epoch to a loss or model that has set_epoch(epoch), e.g. to change loss
    weights.
    """

    def __init__(
        self, config, dataset=None, model=None, loss=None, optimizer=None, scheduler=None,
        metrics=None,
    ):
        """
        Set up the experiment from the config and inputs, over the defaults in config.yaml.
            - config: a YAML path, a dict or an OmegaConf object.

        Required, in code or in the config:
            - dataset: an object (e.g. data.ArrayDataset) with splits, a list of {part: spec}
              with parts train, valid and test*, and loader_for(spec, batch_size, shuffle,
              fields), which builds the DataLoader for one part; its metrics, if any, score
              every model. Or data.name, a class built with data.params. # TODO what if we remove the option for config models and allow only our datset class here ?
            - model: a model class, e.g. one defined in your script; or model.name in the config.

        Optional, in code or in the config; otherwise the config's defaults and the required
        inputs decide them:
            - loss: a function of outputs and batch fields, e.g. loss(logits, label).
              Default: loss.name, ELSE each run's model.criterion.
            - optimizer: an optimizer class. Default: optimizer.name (AdamW), over the
              model's paper settings.
            - scheduler: a function (optimizer, total_steps, **params) that returns an LR
              scheduler, stepped every batch. Default: scheduler.name.
            - metrics: {name: Metric}, added to the experiment.metrics names. The dataset's
              and the model's metrics join them; a name used twice raises an error, or only
              a warning when both metrics use the same functions.
        """
        if isinstance(config, (str, os.PathLike)):
            config = OmegaConf.load(config)
        self.config = config = OmegaConf.merge(DEFAULTS, config)

        # the config and inputs as given, which replace() sets up again with its changes
        self.given_config = copy.deepcopy(config)
        self.given_inputs = {"dataset": dataset, "model": model, "loss": loss,
                             "optimizer": optimizer, "scheduler": scheduler, "metrics": metrics}

        # the dataset: passed in, or its class found by name and built with data.params
        dataset_cls, config.data.name = _resolve(
            name=config.data.name, 
            registry={}, 
            kind="dataset", 
            passed=None if dataset is None else type(dataset)
        ) # TODO I realized my issue with the _pick function and this function -- they are fairly dense on presentation, I am trying to understand what their inputs resolve and how by jumping here and there and I get lost reading a fairly general description of _resolve. either _resolve needs a better docstring with a shart bulletpoint breakdown of inputs that explain the behavior better, or maybe you can add wrappers around _resolve for speficic users/kinds
        if dataset_cls is None:
            raise ValueError("pass a dataset, or name its class in data.name")
        if dataset is None:
            params = OmegaConf.to_container(config.data.params)
            config.data.params = _with_defaults(dataset_cls, params, "dataset")
            dataset = dataset_cls(**config.data.params)

        # what every run reads from it: its splits, and a loader for each part
        if not (hasattr(dataset, "splits") and hasattr(dataset, "loader_for")):
            raise TypeError(f"the dataset ({dataset_cls.__name__}) needs splits, a list of "
                            "{part: spec}, and loader_for(spec, batch_size, shuffle, fields)")
        self.dataset = dataset

        # the model class: passed in, or found by name; its params over their defaults
        self.model_cls, config.model.name = _resolve(
            config.model.name, MODELS, "model", passed=model
        )
        if self.model_cls is None:
            raise ValueError("pass a model class, or name it in model.name")
        params = OmegaConf.to_container(config.model.params)
        config.model.params = _with_defaults(self.model_cls, params, "model")

        # its loss: passed in, found by name, or None for each run's model.criterion
        self.loss_fn, config.loss.name = _resolve(config.loss.name, {}, "loss", passed=loss)
        if self.loss_fn is not None:
            params = OmegaConf.to_container(config.loss.params)
            config.loss.params = _with_defaults(self.loss_fn, params, "loss")

        # its optimizer (with Adam or AdamW, over the model's paper settings)
        self.optimizer_cls, config.optimizer.name = _resolve(
            config.optimizer.name, vars(torch.optim), "optimizer", passed=optimizer
        )
        if self.optimizer_cls is None:
            raise ValueError("pass an optimizer class, or name it in optimizer.name")
        if self.optimizer_cls in (torch.optim.Adam, torch.optim.AdamW):
            model_settings = getattr(self.model_cls, "OPTIMIZER", {})
            config.optimizer.params = OmegaConf.merge(model_settings, config.optimizer.params)

        # its LR schedule, if any
        self.schedule, config.scheduler.name = _resolve(
            config.scheduler.name, SCHEDULERS, "scheduler", passed=scheduler
        )
        if self.schedule is not None:
            params = OmegaConf.to_container(config.scheduler.params)
            config.scheduler.params = _with_defaults(self.schedule, params, "scheduler")

        # what to score: the metrics experiment.metrics names, plus those passed in (which
        # the config records by name), then the dataset's; each run adds its model's
        metrics = dict(metrics or {})
        names = list(config.experiment.metrics)
        config.experiment.metrics = names + [name for name in metrics if name not in names]
        named = {
            name.rpartition(".")[2]: metrics.get(name) or _resolve(name, METRICS, "metric")[0]
            for name in config.experiment.metrics
        }
        dataset_metrics = getattr(dataset, "metrics", None) or {}
        self.metrics = _merge_metrics(named, dataset_metrics, "the dataset")

    def replace(self, overrides=None, **inputs):
        """
        Return a copy of the experiment with some settings or inputs changed, set up like a new
        Experiment, so a newly named part gets its own default params.
            - overrides: changes shaped like the config, e.g.
              {"optimizer": {"params": {"lr": 1e-3}}}.
            - inputs: objects to use instead, named as in __init__, e.g. dataset= with other
              splits for nested cross-validation.
        Naming an input in overrides replaces the object passed for it in code. The copy keeps
        the dataset, unless it gets a new one or its data.name or data.params change.
        """
        changes = OmegaConf.create(overrides or {})
        absent = object()

        def changed(key):
            return OmegaConf.select(changes, key, default=absent) is not absent

        # a name in the overrides replaces the object passed in code for that input
        given = dict(self.given_inputs)
        for name in ("model", "loss", "optimizer", "scheduler"):
            if changed(f"{name}.name"):
                given[name] = None
        given.update(inputs)

        # the dataset: a new one, built again by name when its section changes, or this one
        kept = {}
        if "dataset" not in inputs:
            if changed("data.name") or changed("data.params"):
                if given["dataset"] is not None and not changed("data.name"):
                    raise ValueError("data.params can't change a dataset passed in code; "
                                     "pass the new one: replace(dataset=...)")
                given["dataset"] = None
            else:
                given["dataset"], kept = self.dataset, {"data": self.config.data}

        experiment = Experiment(OmegaConf.merge(self.given_config, kept, changes), **given)
        if kept:  # a dataset built by name stays rebuildable by name in the copy
            experiment.given_inputs["dataset"] = self.given_inputs["dataset"]
        return experiment

    def train(self, split_idx, logdir=None):
        """
        Train a fresh model on the split's train part, track its best epochs on the valid
        part, and return the Trainer for test().
            - logdir: the Trainer's run folder. Default: the run's folder under
              experiment.logdir, else the Trainer's default (logs/<timestamp>).
        """
        trainer = self._trainer(split_idx, logdir or self._split_logdir(split_idx))
        trainer.fit()
        return trainer

    def test(self, split_idx, trainer=None):
        """
        Test each selection's best weights on the split's test parts (those named test*),
        and write tests.csv and predictions.csv to the Trainer's run folder.
            - trainer: the run's Trainer, from train(). Without it, test() rebuilds one
              from the run's folder under experiment.logdir, which reloads the best weights.
        Returns a dict:
            - tests: a row per selection with its best epoch, its valid scores and each test
              part's scores, prefixed by the part's name, e.g. test_auc.
            - predictions: a table with a row per selection, part and sample: selection,
              part and sample_index, then a column per entry of the values that
              experiment.predictions lists (e.g. logits_0); empty when it lists none.
        """
        # the run's best epochs: the trainer's, or from the summary its fit() wrote
        if trainer is not None:
            bests, epochs_run = trainer.bests, len(trainer.history) # TODO should we maybe add a check that this trainer is for split_idx? may catch some leackage, but may also make things rigid unnecessarily
        else:
            logdir = self._split_logdir(split_idx)
            if logdir is None:
                raise ValueError("test() without a trainer reads the run from "
                                 "experiment.logdir; set it")
            trainer = self._trainer(split_idx, logdir)
            with open(os.path.join(logdir, "summary.json")) as handle:
                summary = json.load(handle)
            bests, epochs_run = summary["bests"], summary["epochs_run"]

        # one loader per test part, shared by the selections
        split, batch_size = self.dataset.splits[split_idx], self.config.experiment.batch_size
        loaders = {
            part: self._loader_for(split[part], batch_size)
            for part in split if part.startswith("test")
        }

        # test each selection's best weights on each part; no best epoch when the valid
        # metric was NaN in every epoch (e.g. a diverged loss), so nothing to test # TODO what happens when no best epoch? does it print some error/warning? or just skip it silently? 
        names = self.config.experiment.predictions  # values to tabulate; None: all # TODO experiment.predictions sounds vague even with the comment. can it be renamed to something like experiment.requested_predictions? and also, "values to tabulate" where exactly? could help understand it too
        tabulate = names is None or len(names) > 0
        tests, tables = [], []
        for selection_metric, best in bests.items():
            if best["epoch"] is None:
                continue
            row = {
                "selection": selection_metric, "epoch": best["epoch"], "epochs_run": epochs_run
            }
            row.update({k: v for k, v in best["row"].items() if k.startswith("valid_")})
            for part, loader in loaders.items():
                values = trainer.predict(loader, selection=selection_metric)
                row.update({f"{part}_{k}": v for k, v in trainer.evaluate(values).items()})

                # tabulate the predictions, by sample index (the loader's ids, if any)
                if tabulate:
                    ids = getattr(loader.dataset, "ids", None)  # else positions in the part
                    sample_indices = values["index"] if ids is None else ids[values["index"]]
                    tables.append(_predictions_table(
                        values, names, selection_metric, part, sample_indices
                    ))
            tests.append(row)
        predictions = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

        # write the tables from one process
        if trainer.accelerator.is_main_process:
            pd.DataFrame(tests).to_csv(os.path.join(trainer.logdir, "tests.csv"), index=False)
            if tabulate:
                predictions.to_csv(os.path.join(trainer.logdir, "predictions.csv"), index=False)
        return {"tests": tests, "predictions": predictions}

    def fit(self, split_idx):
        """
        Train, then test on one split, and return test()'s results plus history (a row
        per epoch), n_params and minutes. Without experiment.logdir, the run uses a
        temporary folder, which is deleted at the end.
        """
        started = time.time()
        settings = self.config.experiment

        # train, then test, in the run's folder or a temporary one
        tmp_logdir = None if settings.logdir else tempfile.mkdtemp(prefix="ml4fmri_")
        trainer = self.train(split_idx, logdir=tmp_logdir)
        result = {
            "history": trainer.history,
            **self.test(split_idx, trainer),
            "n_params": sum(p.numel() for p in trainer.model.parameters()),
        }

        # clean up once all processes are done: checkpoints (unless kept), the temporary folder
        trainer.accelerator.wait_for_everyone()
        if trainer.accelerator.is_main_process and not settings.keep_checkpoints:
            shutil.rmtree(os.path.join(trainer.logdir, "checkpoints"), ignore_errors=True)
        if tmp_logdir is not None:
            shutil.rmtree(tmp_logdir, ignore_errors=True)
        result["minutes"] = round((time.time() - started) / 60, 3)
        return result

    def run(self, devices=None):
        """
        Fit the splits in experiment.target_splits (default: all), and yield (split_idx,
        result) pairs as the runs finish: in this process (devices=None), or one worker per
        GPU id in devices.
        """
        target_splits = self.config.experiment.target_splits  # split indices; None: all
        if target_splits is None:
            target_splits = range(len(self.dataset.splits))
        return run_jobs(_run_split, list(target_splits), {"experiment": self}, devices)


    # ================== Helper functions =====================

    
    def _trainer(self, split_idx, logdir):
        """Build a run's Trainer, with a fresh model seeded with seed + split_idx."""
        if not hasattr(self.model_cls, "forward"):
            raise TypeError(f"{self.model_cls.__name__} is scikit-learn-style; Experiment "
                            "trains torch models, and sklearn_fit.fit_sklearn fits it")
        config = OmegaConf.to_container(self.config, resolve=True)  # plain dicts and lists
        settings = config["experiment"]
        seed = settings["seed"] + split_idx
        set_seed(seed)
        model = self.model_cls(**config["model"]["params"])

        # its loss: the passed or named one (a class: an object per run), else the
        # model's criterion; the model's metrics join the experiment's
        loss_params = config["loss"]["params"]
        if inspect.isclass(self.loss_fn):
            loss = self.loss_fn(**loss_params)
        elif self.loss_fn is not None:
            loss = partial(self.loss_fn, **loss_params)
        else:
            loss = model.criterion
        model_metrics = getattr(model, "metrics", None) or {}
        metrics = _merge_metrics(self.metrics, model_metrics, f"model {self.model_cls.__name__}")

        scheduler_params = config["scheduler"]["params"]
        scheduler_fn = partial(self.schedule, **scheduler_params) if self.schedule else None
        split, batch_size = self.dataset.splits[split_idx], settings["batch_size"]
        return Trainer(
            model,
            self._loader_for(split["train"], batch_size, shuffle=True),
            self._loader_for(split["valid"], batch_size),
            optimizer=self.optimizer_cls(model.parameters(), **config["optimizer"]["params"]),
            loss=loss,
            metrics=metrics,
            epochs=settings["epochs"],
            patience=settings["patience"],
            scheduler_fn=scheduler_fn,
            selection=settings["selection"],
            logdir=logdir,
            ddp_kwargs=getattr(model, "DDP", None),
            save_last=settings["keep_checkpoints"],
            verbose=settings["verbose"],
            config={**config, "runtime": {"split_idx": split_idx, "seed": seed}},
            **settings["trainer"],
        )

    def _loader_for(self, samples, batch_size, shuffle=False): # TODO I see this used around the code, but the thing looks simple, we would benefit from showing that its dataset managing the loaders. can it be merged in place gracefully, is there anything need to be done with fields?
        """
        Build a loader for one part of a split (sample indices, or the dataset's own spec),
        with the fields the data section lists.
        """
        fields = [*self.config.data.inputs, *self.config.data.targets]
        return self.dataset.loader_for(samples, batch_size, shuffle, fields=fields)

    def _split_logdir(self, split_idx):
        """Return the run's folder under experiment.logdir (split_NN), or None without one."""
        logdir = self.config.experiment.logdir
        return os.path.join(logdir, f"split_{split_idx:02d}") if logdir else None


def _predictions_table(values, names, selection_metric, part, sample_indices):
    """
    Tabulate one test's predicted values, a row per sample: selection, part, sample_index,
    then the values `names` lists (None: all but index), a column per value or per entry
    of a value with several (e.g. logits_0, logits_1). # TODO maybe similarly to _resolve, this functiuon may work better if its docstring told a bit more about what the inputs can be with examples in a bullet point list?
    """
    if names is not None:
        values = dict(zip(names, pick(values, names, needed_by="experiment.predictions")))
    columns = {"selection": selection_metric, "part": part,
               "sample_index": np.asarray(sample_indices)}
    for name, value in values.items():
        if name == "index":
            continue
        value = np.asarray(value).reshape(len(value), -1)
        if value.shape[1] == 1:
            columns[name] = value[:, 0]
        else:
            columns.update({f"{name}_{i}": value[:, i] for i in range(value.shape[1])})
    return pd.DataFrame(columns)


def _resolve(name, registry, kind, passed=None):
    """
    Return one input of the experiment and the name the config records for it:
        - passed in code (a class or function): it wins, named by its dotted path;
        - else name: a registry key, or a dotted path (module.name) to import;
        - else None, when nothing names it.
    It finds the dataset class, model, loss, optimizer, scheduler and metrics.
    """
    if passed is not None:
        if not hasattr(passed, "__qualname__"):  # e.g. MyNet(): each run builds its own
            raise TypeError(f"{kind}= takes a class or function, not an object "
                            f"({type(passed).__name__}); set its arguments in {kind}.params")
        return passed, f"{passed.__module__}.{passed.__qualname__}"
    if name is None:
        return None, None
    if name in registry:
        return registry[name], name
    module, _, attribute = str(name).rpartition(".")
    if not module:
        raise KeyError(f"no {kind} named {name!r}; use one of {sorted(registry)} or a dotted path")
    return getattr(importlib.import_module(module), attribute), name


def _with_defaults(function, params, kind): # TODO maybe move to utils?
    """
    Return params over the function's simple defaults (numbers, strings, booleans, None), so a
    config shows what gets built. A name the function doesn't take raises, unless it takes
    any (**kwargs).
    """
    parameters = inspect.signature(function).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    unknown = sorted(set(params) - set(parameters))
    if unknown and not takes_any:
        raise ValueError(f"{kind} {function.__name__} takes no params {unknown}")
    simple = (bool, int, float, str, type(None))
    defaults = {
        name: parameter.default for name, parameter in parameters.items()
        if parameter.default is not parameter.empty and isinstance(parameter.default, simple)
    }
    return {**defaults, **params}


def _merge_metrics(metrics, more, source):
    """
    Return the metrics plus those `source` adds (the dataset's or a model's). A name used
    twice raises an error, or only warns when both metrics use the same functions.
    """
    merged = dict(metrics)
    for name, metric in more.items():
        taken = merged.get(name)
        if taken is None:
            merged[name] = metric
        elif (taken.per_batch_fn, taken.per_set_fn) == (metric.per_batch_fn, metric.per_set_fn):
            warnings.warn(f"{source} defines the metric {name!r} again, with the same "
                          "functions; it is scored once")
        else:
            raise ValueError(f"{source} defines a metric {name!r} that is already defined "
                             "differently; rename one of them")
    return merged


def _run_split(split_idx, experiment):
    """Fit one split of an experiment; module-level so worker processes can run it."""
    return experiment.fit(split_idx)
