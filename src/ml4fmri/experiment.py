"""
Experiment trains and tests one model on each split of a dataset (CV folds, or runs of its
own), set up by a config (config.yaml). Its LR schedules come from schedulers.py.
Overview with a diagram: docs/experiment.md in the repository.
"""

import copy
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

from .losses import LOSSES
from .metrics import METRICS, merge_metrics
from .models import MODELS, input_names
from .schedulers import SCHEDULERS
from .sklearn_fit import fit_sklearn
from .trainer import Trainer
from .utils import pick, resolve, run_jobs, with_defaults

# package defaults that an experiment config is merged over; a key they lack raises (a
# typo), except in the sections of free-form arguments
DEFAULTS = OmegaConf.load(os.path.join(os.path.dirname(__file__), "config.yaml"))
OmegaConf.set_struct(DEFAULTS, True)
for section in ("model.params", "loss.params", "optimizer.params", "scheduler.params",
                "experiment.trainer", "run"):
    OmegaConf.set_struct(OmegaConf.select(DEFAULTS, section), False)


class Experiment:
    """
    A command center for one model's runs on the splits of a dataset, set up by a config whose
    sections config.yaml describes: data, model, loss, optimizer, scheduler, experiment.
    It needs a dataset, passed in code, and a model, passed in code or named in the config;
    the other inputs are optional: they can be derived from model or dataset,
    or from the config's defaults (see __init__).

    Its tools come in three layers.
        - Setup:
            - __init__ builds what every run uses from the config and inputs.
            - replace(overrides, **inputs) returns a copy of the experiment with other
              settings or inputs, e.g. for a tuning trial, or on a dataset with other splits.
        - One run, on the split dataset.splits[split_idx]:
            - fit(split_idx) trains, then tests the run, and returns the test results
              with the training history; a scikit-learn-style model (no forward) gets
              one fit on train instead, scored on every part (sklearn_fit.py).
            - train(split_idx, logdir) trains a fresh model on the train part, keeps
              each selection's best weights (picked on valid) and returns the Trainer.
            - test(split_idx, trainer) scores those best weights on the test* parts and
              writes tests.csv and predictions.csv; without a trainer, it reloads them
              from logdir.
        - Multiple runs:
            - run(devices) fits each split in experiment.target_splits and returns
              {split_idx: result}: in this process (devices=None), or in parallel, one
              worker per GPU id in devices, e.g. [0, 1].
    A single train/test experiment is one run: its dataset holds one split.

    With experiment.logdir, each run logs to its split_NN folder: the Trainer's
    files, plus tests.csv and predictions.csv.

    Curricula: the scheduler changes the learning rate every batch, and the Trainer
    passes each epoch to a loss or model that has set_epoch(epoch), e.g. to change loss
    weights.
    """

    def __init__(
        self, config, dataset, model=None, loss=None, optimizer=None, scheduler=None,
        metrics=None,
    ):
        """
        Set up the experiment from the config and inputs, over the defaults in config.yaml.
            - config: a YAML path, a dict or an OmegaConf object.
            - dataset: any object with splits, a list of {part: spec} with parts train, valid
              and test*, and loader_for(spec, batch_size, shuffle, fields), which builds the
              DataLoader for one part, e.g. a data.ArrayDataset or a data.Dataset subclass;
              its metrics, if any, score every model. The config records its class.

        Required, in code or in the config:
            - model: a model class, e.g. one defined in your script; or model.name in the config.

        Optional, in code or in the config; otherwise the config's defaults and the required
        inputs decide them:
            - loss: a function of outputs and batch fields, e.g. loss(logits, label).
              Default: loss.name (a LOSSES name, see losses.py, or a dotted path),
              ELSE each run's model.criterion.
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

        # the dataset: its splits, and a loader for each part
        if not (hasattr(dataset, "splits") and hasattr(dataset, "loader_for")):
            raise TypeError(f"the dataset ({type(dataset).__name__}) needs splits, a list of "
                            "{part: spec}, and loader_for(spec, batch_size, shuffle, fields)")
        self.dataset = dataset
        config.data.name = f"{type(dataset).__module__}.{type(dataset).__qualname__}"

        # the model class: passed in, or found by name; its params over their defaults
        self.model_cls, config.model.name = resolve(
            name=config.model.name, registry=MODELS, kind="model", passed=model
        )
        if self.model_cls is None:
            raise ValueError("pass a model class, or name it in model.name")
        params = OmegaConf.to_container(config.model.params)
        config.model.params = with_defaults(self.model_cls, params, "model")

        # batch fields to load: inputs, then targets
        if config.data.inputs is None:
            config.data.inputs = input_names(self.model_cls)
        self.fields = [*config.data.inputs, *config.data.targets]

        # its loss: passed in, found by name, or None for each run's model.criterion
        self.loss_fn, config.loss.name = resolve(
            name=config.loss.name, registry=LOSSES, kind="loss", passed=loss
        )
        if self.loss_fn is not None:
            params = OmegaConf.to_container(config.loss.params)
            config.loss.params = with_defaults(self.loss_fn, params, "loss")
        elif not hasattr(self.model_cls, "criterion"):
            raise TypeError(f"{self.model_cls.__name__} has no criterion: pass a loss, "
                            "or name one in loss.name")

        # its optimizer (with Adam or AdamW, over the model's OPTIMIZER settings)
        self.optimizer_cls, config.optimizer.name = resolve(
            name=config.optimizer.name, registry=vars(torch.optim), kind="optimizer",
            passed=optimizer,
        )
        if self.optimizer_cls is None:
            raise ValueError("pass an optimizer class, or name it in optimizer.name")
        if self.optimizer_cls in (torch.optim.Adam, torch.optim.AdamW):
            model_settings = getattr(self.model_cls, "OPTIMIZER", {})
            config.optimizer.params = OmegaConf.merge(model_settings, config.optimizer.params)

        # its LR schedule, if any
        self.schedule, config.scheduler.name = resolve(
            name=config.scheduler.name, registry=SCHEDULERS, kind="scheduler", passed=scheduler
        )
        if self.schedule is not None:
            params = OmegaConf.to_container(config.scheduler.params)
            if self.schedule is SCHEDULERS["cosine"]:  # over the model's own settings
                params = {**getattr(self.model_cls, "SCHEDULER", {}), **params}
            config.scheduler.params = with_defaults(self.schedule, params, "scheduler")

        # what to score: the metrics experiment.metrics names, plus those passed in (which
        # the config records by name), then the dataset's; each run adds its model's
        metrics = dict(metrics or {})
        names = list(config.experiment.metrics)
        config.experiment.metrics = names + [name for name in metrics if name not in names]
        named = {}
        for name in config.experiment.metrics:
            metric = metrics.get(name) or resolve(name=name, registry=METRICS, kind="metric")[0]
            named[name.rpartition(".")[2]] = metric
        dataset_metrics = getattr(dataset, "metrics", None) or {}
        self.metrics = merge_metrics(named, dataset_metrics, "the dataset")

    def replace(self, overrides=None, **inputs):
        """
        Return a copy of the experiment with some settings or inputs changed, set up like a new
        Experiment, so a newly named part gets its own default params.
            - overrides: changes shaped like the config, e.g.
              {"optimizer": {"params": {"lr": 1e-3}}}.
            - inputs: objects to use instead, named as in __init__, e.g. dataset= with other
              splits for nested cross-validation.
        Naming an input in overrides replaces the object passed for it in code.
        """
        changes = OmegaConf.create(overrides or {})
        absent = object()

        # a name in the overrides replaces the object passed in code for that input
        given = dict(self.given_inputs)
        for name in ("model", "loss", "optimizer", "scheduler"):
            if OmegaConf.select(changes, f"{name}.name", default=absent) is not absent:
                given[name] = None
        given.update(inputs)
        return Experiment(OmegaConf.merge(self.given_config, changes), **given)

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
              part and sample_id, then a column per entry of the values that
              experiment.predictions_csv lists (e.g. logits_0); empty when it lists none.
        """
        # the run's best epochs: the trainer's, if it ran this split, or from its summary
        if trainer is not None:
            ran = trainer.config.get("runtime", {}).get("split_idx")  # None: not recorded
            if ran is not None and ran != split_idx:
                raise ValueError(f"this trainer ran split {ran}, not split {split_idx}")
            bests, epochs_run = trainer.bests, len(trainer.history)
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
            part: self.dataset.loader_for(split[part], batch_size, fields=self.fields)
            for part in split if part.startswith("test")
        }

        # test each selection's best weights on each part; no best epoch when the valid
        # metric was NaN in every epoch (e.g. a diverged loss): a warning, no test
        names = self.config.experiment.predictions_csv  # values per test sample; None: all
        tabulate = names is None or len(names) > 0
        tests, tables = [], []
        for selection_metric, best in bests.items():
            if best["epoch"] is None:
                warnings.warn(f"split {split_idx}: {selection_metric} was never finite, so it "
                              "has no best epoch to test")
                continue
            row = {
                "selection": selection_metric, "epoch": best["epoch"], "epochs_run": epochs_run
            }
            row.update({k: v for k, v in best["row"].items() if k.startswith("valid_")})
            for part, loader in loaders.items():
                values = trainer.predict(loader, selection=selection_metric)
                row.update({f"{part}_{k}": v for k, v in trainer.evaluate(values).items()})

                # tabulate the predictions, by sample id (the loader's ids, if any)
                if tabulate:
                    ids = getattr(loader.dataset, "ids", None)  # else positions in the part
                    sample_ids = values["index"] if ids is None else ids[values["index"]]
                    tables.append(_predictions_table(
                        values, names, selection_metric, part, sample_ids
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
        temporary folder, which is deleted at the end. Models without forward go to
        sklearn_fit.fit_sklearn, which returns the same.
        """
        if not hasattr(self.model_cls, "forward"):  # scikit-learn-style: no Trainer
            return fit_sklearn(self, split_idx)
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
        Fit the splits in experiment.target_splits (default: all) and return {split_idx:
        result}: in this process (devices=None), or one worker per GPU id in devices.
        """
        target_splits = self.config.experiment.target_splits  # split indices; None: all
        if target_splits is None:
            target_splits = range(len(self.dataset.splits))
        return dict(run_jobs(_run_split, list(target_splits), {"experiment": self}, devices))


    # ================== Helper functions =====================

    
    def _trainer(self, split_idx, logdir):
        """Build a run's Trainer, with a fresh model seeded with seed + split_idx."""
        if not hasattr(self.model_cls, "forward"):
            raise TypeError(f"{self.model_cls.__name__} is scikit-learn-style: fit() fits "
                            "it, but train() and test() run torch models only")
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
        metrics = merge_metrics(self.metrics, model_metrics, f"model {self.model_cls.__name__}")

        scheduler_params = config["scheduler"]["params"]
        scheduler_fn = partial(self.schedule, **scheduler_params) if self.schedule else None
        split, batch_size = self.dataset.splits[split_idx], settings["batch_size"]
        return Trainer(
            model,
            self.dataset.loader_for(split["train"], batch_size, True, fields=self.fields),
            self.dataset.loader_for(split["valid"], batch_size, fields=self.fields),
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

    def _split_logdir(self, split_idx):
        """Return the run's folder under experiment.logdir (split_NN), or None without one."""
        logdir = self.config.experiment.logdir
        return os.path.join(logdir, f"split_{split_idx:02d}") if logdir else None


def _predictions_table(values, names, selection_metric, part, sample_ids):
    """
    Tabulate one test's predicted values for predictions.csv, a row per sample.
        - values: what predict() returns, {name: array} with a row per sample, e.g.
          {"logits": [n, 2], "label": [n], "index": [n]}.
        - names: the values to keep, from experiment.predictions_csv, e.g. ["logits",
          "label"]; None keeps all but index.
        - selection_metric, part: the labels of every row, e.g. "valid_loss" and "test".
        - sample_ids: each row's sample, e.g. the loader's ids at values["index"].
    The columns: selection, part and sample_id, then one per value, or one per entry of a
    value with several, e.g. logits_0 and logits_1.
    """
    if names is not None:
        values = dict(zip(names, pick(values, names, needed_by="experiment.predictions_csv")))
    columns = {"selection": selection_metric, "part": part,
               "sample_id": np.asarray(sample_ids)}
    for name, value in values.items():
        if name == "index":
            continue
        value = np.asarray(value).reshape(len(value), -1)
        if value.shape[1] == 1:
            columns[name] = value[:, 0]
        else:
            columns.update({f"{name}_{i}": value[:, i] for i in range(value.shape[1])})
    return pd.DataFrame(columns)


def _run_split(split_idx, experiment):
    """Fit one split of an experiment; module-level so worker processes can run it."""
    return experiment.fit(split_idx)
