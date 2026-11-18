"""
Experiment runs one model's cross-validation on a dataset, set up by a config (config.yaml).
Its splits come from splits.py, and its LR schedules from schedulers.py.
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
from functools import partial

import numpy as np
import pandas as pd
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf

from .metrics import METRICS, Meter, Metric
from .models import MODELS
from .schedulers import SCHEDULERS
from .splits import check_splits, make_splits
from .trainer import Trainer
from .utils import arg_names, pick, run_jobs

# package defaults that an experiment config is merged over; a key they lack raises (a
# typo), except in the sections of free-form arguments
DEFAULTS = OmegaConf.load(os.path.join(os.path.dirname(__file__), "config.yaml"))
OmegaConf.set_struct(DEFAULTS, True)
for section in ("data.params", "model.params", "loss.params", "optimizer.params",
                "scheduler.params", "experiment.trainer", "run"):
    OmegaConf.set_struct(OmegaConf.select(DEFAULTS, section), False)


class Experiment:
    """
    A command center for one model's cross-validation on a dataset, set up by a config whose
    sections config.yaml describes: data, splits, model, loss, optimizer, scheduler, experiment.
    It needs a dataset and a model, either in input args or in the config;
    the other inputs are optional: they can be derived from model or dataset,
    or from the config's defaults (see __init__).

    Its tools come in three layers.
        - Setup:
            - __init__ builds what every run uses from the config and inputs.
            - with_config(overrides) returns a copy of the experiment with other settings,
              e.g. for a tuning trial.
            - split() makes the splits: CV folds (stratified, or one group left out per
              fold), folds within given samples (nested CV), or the dataset's own.
        - One run, on the split self.splits[split_idx]:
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
    A single train/test experiment is one run: self.splits holds one split.

    With experiment.logdir, each run logs to its split_NN folder: the Trainer's
    files, plus tests.csv and predictions.csv.

    Curricula: the scheduler changes the learning rate every batch, and the Trainer
    passes each epoch to a loss or model that has set_epoch(epoch), e.g. to change loss
    weights.
    """

    def __init__(
        self, config, dataset=None, model=None, loss=None, optimizer=None, scheduler=None,
        metrics=None, splits=None,
    ):
        """
        Set up the experiment from the config and inputs, over the defaults in config.yaml.
            - config: a YAML path, a dict or an OmegaConf object.

        Required, in code or in the config:
            - dataset: an object (e.g. data.ArrayDataset) whose loader_for(part, batch_size,
              shuffle, fields) builds the DataLoader for a split's part. Splits made from
              the config also need its variable(name), and ready ones (splits=, or a
              with_config copy) its len(); splits.source: dataset needs its splits(). Or
              data.name, a class built with data.params.
            - model: a model class, e.g. one defined in your script; or model.name in the config.

        Optional, in code or in the config; otherwise the config's defaults and the required
        inputs decide them:
            - loss: a function of outputs and batch fields, e.g. loss(logits, label). 
              Default: loss.name, ELSE each run's model.criterion.
            - optimizer: an optimizer class. Default: optimizer.name (AdamW), over the
              model's paper settings.
            - scheduler: a function (optimizer, total_steps, **params) that returns an LR
              scheduler, stepped every batch. Default: scheduler.name.
            - metrics: {name: Metric}, added to the experiment.metrics names. The model's
              loss terms join them while its own loss is used. # TODO 
            - splits: ready splits. Default: split() makes them.
        """
        if isinstance(config, (str, os.PathLike)):
            config = OmegaConf.load(config)
        self.config = config = OmegaConf.merge(DEFAULTS, config)

        # the config and inputs as given, which with_config() copies set up again
        self.given_config = copy.deepcopy(config)
        self.given_inputs = {"model": model, "loss": loss, "optimizer": optimizer,
                             "scheduler": scheduler, "metrics": metrics}

        # the dataset: passed in, or built by name; the config records what was built
        if dataset is None:
            if config.data.name is None:
                raise ValueError("pass a dataset, or name its class in data.name")
            dataset_cls = _lookup(config.data.name, {}, "dataset")
            params = OmegaConf.to_container(config.data.params)
            config.data.params = _with_defaults(dataset_cls, params, "dataset")
            dataset = dataset_cls(**config.data.params)
        else:
            config.data.name = f"{type(dataset).__module__}.{type(dataset).__qualname__}"
            # TODO maybe its a good place to check if dataset has the API needed?
        self.dataset = dataset

        # the model class: passed in, or found by name; its params over their defaults
        self.model_cls = _pick(config.model, model, MODELS, "model")
        if self.model_cls is None:
            raise ValueError("pass a model class, or name it in model.name")
        params = OmegaConf.to_container(config.model.params)
        config.model.params = _with_defaults(self.model_cls, params, "model")

        # its loss: passed in, found by name, or None for each run's model.criterion
        self.loss_fn = _pick(config.loss, loss, {}, "loss")
        if self.loss_fn is not None:
            params = OmegaConf.to_container(config.loss.params)
            config.loss.params = _with_defaults(self.loss_fn, params, "loss")

        # its optimizer (with Adam or AdamW, over the model's paper settings)
        self.optimizer_cls = _pick(config.optimizer, optimizer, vars(torch.optim), "optimizer")
        if self.optimizer_cls is None:
            raise ValueError("pass an optimizer class, or name it in optimizer.name")
        if self.optimizer_cls in (torch.optim.Adam, torch.optim.AdamW):
            model_settings = getattr(self.model_cls, "OPTIMIZER", {})
            config.optimizer.params = OmegaConf.merge(model_settings, config.optimizer.params)

        # its LR schedule, if any
        self.schedule = _pick(config.scheduler, scheduler, SCHEDULERS, "scheduler")
        if self.schedule is not None:
            params = OmegaConf.to_container(config.scheduler.params)
            config.scheduler.params = _with_defaults(self.schedule, params, "scheduler")

        # what to score: the metrics experiment.metrics names, plus those passed in, which
        # the config records by name
        metrics = dict(metrics or {})
        names = list(config.experiment.metrics)
        config.experiment.metrics = names + [name for name in metrics if name not in names]
        self.metrics = {
            name.rpartition(".")[2]: metrics.get(name) or _lookup(name, METRICS, "metric")
            for name in config.experiment.metrics
        } # TODO where do you add models and dataset's metrics to it?

        # the splits: ready ones, checked when they hold sample indices, or made by split()
        if splits is None:
            self.split()
        else:
            if config.splits.source == "config":
                check_splits(splits, len(dataset))
            self.splits = splits

    def with_config(self, overrides):
        """
        Return a copy of the experiment with some config settings changed, e.g. for one
        tuning trial.
            - overrides: a dict or OmegaConf object shaped like the config, e.g.
              {"optimizer": {"params": {"lr": 1e-3}}}.
        The copy keeps the dataset, the splits and the inputs passed in code, and sets up
        everything else like a new Experiment, so a newly named part gets its own default
        params. Changing data.name, data.params, splits or the name of an input passed in
        code raises an error.
        """
        changes = OmegaConf.create(overrides)

        # what the copy keeps can't change
        kept = ["data.name", "data.params", "splits"] + [
            f"{name}.name" for name in ("model", "loss", "optimizer", "scheduler")
            if self.given_inputs[name] is not None
        ]
        absent = object()
        clashes = [key for key in kept
                   if OmegaConf.select(changes, key, default=absent) is not absent]
        if clashes:
            raise ValueError(f"with_config keeps the dataset, splits and inputs passed in "
                             f"code; it can't change {clashes}")

        # the changes over the config as given, so a new choice gets its own defaults
        config = OmegaConf.merge(
            self.given_config,
            {"data": self.config.data, "splits": self.config.splits},  # as kept
            changes,
        )
        return Experiment(config, self.dataset, splits=self.splits, **self.given_inputs)

    def split(self, within=None, **overrides):
        """
        Make the splits, keep them as self.splits and return them.
            - overrides: splits settings to change first, which the config records, e.g.
              split(groups="site", n_folds=None) to leave one site out per fold. # TODO when do we need overrides, and what's the cost of removing it? technically splits are setup by config, so chaing splits may be done by chaing config config/creating new class?
            - within: the sample indices to make the splits from, e.g. an outer fold's
              train and valid parts for nested cross-validation.
        With splits.source: config (the default), the splits are CV folds of sample
        indices, made from the dataset's variables; with splits.source: dataset, they are
        the dataset's own splits(), and within doesn't apply.
        """
        split_config = OmegaConf.merge(self.config.splits, overrides)
        settings = OmegaConf.to_container(split_config)
        source = settings.pop("source")
        if source == "dataset":
            if within is not None:
                raise ValueError("split(within=...) needs splits made from the config "
                                 "(splits.source: config)")
            self.splits = self.dataset.splits()
        elif source == "config":
            # per-sample variables, of the samples within only, if given
            samples = slice(None) if within is None else np.asarray(within)
            strata = [np.asarray(self.dataset.variable(name))[samples]
                      for name in settings.pop("strata")]
            groups = settings.pop("groups")
            self.splits = make_splits(
                strata[0] if len(strata) == 1 else np.stack(strata, axis=1),
                groups=np.asarray(self.dataset.variable(groups))[samples] if groups else None,
                **settings,  # n_folds, val_ratio and the seeds
            )

            # back to dataset indices, for splits made within some samples
            if within is not None:
                self.splits = [{part: samples[indices] for part, indices in split.items()}
                               for split in self.splits]
        else:
            raise ValueError(f"splits.source is config or dataset, not {source!r}")
        self.config.splits = split_config
        return self.splits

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
        split, batch_size = self.splits[split_idx], self.config.experiment.batch_size
        loaders = {
            part: self._loader_for(split[part], batch_size)
            for part in split if part.startswith("test")
        }

        # test each selection's best weights on each part; no best epoch when the valid
        # metric was NaN in every epoch (e.g. a diverged loss), so nothing to test
        names = self.config.experiment.predictions  # values to tabulate; None: all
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

                # tabulate the predictions, by sample index (the loader's ids)
                if tabulate:
                    sample_indices = loader.dataset.ids[values["index"]]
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

        # scikit-learn-style models: one fit on train and valid merged, tested on "test" only
        if not hasattr(self.model_cls, "forward"): # TODO stash this code somewhere, we'll need it later. for this experiment class though, let's focus on torch models only.
            split = self.splits[split_idx]
            parts = [part for part in split if part.startswith("test")]
            if parts != ["test"]:
                raise NotImplementedError(
                    f"scikit-learn-style models test only the 'test' part, not {parts}"
                )
            set_seed(settings.seed + split_idx)
            model = self.model_cls(**OmegaConf.to_container(self.config.model.params))
            result = _fit_sklearn(
                model, self._loader_for, split, settings.batch_size, self.metrics,
                settings.predictions, OmegaConf.to_container(settings.selection), started,
            )
            tables = result["predictions"]
            predictions = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
            return {**result, "predictions": predictions}

        # torch models: train, then test, in the run's folder or a temporary one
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
            target_splits = range(len(self.splits))
        return run_jobs(_run_split, list(target_splits), {"experiment": self}, devices)


    # ================== Helper functions =====================

    
    def _trainer(self, split_idx, logdir):
        """Build a run's Trainer, with a fresh model seeded with seed + split_idx."""
        if not hasattr(self.model_cls, "forward"):
            raise TypeError(f"{self.model_cls.__name__} is scikit-learn-style: fit() fits "
                            "and tests it, without a Trainer")
        config = OmegaConf.to_container(self.config, resolve=True)  # plain dicts and lists
        settings = config["experiment"]
        seed = settings["seed"] + split_idx
        set_seed(seed)
        model = self.model_cls(**config["model"]["params"])

        # its loss: the passed or named one (a class: an object per run), else the
        # model's criterion, whose terms (if several) are logged next to the metrics
        loss, metrics = model.criterion, dict(self.metrics)
        loss_params = config["loss"]["params"]
        if inspect.isclass(self.loss_fn):
            loss = self.loss_fn(**loss_params)
        elif self.loss_fn is not None:
            loss = partial(self.loss_fn, **loss_params)
        elif hasattr(model, "loss_terms"):
            metrics["loss_terms"] = Metric(per_batch_fn=model.loss_terms)

        scheduler_params = config["scheduler"]["params"]
        scheduler_fn = partial(self.schedule, **scheduler_params) if self.schedule else None
        split, batch_size = self.splits[split_idx], settings["batch_size"]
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

    def _loader_for(self, samples, batch_size, shuffle=False):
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


def _fit_sklearn(model, loader_for, split, batch_size, metrics, names, selection, started):
    """
    Fit a scikit-learn-style model on train and valid merged, as it has no epochs to select.
    Its samples are read into arrays through loader_for; its fit, predict and criterion take
    fields by argument name, as a torch model's forward and criterion do.
    """
    model_name = type(model).__name__
    input_fields = arg_names(model.predict)

    # read some samples' fields into arrays, through a loader over them
    def read(sample_indices):
        loader = loader_for(sample_indices, batch_size)
        batches = list(loader)
        arrays = {
            name: np.concatenate([np.asarray(batch[name]) for batch in batches])
            for name in batches[0]
        }
        arrays["sample_index"] = loader.dataset.ids[arrays["index"]]
        return arrays

    # predict on read samples, then score them as a pass does: the loss, then the metrics
    def predict_and_score(arrays):
        outputs = model.predict(*pick(arrays, input_fields, needed_by=model_name))
        values = {**{k: v for k, v in arrays.items() if k not in input_fields}, **outputs}
        numeric = {k: v for k, v in values.items() if np.asarray(v).dtype.kind in "biuf"}
        batch = {k: torch.as_tensor(v) for k, v in numeric.items()}
        loss_inputs = pick(batch, arg_names(model.criterion), needed_by="the loss")
        batch["loss"] = model.criterion(*loss_inputs)
        meter = Meter({"loss": Metric(per_batch_fn=lambda loss: loss), **(metrics or {})})
        meter.update(batch)
        meter.sync()
        return values, meter.compute()

    # fit on train and valid merged, then score the training and test samples
    train_arrays = read(np.concatenate([split["train"], split["valid"]]))
    model.fit(*pick(train_arrays, arg_names(model.fit), needed_by=model_name))
    _, train_scores = predict_and_score(train_arrays)
    test_values, test_scores = predict_and_score(read(split["test"]))
    result = {
        "history": [{"epoch": 0, **{f"train_{k}": v for k, v in train_scores.items()}}],
        "tests": [],
        "predictions": [],
        "n_params": model.n_params,
    }

    # no epochs: the one fit is reported under every selection
    sample_indices = test_values.pop("sample_index")
    for selection_metric, _ in selection:
        result["tests"].append({
            "selection": selection_metric, "epoch": 0, "epochs_run": 1,
            **{f"test_{k}": v for k, v in test_scores.items()},
        })
        if names is None or len(names) > 0:
            result["predictions"].append(_predictions_table(
                test_values, names, selection_metric, "test", sample_indices
            ))
    result["minutes"] = round((time.time() - started) / 60, 3)
    return result


def _predictions_table(values, names, selection_metric, part, sample_indices):
    """
    Tabulate one test's predicted values, a row per sample: selection, part, sample_index,
    then the values `names` lists (None: all but index), a column per value or per entry
    of a value with several (e.g. logits_0, logits_1).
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


def _lookup(name, registry, kind):
    """Find an object by its registered name, or import it by dotted path (module.name)."""
    if name in registry:
        return registry[name]
    module, _, attribute = str(name).rpartition(".")
    if not module:
        raise KeyError(
            f"no {kind} named {name!r}; use one of {sorted(registry)} or a dotted path"
        )
    return getattr(importlib.import_module(module), attribute)


def _pick(section, passed, registry, kind): # TODO maybe call it something like _wrap_fn? why do we need it in the first place?
    """
    Return the object passed in code, recording its dotted name in the config section, or
    else the one the section names (None if it names none). # TODO convoluted flow, please clarify, maybe merge with lookup and describe its purpose and useplaces clearly
    """
    if passed is not None:
        if not hasattr(passed, "__qualname__"):  # e.g. MyNet(): each run builds its own
            raise TypeError(f"{kind}= takes a class or function, not an object "
                            f"({type(passed).__name__}); set its arguments in {kind}.params")
        section.name = f"{passed.__module__}.{passed.__qualname__}"
        return passed
    return _lookup(section.name, registry, kind) if section.name else None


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


def _run_split(split_idx, experiment):
    """Fit one split of an experiment; module-level so worker processes can run it."""
    return experiment.fit(split_idx)
