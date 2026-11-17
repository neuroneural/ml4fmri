"""
One model's cross-validation on a dataset, set up by a config (config.yaml):
    - Experiment: a command center that splits, trains, tests and runs its folds;
    - onecycle, cosine: LR schedules that scheduler.name picks;
    - dotted_config: a config from dotted keys, the way cvbench params and tune trials set it.
Its folds come from splits.py (make_splits, check_splits).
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
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR

from .metrics import METRICS, Meter, Metric, output_table
from .models import MODELS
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


def dotted_config(params): # TODO why do we need it, maybe we can make cvbench and tune give omegaconf? seems like an unnecessary step, but I might be missing something
    """
    Build a config from dotted keys, as cvbench params and tune trials give them, e.g.
    {"experiment.epochs": 100, "optimizer.params.lr": 1e-3}.
    """
    config = OmegaConf.create()
    for key, value in params.items():
        OmegaConf.update(config, key, value, merge=True)
    return config


class Experiment:
    """
    A command center for one model's cross-validation on a dataset, set up by a config whose
    sections config.yaml describes: data, splits, model, loss, optimizer, scheduler, experiment.
    It needs a dataset and a model, either in input args or in the config; 
    the other inputs are optional: they can be derived from model or dataset, 
    or from the config's defaults (see __init__).

    Its tools, each usable on its own:
        - split(): make the folds, from the dataset's per-sample variables or by the dataset;
        - train(fold): train a fresh model on the fold's train part, selecting on valid;
        - test(fold): test each selection's best weights on the fold's test parts;
        - fit(fold): train and test one fold; 
        - run(devices): fit the folds, one worker per GPU.
        # TODO let's rethink what methods our experiment class needs to expose? I can see how the functions above combine into one another, 
        # so maybe some of them can be dropped/we can change what they do/return. its main thing should be running train and then 
        # test with train/test splits (like the case with satellites experiments
        # cross-validation and the following split functionality made aware of the dataset is nice, so its worth keeping in some way.
        # how can we organize it?

    With experiment.logdir, each fold logs to its fold_NN folder: the Trainer's
    files, plus tests.csv and predictions.csv.
    """

    def __init__(
        self, config, dataset=None, model=None, loss=None, optimizer=None, scheduler=None,
        metrics=None, splits=None,
    ):
        """
        Merge the config over the package defaults, then set up what every fold uses. Each
        input comes in code or by name in the config, which records what gets built and its
        params' defaults.
            - config: a YAML path, a dict or an OmegaConf object.
        Required, in code or in the config:
            - dataset: has loader_for(samples, batch_size, shuffle, fields), e.g.
              data.ArrayDataset; how batches are fetched is its job (e.g. one database query
              per batch); also variable(name) for folds made from the config, len() to check
              ready ones, or splits() with splits.source: dataset; or data.name;
            - model: a model class, e.g. one defined in your script; or model.name.
        Optional, in code or in the config; otherwise the config's defaults and the required
        inputs decide them:
            - loss: a function of outputs and batch fields, e.g. loss(logits, label), or a
              class of such losses, built per fold (e.g. a curriculum, with set_epoch);
              default: loss.name, else each fold's model.criterion;
            - optimizer: an optimizer class; default: optimizer.name (AdamW), over the model's
              paper settings;
            - scheduler: a function (optimizer, total_steps, **params) returning an LR
              scheduler stepped every batch, e.g. your own curriculum; default: scheduler.name;
            - metrics: {name: Metric} besides those experiment.metrics names; the model's loss
              terms join them while its own loss is used;
            - splits: ready folds; default: split() makes them, from the dataset's variables
              or by the dataset.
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
        self.dataset = dataset

        # the model class: passed in, or found by name; its params over their defaults
        self.model_cls = _pick(config.model, model, MODELS, "model")
        if self.model_cls is None:
            raise ValueError("pass a model class, or name it in model.name")
        params = OmegaConf.to_container(config.model.params)
        config.model.params = _with_defaults(self.model_cls, params, "model")

        # its loss: passed in, found by name, or None for each fold's model.criterion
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
        }

        # the folds: ready ones, checked when they hold sample indices, or made by split()
        if splits is None:
            self.split()
        else:
            if config.splits.source == "config":
                check_splits(splits, len(dataset))
            self.splits = splits

    def with_config(self, overrides):
        """
        Return a copy with dotted config overrides, e.g. {"optimizer.params.lr": 1e-3}, set up
        again from the config as given, e.g. for one tuning trial:
            - it keeps the dataset, the folds and the inputs passed in code; names are looked
              up again, with their own defaults, e.g. scheduler.name: onecycle;
            - overriding data.name, data.params, splits or a passed input's name raises.
        """
        kept = ["data.name", "data.params", "splits"] + [
            f"{name}.name" for name in ("model", "loss", "optimizer", "scheduler")
            if self.given_inputs[name] is not None
        ]
        clashes = [key for key in overrides if key.startswith(tuple(kept))]
        if clashes:
            raise ValueError(f"with_config keeps the dataset, folds and inputs passed in code; "
                             f"it can't change {clashes}")
        config = OmegaConf.merge(
            self.given_config,  # so a new choice gets its own defaults
            {"data": self.config.data, "splits": self.config.splits},  # as kept
            dotted_config(overrides),
        )
        return Experiment(config, self.dataset, splits=self.splits, **self.given_inputs)

    def split(self, within=None, **overrides):
        """
        Make the folds as the splits section says; keyword overrides update it first.
            - source config: sample indices, from the dataset's per-sample variables, e.g.
              split(groups="site", n_folds=None) to leave one site out per fold;
            - source dataset: the dataset's own, dataset.splits(), e.g. one fold per run with
              parts it names (train, valid, test*) and loads itself.
            - within: make the folds of these samples only, e.g. an outer fold's train and
              valid parts, for nested cross-validation (source config).
        Returns the folds, also kept as self.splits.
        """
        split_config = OmegaConf.merge(self.config.splits, overrides)
        settings = OmegaConf.to_container(split_config)
        source = settings.pop("source")
        if source == "dataset":
            if within is not None:
                raise ValueError("split(within=...) needs folds from the config (source: config)")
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

            # back to dataset indices, for folds made within some samples
            if within is not None:
                self.splits = [{part: samples[indices] for part, indices in fold.items()}
                               for fold in self.splits]
        else:
            raise ValueError(f"splits.source is config or dataset, not {source!r}")
        self.config.splits = split_config
        return self.splits

    def train(self, fold, logdir=None):
        """
        Train a fresh model on the fold's train part, tracking its best epochs on the valid
        part; return the Trainer, for test().
            - logdir: the Trainer's run folder; default: the fold's folder under
              experiment.logdir, else the Trainer's default (logs/<timestamp>).
        """
        trainer = self._trainer(fold, logdir or self._fold_logdir(fold))
        trainer.fit()
        return trainer

    def test(self, fold, trainer=None):
        """
        Test each selection's best weights on the fold's test parts (its parts named test*);
        write tests.csv and predictions.csv to the Trainer's run folder.
            - trainer: the fold's, from train(); without it, one is rebuilt to load the best
              weights and the run summary from the fold's folder under experiment.logdir.
        Returns a dict:
            - tests: a row per selection: its best epoch, valid scores and each part's
              scores, prefixed by the part's name, e.g. test_auc;
            - predictions: a table with a row per selection, part and sample: selection,
              part, sample_index, then the values experiment.predictions lists, a column per
              entry (metrics.output_table); empty when it lists none.
        """
        # the run's best epochs: the trainer's, or from the summary its fit() wrote
        if trainer is not None:
            bests, epochs_run = trainer.bests, len(trainer.history)
        else:
            logdir = self._fold_logdir(fold)
            if logdir is None:
                raise ValueError("test() without a trainer reads the fold's run from "
                                 "experiment.logdir; set it")
            trainer = self._trainer(fold, logdir)
            with open(os.path.join(logdir, "summary.json")) as handle:
                summary = json.load(handle)
            bests, epochs_run = summary["bests"], summary["epochs_run"]
            trainer.set_epoch(epochs_run - 1)  # the loss as training left it

        # one loader per test part, shared by the selections
        split, batch_size = self.splits[fold], self.config.experiment.batch_size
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

    def fit(self, fold):
        """
        Train and test the model on one fold. Without experiment.logdir, the run goes to a
        temporary folder, deleted at the end. Returns test()'s results, plus history (the
        epoch rows), n_params and minutes.
        """
        started = time.time()
        settings = self.config.experiment

        # scikit-learn-style models: one fit on train and valid merged, tested on "test" only
        if not hasattr(self.model_cls, "forward"):
            split = self.splits[fold]
            parts = [part for part in split if part.startswith("test")]
            if parts != ["test"]:
                raise NotImplementedError(
                    f"scikit-learn-style models test only the 'test' part, not {parts}"
                )
            set_seed(settings.seed + fold)
            model = self.model_cls(**OmegaConf.to_container(self.config.model.params))
            result = _fit_sklearn(
                model, self._loader_for, split, settings.batch_size, self.metrics,
                settings.predictions, OmegaConf.to_container(settings.selection), started,
            )
            tables = result["predictions"]
            predictions = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
            return {**result, "predictions": predictions}

        # torch models: train, then test, in the fold's folder or a temporary one
        tmp_logdir = None if settings.logdir else tempfile.mkdtemp(prefix="ml4fmri_")
        trainer = self.train(fold, logdir=tmp_logdir)
        result = {
            "history": trainer.history,
            **self.test(fold, trainer),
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
        """Fit the folds in experiment.folds (default: all), here or one worker per GPU id."""
        folds = self.config.experiment.folds
        folds = range(len(self.splits)) if folds is None else list(folds)
        return run_jobs(_run_fold, folds, {"experiment": self}, devices)

    def _trainer(self, fold, logdir):
        """Build the fold's Trainer, with a fresh model seeded by fold."""
        if not hasattr(self.model_cls, "forward"):
            raise TypeError(f"{self.model_cls.__name__} is scikit-learn-style: fit() fits "
                            "and tests it, without a Trainer")
        config = OmegaConf.to_container(self.config, resolve=True)  # plain dicts and lists
        settings = config["experiment"]
        seed = settings["seed"] + fold
        set_seed(seed)
        model = self.model_cls(**config["model"]["params"])

        # its loss: the passed or named one (a class: an object per fold), else the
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
        split, batch_size = self.splits[fold], settings["batch_size"]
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
            config={**config, "runtime": {"fold": fold, "seed": seed}},
            **settings["trainer"],
        )

    def _loader_for(self, samples, batch_size, shuffle=False):
        """Build a loader over a part's samples, with the fields the data section lists."""
        fields = [*self.config.data.inputs, *self.config.data.targets]
        return self.dataset.loader_for(samples, batch_size, shuffle, fields=fields)

    def _fold_logdir(self, fold):
        """Return the fold's folder under experiment.logdir, or None without one."""
        logdir = self.config.experiment.logdir
        return os.path.join(logdir, f"fold_{fold:02d}") if logdir else None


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
    Tabulate one test's predicted values, a row per sample: those `names` lists (None: all),
    after selection, part and sample_index.
    """
    if names is not None:
        values = dict(zip(names, pick(values, names, needed_by="experiment.predictions")))
    table = output_table(values)
    table.insert(0, "selection", selection_metric)
    table.insert(1, "part", part)
    table.insert(2, "sample_index", np.asarray(sample_indices))
    return table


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


def _pick(section, passed, registry, kind):
    """
    Return the object passed in code, recording its dotted name in the config section, or
    else the one the section names (None if it names none).
    """
    if passed is not None:
        if not hasattr(passed, "__qualname__"):  # e.g. MyNet(): each fold builds its own
            raise TypeError(f"{kind}= takes a class or function, not an object "
                            f"({type(passed).__name__}); set its arguments in {kind}.params")
        section.name = f"{passed.__module__}.{passed.__qualname__}"
        return passed
    return _lookup(section.name, registry, kind) if section.name else None


def _with_defaults(function, params, kind):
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


def _run_fold(fold, experiment):
    """Fit one fold of an experiment; module-level so worker processes can run it."""
    return experiment.fit(fold)
