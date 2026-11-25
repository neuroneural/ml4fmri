"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Test evaluation happens outside, facilitated by `predict()` (raw outputs) and `evaluate()`
(metrics) methods.
Overview with diagrams: docs/trainer.md in the repository.
"""

import os
import time

import accelerate
import torch
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs, broadcast_object_list, recursively_apply,
)
from omegaconf import OmegaConf

from .metrics import Meter, Metric
from .utils import CheckpointWriter, GPUMonitor, RunLog, arg_names, measure_resources, pick


class Trainer:
    """
    One training run on objects built outside: model, loaders, optimizer, loss and metrics.

    How batches flow: the trainer passes values between modules by name, so each part's
    argument names must match names in the batch:
        - a loader yields a dict of named tensors, with "index", each sample's position in its
          dataset (make_loader keeps the samples' ids as dataset.ids);
        - the model's forward takes the fields its arguments name, e.g. forward(self,
          timeseries), and returns a dict, e.g. {"logits": ...}, whose keys join the batch;
        - the loss and metrics take their inputs from the batch by argument name.

    Curricula: before each epoch, fit() calls set_epoch(epoch) on the loss and the model when
    they have it, e.g. to change loss weights over training.

    Args
    ----
    model : torch.nn.Module
        Model to train (still on CPU); forward takes batch fields by name, returns a dict.
    train_loader : DataLoader
        Main training loader.
    valid_loaders : DataLoader or {name: DataLoader}, optional
        A single loader named "valid", or a dict of valid loaders; 
        each set logs `<name>_loss`, `<name>_<metric>`.
    optimizer : torch.optim.Optimizer
        Optimizer built on model.parameters().
    loss : callable
        Loss on each batch: one tensor, backpropagated and logged as `<set>_loss`.
            - It takes its inputs from the batch by argument name, e.g. model.criterion(logits,
              label); a plain torch loss needs a lambda naming them, e.g.
              lambda logits, label: F.cross_entropy(logits, label).
            - It is logged as a batch mean, averaged per sample; a metric named "loss"
              replaces that, e.g. Metric(per_batch_fn=lambda loss, index: loss / len(index))
              for a loss with reduction="sum".
    epochs : int
        Maximum number of epochs to run.
    logdir : str, optional
        Log directory, default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch.
    metrics : {name: Metric}, optional
        Metrics computed over sets (loss components, AUC, acc, etc.); see Metric for the modes.
    selection : list of (validation_metric, mode), optional
        Criteria for selecting best checkpoints, e.g. ("valid_loss", "min"), ("site2_auc", "max").
        Each selection saves its best weights so that they all can be evaluated later.
        Default: (first) validation set loss; without validation sets, the last epoch
        ("epoch", "max").
    patience : int, optional
        Early stop once no selection improved for `patience` epochs; off by default.
    mixed_precision : str
        "no", "fp16" or "bf16".
    compile : bool
        torch.compile the model after DDP wrapping; leave off on TPU.
    ddp_kwargs : dict, optional
        DistributedDataParallel options, e.g. {"find_unused_parameters": True} for models
        with parameters that don't reach the loss (see a model's DDP attribute).
    save_last : bool
        Write checkpoints/last.pt after every epoch, deleted once fit() completes;
        fit(resume=True) continues an interrupted run from it.
    verbose : bool
        Print log lines; log.txt gets them regardless.
    config : dict or OmegaConf config, optional
        The run's config, saved as config.yaml with facts about the run added under "run".
    """

    def __init__(
        self,
        model,
        train_loader,
        valid_loaders=None,
        *,
        optimizer,
        loss,
        epochs: int,
        logdir: str = None,
        scheduler_fn=None,
        metrics=None,
        selection=None,
        patience: int = None,
        mixed_precision: str = "no",
        compile: bool = False,
        ddp_kwargs: dict = None,
        save_last: bool = True,
        verbose: bool = True,
        config=None,
    ):
        self.model = model
        if valid_loaders is None:
            valid_loaders = {}
        elif not isinstance(valid_loaders, dict):
            valid_loaders = {"valid": valid_loaders}
        self.loaders = {"train": train_loader, **valid_loaders}
        self.forward_inputs = arg_names(model.forward)  # the batch fields forward() takes
        self.optimizer = optimizer
        self.scheduler_fn = scheduler_fn
        self.loss, self.loss_inputs = loss, arg_names(loss)
        self.metrics = metrics or {}
        # meter stores the running values of a pass: the metrics, and the batch-mean loss,
        # unless metrics has its own "loss" defined
        self.meter = Meter({"loss": Metric(per_batch_fn=lambda loss: loss), **self.metrics})

        self.epochs = epochs
        # default selection: the first validation set's loss, or the last epoch without one
        if selection is None:
            valid_names = list(valid_loaders)
            selection = [(f"{valid_names[0]}_loss", "min")] if valid_names else [("epoch", "max")]
        self.selection = [tuple(s) for s in selection]
        if any(mode not in ("min", "max") for _, mode in self.selection):
            raise ValueError(f"selection modes must be 'min' or 'max', got {self.selection}")
        self.patience = patience
        if patience and not self.selection:
            raise ValueError("patience needs a selection to watch")
        self.compile = compile
        self.save_last = save_last
        self.verbose = verbose
        self.config = config or {}

        # Accelerator: sets up the device, DDP across processes and mixed precision for this run.
        # DDP options go in as a "kwargs handler"; mixed precision is fixed per process once set.
        handlers = [DistributedDataParallelKwargs(**ddp_kwargs)] if ddp_kwargs else []
        self.accelerator = Accelerator(mixed_precision=mixed_precision, kwargs_handlers=handlers)

        # default logdir: rank 0's timestamp for all processes, as they may start a second apart
        logdir = logdir or os.path.join("logs", time.strftime("%Y%m%d_%H%M%S"))
        self.logdir = broadcast_object_list([logdir])[0]

        # predict() may come before any fit(), e.g. on a past run's checkpoints
        self.prepared, self.loaded = False, None

    def fit(self, resume=False):
        """
        Train all epochs (or until early stop); return the report on best epochs.
            - resume: continue an interrupted run from logdir's checkpoints/last.pt (see
              save_last), if there is one, at the epoch after the last one saved; the
              epochs, batches per epoch and processes must be the same as before.
        """
        start_epoch = self._setup(resume)
        stopped = False

        for epoch in range(start_epoch, self.epochs):
            start = time.time()
            self._set_epoch(epoch)  # e.g. a loss-weight curriculum

            # train, then score each validation set
            row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
            for set_name, loader in self.loaders.items():
                scores = self._run_loader(loader, self.meter, train=set_name == "train")
                row.update({f"{set_name}_{key}": value for key, value in scores.items()})
            row["seconds"] = round(time.time() - start, 1)
            row.update(measure_resources(self.accelerator, self.monitor))
            self.history.append(row)

            # update bests and checkpoints, log the epoch
            improved = self._update_bests(row)
            if self.save_last:
                self._save_resume_state(epoch)
            self._log_epoch(row, improved)

            # early stop: no selection improved for `patience` epochs
            stopped = bool(self.patience) and epoch - self.last_improved >= self.patience
            if stopped:
                self.log.line(f"early stop: no improvement since epoch {self.last_improved}")
                break

        # stop the GPU sampler, finish writing and wait for all processes, so files exist
        # before anyone reads them.
        if self.monitor is not None:
            self.monitor.stop.set()
        self.writer.wait()
        self.accelerator.wait_for_everyone()
        # remove last.pt runner checkpoint: only an interrupted run needs it
        self.writer.remove("last")

        bests = {metric: {"mode": mode, **self.bests[metric]} for metric, mode in self.selection}
        report = {"epochs_run": len(self.history), "stopped_early": stopped, "bests": bests}
        minutes = round((time.time() - self.started) / 60, 2)
        self.log.json("summary.json", {**report, "minutes": minutes})
        return report

    def predict(self, loader, selection=None, keep=None):
        """
        Run the model on a loader and return named values, {name: numpy array}, one row per
        sample.
            - loader: any loader of dict batches, e.g. a test set's;
            - selection: load that selection's best checkpoint first, e.g. "valid_loss", from
              logdir/checkpoints: this run's, or a past run's without fit(); by default, the
              current weights are used;
            - keep: names of the values to return, fields or outputs; by default, what the
              loss and metrics take, so that evaluate() can score them. Pass it e.g. as
              ["logits"] for data without labels, or to add outputs such as "cls".
        The values always include "index", the samples' positions in the loader's dataset;
        loader.dataset.ids[values["index"]] can be used to map to their ids (see make_loader).

        Under torchrun, every process must call predict(), as they split the loader and gather
        the rows.
        """
        self._prepare()  # if fit() hasn't
        self._load_best(selection)

        # by default, keep what evaluate() needs: the loss and metric inputs, but not the
        # loss itself, which evaluate() recomputes
        if keep is None:
            metric_inputs = [name for metric in self.metrics.values() for name in metric.inputs]
            keep = [name for name in [*self.loss_inputs, *metric_inputs] if name != "loss"]
        meter = Meter(collect=keep)
        self._run_loader(self._prepare_eval_loader(loader), meter, with_loss=False)
        return meter.sample_values

    def evaluate(self, values):
        """
        Compute the loss and metrics on values from predict(), on all samples at once,
        without running the model again.
        """
        device = self.accelerator.device
        batch = {name: torch.as_tensor(array, device=device) for name, array in values.items()}
        with torch.no_grad():
            batch["loss"] = self._compute_loss(batch)
        self.meter.reset()
        self.meter.update(batch)
        self.meter.sync()
        return self.meter.compute()


    # =================== Under-the-hood methods ===================


    def _setup(self, resume=False):
        """
        Fit objects to the hardware, build the scheduler, set the run state (an interrupted
        run's, when resuming), open run files; return the first epoch to run.
        """
        self._prepare()

        # build the LR scheduler on this process's share of train batches; not passed to
        # prepare(), which would step it num_processes times per call
        self.scheduler = None
        if self.scheduler_fn is not None:
            total_steps = self.epochs * len(self.loaders["train"])
            self.scheduler = self.scheduler_fn(self.optimizer, total_steps)

        # define run state: best value, epoch and row per selection, epoch history, start time
        self.bests = {
            metric: {"value": float("inf") if mode == "min" else -float("inf"), "epoch": None}
            for metric, mode in self.selection
        }
        self.history, self.last_improved, self.loaded = [], 0, None
        self.started = time.time()

        # restore an interrupted run's state when resuming; the schedule must stay the same
        self.schedule = {"epochs": self.epochs, "batches": len(self.loaders["train"]),
                         "processes": self.accelerator.num_processes}
        last = os.path.join(self.logdir, "checkpoints", "last.pt")
        start_epoch = self._restore(last) + 1 if resume and os.path.exists(last) else 0

        # setup run files, written by rank 0 only: logs (a resumed run keeps log.txt, and
        # epochs.csv is rewritten with its restored epochs), the config with facts about this
        # run, and checkpoints from a background thread
        is_main = self.accelerator.is_main_process
        self.log = RunLog(self.logdir, active=is_main, verbose=self.verbose,
                          append=start_epoch > 0)
        for row in self.history:
            self.log.row(row)
        self.writer = CheckpointWriter(os.path.join(self.logdir, "checkpoints"), active=is_main)
        facts = {
            "processes": self.accelerator.num_processes,
            "device": str(self.accelerator.device),
            "versions": {"torch": str(torch.__version__), "accelerate": accelerate.__version__},
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "samples": {name: len(loader.dataset) for name, loader in self.loaders.items()},
        }
        self.log.yaml("config.yaml", OmegaConf.merge(self.config, {"run": facts}))

        # GPU utilization and power, sampled in a thread when NVML is available
        self.monitor = None
        if self.accelerator.device.type == "cuda":
            try:
                self.monitor = GPUMonitor(self.accelerator.device)
            except Exception as error:  # e.g. no nvidia-ml-py; never fail a run for it
                self.log.line(f"GPU utilization and power not logged: {error}")

        if start_epoch:
            self.log.line(f"resumed from {last} at epoch {start_epoch}")
        return start_epoch

    def _prepare(self):
        """Fit the model, optimizer and loaders to the hardware, once: in fit() or predict()."""
        if self.prepared:
            return

        # adapt to the hardware: model and optimizer to the device (DDP-wrapped if several
        # processes), train loader split across them, padded to equal length (DDP syncs each step)
        train, *valid = self.loaders.values()
        self.model, self.optimizer, train = self.accelerator.prepare(
            self.model, self.optimizer, train
        )

        # prepare eval loaders (split without padding, so no sample is scored twice)
        self.accelerator.even_batches = False
        valid = [self._prepare_eval_loader(loader) for loader in valid]
        self.loaders = dict(zip(self.loaders, [train, *valid]))
        if self.compile:  # after DDP wrapping, as PyTorch recommends
            self.model = torch.compile(self.model)
        self.prepared = True

    def _run_loader(self, loader, meter, train=False, with_loss=True):
        """
        Run the model over a prepared loader, add every batch to `meter` and return its scores:
        the loss (and its terms) and the metrics, over all samples and processes.
            - train: also backpropagate and step the optimizer and scheduler;
            - with_loss: compute the loss and add it to the batch, where the meter logs it.
        """
        self.model.train(train)
        meter.reset()

        for batch in loader:
            # run the model and add its named outputs to the batch, then compute the loss
            with torch.set_grad_enabled(train):
                outputs = self.model(*pick(batch, self.forward_inputs, needed_by="the model"))
                if not isinstance(outputs, dict):
                    raise TypeError(f"forward() must return a dict of named outputs, "
                                    f"not {type(outputs).__name__}")
                if batch.keys() & outputs.keys():
                    raise ValueError(f"outputs {sorted(batch.keys() & outputs.keys())} "
                                     "have the names of batch fields")
                batch.update(outputs)
                if with_loss:
                    loss = self._compute_loss(batch)
                    batch["loss"] = loss  # the meter logs it like a "mean" metric

            # backward and steps when training
            if train:
                self.accelerator.backward(loss)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            # add the batch, with its loss, detached, to the meter
            meter.update(recursively_apply(torch.Tensor.detach, batch))

        # combine over processes, then score
        meter.sync(self.accelerator)
        return meter.compute()

    def _compute_loss(self, batch):
        """Return the loss on a batch: one tensor, to backpropagate."""
        loss = self.loss(*pick(batch, self.loss_inputs, needed_by="the loss"))
        if not isinstance(loss, torch.Tensor):
            raise TypeError(f"the loss must return one tensor, not {type(loss).__name__}; "
                            "log loss terms as metrics")
        return loss

    def _set_epoch(self, epoch):
        """Pass the epoch to the loss and model that have set_epoch, e.g. a curriculum."""
        for part in (self.loss, self._unwrapped_model()):
            if hasattr(part, "set_epoch"):
                part.set_epoch(epoch)

    def _update_bests(self, row):
        """Track each selection's best epoch; save the improved selections' weights."""
        improved = []
        for metric, mode in self.selection:
            sign = 1 if mode == "min" else -1
            if sign * row[metric] < sign * self.bests[metric]["value"]:  # NaN never improves
                self.bests[metric] = {"value": row[metric], "epoch": row["epoch"], "row": row}
                improved.append(metric)

        # save the new best weights once, as each improved selection's file
        if improved:
            self.last_improved = row["epoch"]
            weights = self._unwrapped_model().state_dict()
            self.writer.save(weights, [f"best_{metric}" for metric in improved])
        return improved

    def _save_resume_state(self, epoch):
        """Save what resuming the run needs as last.pt, in the background."""
        self.writer.save({
            "epoch": epoch,
            "schedule": self.schedule,
            "minutes": (time.time() - self.started) / 60,
            "model": self._unwrapped_model().state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler and self.scheduler.state_dict(),
            "history": self.history,
            "bests": self.bests,
            "last_improved": self.last_improved,
        }, ["last"])

    def _restore(self, path):
        """Load an interrupted run's state from last.pt; return the last epoch it finished."""
        # last.pt is this run's own file; its history may hold numpy values, which
        # weights_only loading refuses
        state = torch.load(path, map_location="cpu", weights_only=False)
        saved = state.get("schedule")
        if saved != self.schedule:
            raise ValueError(f"{path} was saved with the schedule {saved}, not {self.schedule}; "
                             "resume with the same one, or delete the file to start over")
        self._unwrapped_model().load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.history, self.bests = state["history"], state["bests"]
        self.last_improved = state["last_improved"]
        self.started -= 60 * state["minutes"]  # count the minutes before the interruption too

        # continue the train loader's epoch count, which seeded samplers shuffle by
        # (accelerate counts from 0 again in a new process)
        self.loaders["train"].set_epoch(state["epoch"] + 1)
        return state["epoch"]

    def _load_best(self, selection):
        """Load a selection's best weights from disk, unless they're already loaded."""
        if selection is not None and selection != self.loaded:
            path = os.path.join(self.logdir, "checkpoints", f"best_{selection}.pt")
            weights = torch.load(path, map_location="cpu", weights_only=True)
            self._unwrapped_model().load_state_dict(weights)
            self.loaded = selection

    def _prepare_eval_loader(self, loader):
        """Shard an eval loader with no repeated samples; every rank needs a batch."""
        if len(loader) < self.accelerator.num_processes:
            raise ValueError(
                f"an eval loader has {len(loader)} batches for "
                f"{self.accelerator.num_processes} processes; give it smaller batches"
            )
        return self.accelerator.prepare(loader)

    def _unwrapped_model(self):
        """Return the model without its DDP and compile wrappers, so state_dict keys stay clean."""
        return self.accelerator.unwrap_model(self.model, keep_torch_compile=False)

    def _log_epoch(self, row, improved):
        """Add the epoch to epochs.csv and log its losses and selections, marking improvements."""
        self.log.row(row)
        shown = [k for k in row if k != "epoch"
                 and (k.endswith("_loss") or k in dict(self.selection))]
        scores = "  ".join(f"{k} {row[k]:.4g}" for k in shown)
        marks = f"  * {', '.join(improved)}" if improved else ""
        self.log.line(f"epoch {row['epoch']:>3}  {scores}  {row['seconds']}s{marks}")
