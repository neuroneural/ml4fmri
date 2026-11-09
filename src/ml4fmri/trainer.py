"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Test evaluation happens outside, facilitated by `predict()` (raw outputs) and `evaluate()` (metrics) methods.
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

from .metrics import Meter
from .utils import CheckpointWriter, GPUMonitor, RunLog, arg_names, measure_resources, pick


class Trainer:
    """
    One training run on objects built outside: model, loaders, optimizer, loss and metrics.

    Batches are dicts of named tensors, with "index" being the sample's position in its # TODO this description shoukld have a bit of an opening explaing what stage it covers and why (it handle batch, because we coded assumptions based on model signatures?)
    loader's dataset (make_loader keeps the samples' ids as dataset.ids). The model takes
    the fields named by its forward's arguments, e.g. forward(self, timeseries), and returns
    a dict of named outputs, e.g. {"logits": ...}, which join the batch:
        batch.update(model(*[batch[name] for name in forward's argument names]))
    The loss and metrics then take their inputs from the batch by argument name.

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
        Loss on each batch, taking its inputs by argument name, e.g. model.criterion(logits,
        label); backpropagated and logged as `<set>_loss`. It may return a dict of terms:
        their sum is backpropagated, and each one is logged too, as `<set>_loss_<term>`.
        A plain torch loss needs a lambda naming the fields it takes, e.g.
        lambda logits, label: F.cross_entropy(logits, label). # TODO help me understand, cold we add non-back-propagated terms to the output too? so that they got logge as is. e.g., it could be useful when I have to weight MSE in baclkprop, but log the original value of MSE.
    epochs : int
        Maximum number of epochs to run.
    logdir : str, optional
        Log directory, default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch.
    metrics : {name: Metric}, optional
        Metrics for every set, train included; see Metric for the modes.
    selection : list of (validation_metric, mode), optional
        Criteria for selecting best checkpoints, e.g. ("valid_loss", "min"), ("site2_auc", "max").
        Each selection saves its best weights so that they all can be evaluated later.
        Default: the first validation set's loss; without validation sets, the last epoch
        ("epoch", "max"), saved as best_epoch.pt.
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
        For resuming interrupted runs: write checkpoints/last.pt after every epoch;
        it is deleted once fit() completes.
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
        self.inputs = arg_names(model.forward)  # the batch fields forward() takes, by name
        if not self.inputs:
            raise ValueError("forward() needs named arguments: the batch fields it takes")
        self.optimizer = optimizer
        self.scheduler_fn = scheduler_fn
        self.loss, self.loss_inputs = loss, arg_names(loss)
        self.metrics = metrics or {}
        self.meter = Meter(self.metrics)  # running values of a pass: metrics and the loss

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

    def fit(self):
        """Train all epochs (or until early stop); return the report on best epochs."""
        self._setup()
        stopped = False

        for epoch in range(self.epochs):
            start = time.time()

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
        # remove last RUNNER checkpoint, it is not needed resuming anymore
        self.writer.remove("last")

        bests = {metric: {"mode": mode, **self.bests[metric]} for metric, mode in self.selection}
        report = {"epochs_run": len(self.history), "stopped_early": stopped, "bests": bests}
        minutes = round((time.time() - self.started) / 60, 2)
        self.log.json("summary.json", {**report, "minutes": minutes})
        return report

    def predict(self, loader, selection=None, keep=None):
        """
        Run the model on any loader and return named values, as {name: numpy array} with one
        row per sample: the `keep` names, plus "index", the positions in the loader's dataset.
        Map them to sample ids with loader.dataset.ids[values["index"]] (see make_loader).
        By default, the names are what the loss and metrics take, so that evaluate() can score
        them. `selection` first loads that selection's best checkpoint; otherwise the current
        weights are used. Under torchrun, every process must call it, as they split the loader
        and gather the rows; in a single process (e.g. a notebook), just call it. # TODO structure the description into points oer input, it is too big as a block of text. update memory that I need comments like this organized more clearly. eview other for the same issue code
        """
        self._load_best(selection)
        needed = {*self.loss_inputs, *(name for m in self.metrics.values() for name in m.inputs)}
        meter = Meter(keep=keep or sorted(needed)) # TODO keep=keep here is not clear, update the code to make args clearer, what is kept in meter or soteed needed? reviwew other ocde for the same issue
        self._run_loader(self._prepare_eval_loader(loader), meter, with_loss=False)
        return meter.rows

    def evaluate(self, values):
        """
        Compute the loss and metrics on values from predict(), on all samples at once,
        without running the model again.
        """
        device = self.accelerator.device
        batch = {name: torch.as_tensor(array, device=device) for name, array in values.items()}
        with torch.no_grad():
            _, logged = self._compute_loss(batch)
        self.meter.reset()
        self.meter.update(batch, logged)
        self.meter.sync()
        return self.meter.compute()


    # =================== Under-the-hood methods ===================


    def _setup(self):
        """Fit objects to the hardware, build the scheduler, reset run state, open run files."""
        # adapt to the hardware: model and optimizer to the device (DDP-wrapped if several
        # processes), train loader split across them, padded to equal length (DDP syncs each step)
        train, *valid = self.loaders.values()
        self.model, self.optimizer, train = self.accelerator.prepare(
            self.model, self.optimizer, train
        )

        # prepare eval loaders split without padding, so no sample is scored twice
        self.accelerator.even_batches = False
        valid = [self._prepare_eval_loader(loader) for loader in valid]
        self.loaders = dict(zip(self.loaders, [train, *valid]))
        if self.compile:  # after DDP wrapping, as PyTorch recommends
            self.model = torch.compile(self.model)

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

        # setup run files, written by rank 0 only: logs, the config with facts about this run, 
        # and checkpoints from a background thread
        is_main = self.accelerator.is_main_process
        self.log = RunLog(self.logdir, active=is_main, verbose=self.verbose)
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

    def _run_loader(self, loader, meter, train=False, with_loss=True):
        """
        Run the model over a prepared loader, training if `train`, and add every batch to
        `meter`. Return its scores: the loss (and its terms), averaged over all samples and
        processes, and the metrics. 
        """
        self.model.train(train)
        meter.reset()

        for batch in loader:
            # run the model and add its named outputs to the batch, then compute the loss
            with torch.set_grad_enabled(train):
                outputs = self.model(*pick(batch, self.inputs, "the model"))
                if not isinstance(outputs, dict):
                    raise TypeError(f"forward() must return a dict of named outputs, "
                                    f"not {type(outputs).__name__}")
                if batch.keys() & outputs.keys():
                    raise ValueError(f"outputs {sorted(batch.keys() & outputs.keys())} "
                                     "have the names of batch fields")
                batch.update(outputs)
                loss, logged = self._compute_loss(batch) if with_loss else (None, {})

            # backward and steps when training
            if train:
                self.accelerator.backward(loss)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            # add the batch and its loss values, detached, to the meter
            meter.update(*recursively_apply(torch.Tensor.detach, (batch, logged)))

        # combine over processes, then score
        meter.sync(self.accelerator)
        return meter.compute()

    def _compute_loss(self, batch):
        """Return the loss on a batch, and what to log of it: the total and each named term."""
        loss = self.loss(*pick(batch, self.loss_inputs, "the loss"))
        terms = loss if isinstance(loss, dict) else {}
        loss = sum(terms.values()) if terms else loss
        return loss, {"loss": loss, **{f"loss_{name}": term for name, term in terms.items()}}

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
            "model": self._unwrapped_model().state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler and self.scheduler.state_dict(),
            "history": self.history,
            "bests": self.bests,
            "last_improved": self.last_improved,
        }, ["last"])

    def _load_best(self, selection):
        """Load a selection's best weights from disk, unless they're already loaded."""
        if selection is not None and selection != self.loaded:
            path = self.writer.path(f"best_{selection}")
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
