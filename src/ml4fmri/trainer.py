"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Evaluation happens outside: `predict()` returns raw outputs on any loader.

Runs on CPU, one GPU, or several under `accelerate launch` / `torchrun`;
accelerate handles DDP, mixed precision, loader sharding and gathering.
Rank 0 writes everything to `logdir`:
    config.json, log.txt, epochs.csv, summary.json,
    checkpoints/best_<selection>.pt, checkpoints/last.pt
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, concatenate, recursively_apply


class Trainer:
    """
    One training run on objects built outside (model, loaders, optimizer, loss).

    Batches are `(*inputs, target, index)`, `index` being the dataset row:
        outputs = model(*inputs)
        loss = criterion(outputs, target)
    A tuple output is `(preds, extras)`, and only preds reach metrics and
    predictions; multi-head models return a dict of preds instead.

    Args
    ----
    model : torch.nn.Module
        Still on CPU; accelerate moves it (and re-points the optimizer on TPU).
    train_loader : DataLoader
    valid_loaders : DataLoader or {name: DataLoader}
        A single loader is named "valid"; each set logs `<name>_loss`, `<name>_<metric>`.
        Each needs at least one batch per process.
    optimizer : torch.optim.Optimizer
        Built on model.parameters().
    criterion : callable
        (outputs, target) -> scalar loss.
    epochs : int
    logdir : str, optional
        Default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch.
    metrics_fn : callable, optional
        (preds, targets) as numpy -> {name: float}, on train and validation sets;
        loss is always logged.
    selection : list of (column, mode)
        Epoch columns that pick best epochs, e.g. ("valid_loss", "min"), ("site2_auc", "max").
    patience : int, optional
        Stop once no selection improved for `patience` epochs; off by default.
    mixed_precision : str
        "no", "fp16" or "bf16".
    compile : bool
        torch.compile the model after DDP wrapping; leave off on TPU.
    config : dict, optional
        Extra run info for config.json (seeds, data, model params).
    """

    def __init__(
        self,
        model,
        train_loader,
        valid_loaders,
        *,
        optimizer,
        criterion,
        epochs: int,
        logdir: str = None,
        scheduler_fn=None,
        metrics_fn=None,
        selection=(("valid_loss", "min"),),
        patience: int = None,
        mixed_precision: str = "no",
        compile: bool = False,
        config: dict = None,
    ):
        self.model = model
        if not isinstance(valid_loaders, dict):
            valid_loaders = {"valid": valid_loaders}
        self.loaders = {"train": train_loader, **valid_loaders}
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler_fn = scheduler_fn
        self.metrics_fn = metrics_fn

        self.epochs = epochs
        self.selection = [tuple(s) for s in selection]
        if any(mode not in ("min", "max") for _, mode in self.selection):
            raise ValueError(f"selection modes must be 'min' or 'max', got {self.selection}")
        self.patience = patience
        self.compile = compile
        self.config = config or {}

        # one state per process: mixed precision can't change later
        self.accelerator = Accelerator(mixed_precision=mixed_precision)

        # rank 0's default logdir, shared by all ranks # TODO whats the point of this, why not simply define self var? whajt am i missing
        logdir = logdir or os.path.join("logs", time.strftime("%Y%m%d_%H%M%S"))
        self.logdir = broadcast_object_list([logdir])[0]

    def fit(self):
        """Train all epochs (or until early stop); returns the report on best epochs."""
        self._setup()
        gather = self.metrics_fn is not None

        for epoch in range(self.epochs):
            start = time.time()

            # train, then score each validation set
            row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
            for name, loader in self.loaders.items():
                loss, outputs = self._run_loader(loader, train=name == "train", gather=gather)
                row[f"{name}_loss"] = loss
                if gather: # TODO carrying all outputs may be expensive, no? maybe I don't know something about underthehood memory management. could it be better to gather it in the loader per batch? some things like AUC though require gather afterward, so no harm I guess.
                    preds, targets, _ = outputs
                    metrics = self.metrics_fn(preds, targets)
                    row.update({f"{name}_{k}": v for k, v in metrics.items()})
            row["seconds"] = round(time.time() - start, 1)
            self.history.append(row)

            # bests, checkpoints and logs
            improved = self._update_bests(row)
            self._save_last(epoch)
            self._log_epoch(row, improved)

            # early stop: no selection improved for `patience` epochs
            if self.patience and epoch - self.last_improved >= self.patience:
                self._log(f"Early stop at epoch {epoch}, last improved at {self.last_improved}")
                break

        # checkpoints on disk before anyone reads them
        self._finish_writes()
        bests = {metric: {"mode": mode, **self.bests[metric]} for metric, mode in self.selection}
        report = {"epochs_run": len(self.history), "bests": bests}
        self._write_summary(report)
        return report

    def predict(self, loader, selection=None):
        """
        Raw (preds, targets, indices) on any loader from all ranks, one row per dataset index;
        call it on every rank. `selection` first loads that best checkpoint from disk;
        otherwise the current weights are used.
        """
        if selection is not None and selection != self.loaded:
            path = os.path.join(self.logdir, "checkpoints", f"best_{selection}.pt")
            weights = torch.load(path, map_location="cpu", weights_only=True)
            self._plain_model().load_state_dict(weights)
            self.loaded = selection
        return self._run_loader(self._prepare_eval(loader))[1]

    def _setup(self):
        """Fit objects to the hardware, build the scheduler, reset run state."""
        # train shards are even, as DDP syncs every step; eval shards then repeat no samples
        train, *valid = self.loaders.values()
        self.model, self.optimizer, train = self.accelerator.prepare(
            self.model, self.optimizer, train
        )
        self.accelerator.even_batches = False
        valid = [self._prepare_eval(loader) for loader in valid]
        self.loaders = dict(zip(self.loaders, [train, *valid]))
        if self.compile:  # after DDP wrapping, as PyTorch recommends
            self.model = torch.compile(self.model)

        # built on sharded loaders, outside prepare() which would step it W times
        self.scheduler = None
        if self.scheduler_fn is not None:
            total_steps = self.epochs * len(self.loaders["train"])
            self.scheduler = self.scheduler_fn(self.optimizer, total_steps)

        # best value, epoch and epoch row per selection
        self.bests = {
            metric: {"value": float("inf") if mode == "min" else -float("inf"), "epoch": None}
            for metric, mode in self.selection
        }
        self.history, self.last_improved, self.loaded = [], 0, None
        self.started = time.time()

        # rank 0 writes checkpoints from one background thread
        self._writer, self._job = ThreadPoolExecutor(max_workers=1), None
        if self.accelerator.is_main_process:
            os.makedirs(os.path.join(self.logdir, "checkpoints"), exist_ok=True)
        self._write_config()

    def _run_loader(self, loader, train=False, gather=True):
        """
        One pass over a prepared loader, training if `train`. Returns the mean loss and, with
        `gather`, (preds, targets, indices) from all ranks as numpy, one row per dataset index.
        """
        self.model.train(train)
        loss_sum, n_seen, kept = 0.0, 0, []

        for batch in loader:
            *inputs, target, index = batch

            # forward and loss; backward and steps when training
            with torch.set_grad_enabled(train):
                outputs = self.model(*inputs)
                loss = self.criterion(outputs, target)
            if train:
                self.accelerator.backward(loss)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            # this rank's loss and outputs stay on device: no syncs per batch
            loss_sum += loss.detach() * len(index)
            n_seen += len(index)
            if gather:
                preds = outputs[0] if isinstance(outputs, tuple) else outputs
                kept.append(recursively_apply(torch.Tensor.detach, (preds, target, index)))

        # mean loss over all ranks' samples
        totals = torch.stack([loss_sum, loss_sum.new_tensor(n_seen)])
        totals = self.accelerator.reduce(totals, "sum")
        loss = (totals[0] / totals[1]).item()
        if not gather:
            return loss, None

        # one gather per pass; ranks' sizes can differ, so pad with index -1
        kept = self.accelerator.pad_across_processes(concatenate(kept), pad_index=-1)
        kept = self.accelerator.gather(kept)

        # one row per dataset index: drops padding and repeated samples
        index = kept[2].cpu().numpy()
        _, first = np.unique(index, return_index=True)
        first = first[index[first] >= 0]
        return loss, recursively_apply(lambda t: t.cpu().numpy()[first], kept)

    def _update_bests(self, row):
        """Track each selection's best epoch; rank 0 saves its weights in the background."""
        improved = []
        for metric, mode in self.selection:
            sign = 1 if mode == "min" else -1
            if sign * row[metric] < sign * self.bests[metric]["value"]:  # NaN never improves
                self.bests[metric] = {"value": row[metric], "epoch": row["epoch"], "row": row}
                improved.append(metric)

        # one CPU snapshot, written to each improved selection's file
        if improved:
            self.last_improved = row["epoch"]
            if self.accelerator.is_main_process:
                weights = self._plain_model().state_dict()
                weights = {k: v.detach().to("cpu", copy=True) for k, v in weights.items()}
                self._write_async(weights, [f"best_{metric}" for metric in improved])
        return improved

    def _prepare_eval(self, loader):
        """Shard an eval loader with no repeated samples; every rank needs a batch."""
        if len(loader) < self.accelerator.num_processes:
            raise ValueError(
                f"an eval loader has {len(loader)} batches for "
                f"{self.accelerator.num_processes} processes; give it smaller batches"
            )
        return self.accelerator.prepare(loader)

    def _plain_model(self):
        """The model without DDP and compile wrappers, so state_dict keys stay clean."""
        return self.accelerator.unwrap_model(self.model, keep_torch_compile=False)

    # ===== Checkpoint writes: rank 0, one background thread =====

    def _write_async(self, obj, names):
        """Save `obj` as checkpoints/<name>.pt for each name; one write in flight at a time."""
        if self._job is not None:
            self._job.result()  # bounds memory to one pending snapshot; raises write errors
        paths = [os.path.join(self.logdir, "checkpoints", f"{name}.pt") for name in names]
        self._job = self._writer.submit(_save_atomic, obj, paths)

    def _finish_writes(self):
        """Wait for rank 0's pending write, then for every rank."""
        if self._job is not None:
            self._job.result()
        self.accelerator.wait_for_everyone()

    # ===== Files and logs: rank 0 writes; empty for now =====

    def _write_config(self):
        """config.json: trainer settings, world size, object classes, and `config`."""

    def _log(self, message):
        """Print on rank 0 and append to log.txt."""

    def _log_epoch(self, row, improved):
        """One console line and one epochs.csv row; marks improved selections."""

    def _save_last(self, epoch):
        """last.pt: resume state (model, optimizer, scheduler, history, bests), via _write_async."""

    def _write_summary(self, report):
        """summary.json: the report, plus minutes and world size."""


def _save_atomic(obj, paths):
    """torch.save via a temp file and rename, so a crash keeps the previous file."""
    for path in paths:
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
