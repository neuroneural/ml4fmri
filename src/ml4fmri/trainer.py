"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Test evaluation happens outside, facilitated by `predict()` (raw outputs) and `evaluate()` (metrics) methods.
"""

import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import accelerate
import numpy as np
import psutil
import torch
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs, broadcast_object_list, concatenate, recursively_apply,
)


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
        Model to train (still on CPU).
    train_loader : DataLoader
        Main training loader.
    valid_loaders : DataLoader or {name: DataLoader}
        A single loader named "valid", or a dict of valid loaders; 
        each set logs `<name>_loss`, `<name>_<metric>`.
    optimizer : torch.optim.Optimizer
        Optimizer built on model.parameters().
    criterion : callable
        LOSS FUNCTION: (outputs, target) -> scalar loss.
    epochs : int
        Maximum number of epochs to run.
    logdir : str, optional
        Log directory, default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch.
    metrics_fn : callable, optional
        Metric computation function: (preds, targets) as numpy -> {name: float}, on all samples of a set, train
        included; loss metric is computed independently and always logged.
    reducer : object, optional
        Per-batch metrics reduction for outputs too big to gather across the loader (e.g.
        segmentation): reducer.update(preds, target) -> {name: tensor} for each batch, summed
        over batches and ranks; reducer.compute(sums) -> {name: float} at the end of a pass.
        Works alongside metrics_fn: reduced and gathered metrics are merged.
    selection : list of (validation_metric, mode)
        Criteria for selecting best checkpoints, e.g. ("valid_loss", "min"), ("site2_auc", "max").
        Each selection saves its best weights so that they all can be evaluated later.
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
    config : dict, optional
        Extra run info for logged config.json (seeds, data, model params).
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
        reducer=None,
        selection=(("valid_loss", "min"),),
        patience: int = None,
        mixed_precision: str = "no",
        compile: bool = False,
        ddp_kwargs: dict = None,
        save_last: bool = True,
        verbose: bool = True,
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
        self.reducer = reducer

        self.epochs = epochs
        self.selection = [tuple(s) for s in selection]
        if any(mode not in ("min", "max") for _, mode in self.selection):
            raise ValueError(f"selection modes must be 'min' or 'max', got {self.selection}")
        self.patience = patience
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
        """Train all epochs (or until early stop); returns the report on best epochs."""
        self._setup()
        stopped = False

        for epoch in range(self.epochs):
            start = time.time()

            # train, then score each validation set
            row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
            for name, loader in self.loaders.items():
                metrics = self._score(loader, train=name == "train")
                row.update({f"{name}_{k}": v for k, v in metrics.items()})
            row["seconds"] = round(time.time() - start, 1)
            row.update(self._resources())
            self.history.append(row)

            # update the best epochs (saving their weights), save the resume state, log the epoch
            improved = self._update_bests(row)
            if self.save_last:
                self._save_last(epoch)
            self._log_epoch(row, improved)

            # early stop: no selection improved for `patience` epochs
            stopped = bool(self.patience) and epoch - self.last_improved >= self.patience
            if stopped:
                self._log(f"early stop: no improvement since epoch {self.last_improved}")
                break

        # wait for pending writes and all processes, so files exist before anyone reads them
        self._finish()

        # remove last.pt: it only serves resuming an interrupted run
        last = os.path.join(self.logdir, "checkpoints", "last.pt")
        if self.accelerator.is_main_process and os.path.exists(last):
            os.remove(last)

        bests = {metric: {"mode": mode, **self.bests[metric]} for metric, mode in self.selection}
        report = {"epochs_run": len(self.history), "stopped_early": stopped, "bests": bests}
        minutes = round((time.time() - self.started) / 60, 2)
        self._write_json("summary.json", {**report, "minutes": minutes})
        return report

    def predict(self, loader, selection=None):
        """
        Raw (preds, targets, indices) on any loader from all ranks, one row per dataset index;
        call it on every rank. `selection` first loads that best checkpoint from disk;
        otherwise the current weights are used.
        """
        self._load(selection)
        return self._run_loader(self._prepare_eval(loader), gather=True)[1]

    def evaluate(self, loader, selection=None):
        """Loss and metrics on any loader, scored like a validation set; see predict()."""
        self._load(selection)
        return self._score(self._prepare_eval(loader))


    # =================== Under-the-hood methods ===================


    def _setup(self):
        """Fit objects to the hardware, build the scheduler, reset run state."""
        # adapt objects to the hardware: model and optimizer to the device (DDP-wrapped when
        # there are several processes), train loader split across processes and padded to
        # equal length, as DDP syncs every step
        train, *valid = self.loaders.values()
        self.model, self.optimizer, train = self.accelerator.prepare(
            self.model, self.optimizer, train
        )

        # eval loaders split without padding, so no sample is scored twice
        self.accelerator.even_batches = False
        valid = [self._prepare_eval(loader) for loader in valid]
        self.loaders = dict(zip(self.loaders, [train, *valid]))
        if self.compile:  # after DDP wrapping, as PyTorch recommends
            self.model = torch.compile(self.model)

        # LR scheduler, sized by this process's share of train batches; not passed to prepare(),
        # which would step it num_processes times per call # TODO are you sure about this? I am ot familiar with this functionality, just wanna be sure this claim is real and tested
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

        # log directory: only rank 0 writes files; checkpoints go through one background thread
        self._writer, self._job = ThreadPoolExecutor(max_workers=1), None
        if self.accelerator.is_main_process:
            os.makedirs(os.path.join(self.logdir, "checkpoints"), exist_ok=True)
            open(os.path.join(self.logdir, "log.txt"), "w").close()
        self._write_config()

        # GPU utilization and power, sampled in a thread when NVML is available
        self._monitor = None
        if self.accelerator.device.type == "cuda":
            try:
                self._monitor = _GPUMonitor(self.accelerator.device)
            except Exception as error:  # e.g. no nvidia-ml-py; never fail a run for it
                self._log(f"GPU utilization and power not logged: {error}")

    def _score(self, loader, train=False):
        """
        Loss and metrics of one pass: metrics_fn on the gathered outputs and reducer on the
        per-batch sums, merged; each runs only when given.
        """
        gather, reduce = self.metrics_fn is not None, self.reducer is not None
        loss, gathered, sums = self._run_loader(loader, train, gather, reduce)

        metrics = {"loss": loss}
        if gather:
            preds, targets, _ = gathered
            metrics.update(self.metrics_fn(preds, targets))
        if reduce:
            metrics.update(self.reducer.compute(sums))
        return metrics

    def _run_loader(self, loader, train=False, gather=False, reduce=False):
        """
        One pass over a prepared loader, training if `train`. Returns the mean loss, then
        (preds, targets, indices) from all ranks as numpy with one row per dataset index if
        `gather`, and the reducer's sums over batches and ranks if `reduce` (else None each).
        """
        self.model.train(train)
        loss_sum, n_seen, kept, batch_sums = 0.0, 0, [], []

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

            # accumulate this process's loss and outputs; they stay on the device, so batches
            # don't wait on CPU copies or other processes
            loss_sum += loss.detach() * len(index)
            n_seen += len(index)
            preds = outputs[0] if isinstance(outputs, tuple) else outputs
            preds = recursively_apply(torch.Tensor.detach, preds)
            if gather:
                kept.append((preds, target, index))
            if reduce:
                batch_sums.append(self.reducer.update(preds, target))
            # TODO I have a question about how metrics work right now, how agnostic it is. my idea for the reduced and gathered metrics is for the logic for them to be agnostic to what inputs and outputs the model requires and outputs, so that a simple CE-trained classifier and a multiple-task-and-outputs model can be trained with the same trainer.
            # TODO I also want the logic for reduced and gathered metrics to be similar (if one is computed by a function, the other should be computed by something like that too). making them symmetric makes understanding their roles and behavior easier

        # mean loss over all processes' samples
        totals = torch.stack([loss_sum, loss_sum.new_tensor(n_seen)])
        totals = self.accelerator.reduce(totals, "sum")
        loss = (totals[0] / totals[1]).item()

        # reducer sums: added over this process's batches, then over processes
        sums = None
        if reduce:
            sums = {name: sum(batch[name] for batch in batch_sums) for name in batch_sums[0]}
            sums = self.accelerator.reduce(sums, "sum")
            sums = recursively_apply(lambda t: t.cpu().numpy(), sums)
        if not gather:
            return loss, None, sums

        # collect all processes' outputs in one gather; gather needs equal sizes, so each
        # process pads its outputs, with index -1 marking the padding rows
        kept = self.accelerator.pad_across_processes(concatenate(kept), pad_index=-1)
        kept = self.accelerator.gather(kept)

        # keep one row per dataset index, dropping padding and repeated samples
        index = kept[2].cpu().numpy()
        _, first = np.unique(index, return_index=True)
        first = first[index[first] >= 0]
        return loss, recursively_apply(lambda t: t.cpu().numpy()[first], kept), sums

    def _update_bests(self, row):
        """Track each selection's best epoch; rank 0 saves its weights in the background."""
        improved = []
        for metric, mode in self.selection:
            sign = 1 if mode == "min" else -1
            if sign * row[metric] < sign * self.bests[metric]["value"]:  # NaN never improves
                self.bests[metric] = {"value": row[metric], "epoch": row["epoch"], "row": row}
                improved.append(metric)

        # save the new best weights: rank 0 copies them to CPU once and writes that copy,
        # in the background, to each improved selection's file
        if improved:
            self.last_improved = row["epoch"]
            if self.accelerator.is_main_process:
                weights = self._plain_model().state_dict()
                weights = {k: _to_cpu(v) for k, v in weights.items()}
                self._write_async(weights, [f"best_{metric}" for metric in improved])
        return improved

    def _resources(self):
        """Process RAM and peak GPU memory (max over ranks), GPU use and power (mean)."""
        local = [_ram_gb()]
        if self.accelerator.device.type == "cuda":
            local.append(torch.cuda.max_memory_reserved() / 1e9)
            torch.cuda.reset_peak_memory_stats()
        if self._monitor is not None:
            local.extend(self._monitor.pop())

        # combine all processes' values: max for memory, mean for utilization and power #TODO can we also log (store) each process values separately? so that if needed I could investigate what job was slower. are these logs saved 
        ranks = self.accelerator.gather(torch.tensor([local], device=self.accelerator.device))
        names = ["ram_gb", "gpu_mem_gb", "gpu_util", "gpu_power_w"]
        return {
            name: round(float(column.max() if name.endswith("_gb") else column.mean()), 2)
            for name, column in zip(names, ranks.cpu().numpy().T)
        }

    def _load(self, selection):
        """Load a selection's best weights from disk, unless already loaded."""
        if selection is not None and selection != self.loaded:
            path = os.path.join(self.logdir, "checkpoints", f"best_{selection}.pt")
            weights = torch.load(path, map_location="cpu", weights_only=True)
            self._plain_model().load_state_dict(weights)
            self.loaded = selection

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

    # ===== Files and logs: rank 0, checkpoints from one background thread =====

    def _write_async(self, obj, names):
        """Save `obj` as checkpoints/<name>.pt for each name; one write in flight at a time."""
        if self._job is not None:
            # wait for the previous write: keeps one snapshot in memory, surfaces write errors
            self._job.result()
        paths = [os.path.join(self.logdir, "checkpoints", f"{name}.pt") for name in names]
        self._job = self._writer.submit(_save_atomic, obj, paths)

    def _finish(self):
        """Stop the GPU sampler, wait for rank 0's last write, then for every rank."""
        if self._monitor is not None:
            self._monitor.stop.set()
        if self._job is not None:
            self._job.result()
        self.accelerator.wait_for_everyone()

    def _save_last(self, epoch):
        """last.pt: resume state, copied to CPU and written in the background."""
        if self.accelerator.is_main_process:
            state = {
                "epoch": epoch,
                "model": self._plain_model().state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler and self.scheduler.state_dict(),
                "history": self.history,
                "bests": self.bests,
                "last_improved": self.last_improved,
            }
            self._write_async(recursively_apply(_to_cpu, state), ["last"])

    def _write_config(self):
        """config.json: trainer settings, objects, data sizes, world size, versions, `config`."""
        model, optimizer = self._plain_model(), self.optimizer.optimizer
        scheduler = None
        if self.scheduler is not None:
            state = self.scheduler.state_dict()
            scheduler = {"class": _name(self.scheduler)}
            scheduler.update({k: v for k, v in state.items() if not k.startswith("_")})
        self._write_json("config.json", {
            "trainer": {
                "epochs": self.epochs,
                "selection": self.selection,
                "patience": self.patience,
                "mixed_precision": self.accelerator.mixed_precision,
                "compile": self.compile,
                "logdir": self.logdir,
            },
            "model": {
                "class": _name(model),
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            "optimizer": {"class": _name(optimizer), **optimizer.defaults},
            "scheduler": scheduler,
            "criterion": _name(self.criterion),
            "metrics_fn": self.metrics_fn and _name(self.metrics_fn),
            "reducer": self.reducer and _name(self.reducer),
            "loaders": {
                name: {"samples": len(loader.dataset), "batches_per_rank": len(loader)}
                for name, loader in self.loaders.items()
            },
            "world_size": self.accelerator.num_processes,
            "device": str(self.accelerator.device),
            "versions": {"torch": torch.__version__, "accelerate": accelerate.__version__},
            "config": self.config,
        })

    def _log_epoch(self, row, improved):
        """One epochs.csv row and one log line of losses and selections; marks improvements."""
        if not self.accelerator.is_main_process:
            return
        first = len(self.history) == 1
        with open(os.path.join(self.logdir, "epochs.csv"), "w" if first else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)

        shown = [k for k in row if k.endswith("_loss") or k in dict(self.selection)]
        scores = "  ".join(f"{k} {row[k]:.4g}" for k in shown)
        marks = f"  * {', '.join(improved)}" if improved else ""
        self._log(f"epoch {row['epoch']:>3}  {scores}  {row['seconds']}s{marks}")

    def _log(self, message):
        """A log.txt line on rank 0, printed too when verbose."""
        if self.accelerator.is_main_process:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
            with open(os.path.join(self.logdir, "log.txt"), "a") as handle:
                handle.write(line + "\n")
            if self.verbose:
                print(line, flush=True)

    def _write_json(self, name, obj):
        """Rank 0 writes logdir/<name> as indented JSON."""
        if self.accelerator.is_main_process:
            with open(os.path.join(self.logdir, name), "w") as handle:
                json.dump(obj, handle, indent=2, default=str)


class _GPUMonitor:
    """Samples a GPU's utilization (%) and power (W) every `interval` seconds, in a thread."""

    def __init__(self, device, interval=1.0):
        self.samples, self.stop = [], threading.Event()
        torch.cuda.utilization(device)  # probe: raises here if NVML is unavailable
        thread = threading.Thread(target=self._run, args=(device, interval), daemon=True)
        thread.start()

    def _run(self, device, interval):
        while not self.stop.wait(interval):
            power = torch.cuda.power_draw(device) / 1e3  # mW -> W
            self.samples.append((torch.cuda.utilization(device), power))

    def pop(self):
        """Mean (utilization, power) since the last call; NaN without samples."""
        samples, self.samples = self.samples, []
        return list(np.mean(samples, axis=0)) if samples else [np.nan, np.nan]


def _ram_gb():
    """Resident memory of this process and its children (loader workers), in GB."""
    process, total = psutil.Process(), 0
    for p in [process, *process.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:  # a worker that just exited
            pass
    return total / 1e9


def _name(obj):
    """Readable name of a function, method or object's class."""
    return getattr(obj, "__qualname__", type(obj).__name__)


def _to_cpu(tensor):
    """Detached CPU copy, safe to write while training continues."""
    return tensor.detach().to("cpu", copy=True)


def _save_atomic(obj, paths):
    """torch.save via a temp file and rename, so a crash keeps the previous file."""
    for path in paths:
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
