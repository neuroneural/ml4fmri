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
    reduce_fn : callable, optional
        Per-batch metrics reduction function for outputs too big to gather across the loader (e.g. segmentation): 
        (preds, target) of a batch -> {name: tensor}, summed over batches and ranks; metrics_fn then gets the sums.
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
        For resuming interrupted runs: write checkpoints/last.pt after every epoch. # TODO is it cleaned in the end?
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
        reduce_fn=None,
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
        self.reduce_fn = reduce_fn
        if reduce_fn is not None and metrics_fn is None:
            raise ValueError("reduce_fn needs a metrics_fn to turn its sums into metrics")

        self.epochs = epochs
        self.selection = [tuple(s) for s in selection]
        if any(mode not in ("min", "max") for _, mode in self.selection):
            raise ValueError(f"selection modes must be 'min' or 'max', got {self.selection}")
        self.patience = patience
        self.compile = compile
        self.save_last = save_last
        self.verbose = verbose
        self.config = config or {}

        # one state per process: mixed precision can't change later # TODO explain this better, what the handlers do in code and needed for; this comment looks like a second part of the explanation that I want to see here, a short opening telling the purpose of this block is missing. it is a common theme; can you address it here and review the code with it in mind? noe every comment needs expansion like that, but this one wasn't clear, I think becasue it uses things that I am not fimiliar with
        handlers = [DistributedDataParallelKwargs(**ddp_kwargs)] if ddp_kwargs else []
        self.accelerator = Accelerator(mixed_precision=mixed_precision, kwargs_handlers=handlers)

        # rank 0's timestamp: ranks may start a second apart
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

            # bests, checkpoints and logs
            improved = self._update_bests(row)
            if self.save_last:
                self._save_last(epoch)
            self._log_epoch(row, improved)

            # early stop: no selection improved for `patience` epochs
            stopped = bool(self.patience) and epoch - self.last_improved >= self.patience
            if stopped:
                self._log(f"early stop: no improvement since epoch {self.last_improved}")
                break

        # files on disk before anyone reads them
        self._finish()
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
        return self._run_loader(self._prepare_eval(loader), keep="gather")[1]

    def evaluate(self, loader, selection=None):
        """Loss and metrics on any loader, scored like a validation set; see predict()."""
        self._load(selection)
        return self._score(self._prepare_eval(loader))


    # =================== Under-the-hood methods ===================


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

        # rank 0 writes files; checkpoints from one background thread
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
        """Loss and metrics of one pass: metrics_fn on all outputs, or on reduce_fn sums.""" # not sure I udnerstand how this function works. what is I have a mix of gather and reduce metrics, will it handle it gracefully? I want to reduct things that are reduce in place, and gather those that are needed to gather
        keep = "reduce" if self.reduce_fn else "gather" if self.metrics_fn else None
        loss, kept = self._run_loader(loader, train, keep)
        if keep == "gather":
            preds, targets, _ = kept
            return {"loss": loss, **self.metrics_fn(preds, targets)}
        return {"loss": loss, **(self.metrics_fn(kept) if keep else {})}

    def _run_loader(self, loader, train=False, keep=None):
        """
        One pass over a prepared loader, training if `train`. Returns the mean loss and what
        `keep` asks for: "gather", (preds, targets, indices) from all ranks as numpy, one row
        per dataset index; "reduce", the reduce_fn sums over batches and ranks; None, nothing.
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
            preds = outputs[0] if isinstance(outputs, tuple) else outputs
            if keep == "gather":
                kept.append(recursively_apply(torch.Tensor.detach, (preds, target, index)))
            elif keep == "reduce":
                kept.append(self.reduce_fn(recursively_apply(torch.Tensor.detach, preds), target))

        # mean loss over all ranks' samples
        totals = torch.stack([loss_sum, loss_sum.new_tensor(n_seen)])
        totals = self.accelerator.reduce(totals, "sum")
        loss = (totals[0] / totals[1]).item()

        # batch sums, added over ranks
        if keep == "reduce":
            sums = {name: sum(batch[name] for batch in kept) for name in kept[0]}
            sums = self.accelerator.reduce(sums, "sum")
            return loss, recursively_apply(lambda t: t.cpu().numpy(), sums)
        if keep != "gather":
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

        # every rank's values, then max of memory, mean of the rest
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
            self._job.result()  # bounds memory to one pending snapshot; raises write errors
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
            "reduce_fn": self.reduce_fn and _name(self.reduce_fn),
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
        torch.cuda.utilization(device)  # raises now if NVML is unavailable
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
