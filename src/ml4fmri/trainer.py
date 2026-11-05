"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Test evaluation happens outside, facilitated by `predict()` (raw outputs) and `evaluate()` (metrics) methods.
"""

import csv
import inspect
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


class Metric: # TODO maybe move it to metrics.py?
    """
    A class for metrics (or the loss) computed from named batch values: dataset fields and model outputs.

    Modes:
        "mean":   fn(*inputs) on each batch, as tensors; averaged over samples, batches and processes (e.g., loss, accuracy).
        "gather": inputs collected from all batches and processes; fn(*inputs) once per pass, on all samples as numpy (e.g. AUC).
        "sum":    {per_batch(*inputs) on each batch returns counts (a tensor), summed over; fn(counts) once per pass, as numpy} rewrite it from scratch, I didn't get the point. if confusion matrx example is correct, try to explain using it in mind. (e.g. unnormalized confusion matrix).
    fn returns a number, logged as `<set>_<name>`, or a dict of numbers, logged as
    `<set>_<key>` ("gather" and "sum" modes). `inputs` default to the names of fn's
    required arguments (per_batch's in "sum" mode).
    """

    def __init__(self, fn, inputs=None, mode="mean", per_batch=None):
        if mode not in ("mean", "gather", "sum"):
            raise ValueError(f"mode must be 'mean', 'gather' or 'sum', got {mode!r}")
        if (mode == "sum") != (per_batch is not None):
            raise ValueError("per_batch goes with mode='sum', and only with it")
        self.fn, self.mode, self.per_batch = fn, mode, per_batch
        self.inputs = list(inputs) if inputs is not None else _arg_names(per_batch or fn)


class Trainer:
    """
    One training run on objects built outside (model, loaders, optimizer, loss).

    Batches are dicts of named tensors, with "index" being the dataset row. The model takes
    the fields its INPUTS name, in order; its outputs get the names in OUTPUTS (default
    ("logits",)), unless forward returns a dict:
        outputs = model(*[batch[name] for name in model.INPUTS])
    The loss and metrics (see Metric) take their inputs by name, from fields and outputs.

    Args
    ----
    model : torch.nn.Module
        Model to train (still on CPU), with INPUTS and optionally OUTPUTS (see above).
    train_loader : DataLoader
        Main training loader.
    valid_loaders : DataLoader or {name: DataLoader}, optional
        A single loader named "valid", or a dict of valid loaders; 
        each set logs `<name>_loss`, `<name>_<metric>`.
    optimizer : torch.optim.Optimizer
        Optimizer built on model.parameters().
    loss : Metric # TODO let's assume that loss function is a function not metric. does keeping it a metric in the following code facilitate clarity? if not, let's remove it, if yes then let's wrap it in a Metric with mode="mean" and inputs from its signature
        Loss on each batch ("mean" mode), backpropagated and logged as `<set>_loss`.
    epochs : int
        Maximum number of epochs to run.
    logdir : str, optional
        Log directory, default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch.
    metrics : {name: Metric}, optional
        Metrics for every set, train included; see Metric for the modes.
    rename : {field: name}, optional
        Renames batch fields before use, e.g. {"TC": "timeseries"}. #TODO not sure if I like this design in the end, can we potentially drop rename dict?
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
    config : dict, optional
        Extra run info for logged config.json (seeds, data, model params).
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
        rename=None,
        selection=None,
        patience: int = None,
        mixed_precision: str = "no",
        compile: bool = False,
        ddp_kwargs: dict = None,
        save_last: bool = True,
        verbose: bool = True,
        config: dict = None,
    ):
        self.model = model
        if valid_loaders is None:
            valid_loaders = {}
        elif not isinstance(valid_loaders, dict):
            valid_loaders = {"valid": valid_loaders}
        self.loaders = {"train": train_loader, **valid_loaders}
        self.optimizer = optimizer
        self.scheduler_fn = scheduler_fn
        self.loss = loss
        self.metrics = metrics or {}
        self.rename = rename or {}
        if loss.mode != "mean":
            raise ValueError("the loss is computed per batch: use mode='mean'")

        # names of the model's inputs and outputs
        if not hasattr(model, "INPUTS"):
            raise ValueError("the model needs INPUTS: names of the batch fields forward() takes")
        self.inputs = _names(model.INPUTS)
        self.outputs = _names(getattr(model, "OUTPUTS", "logits"))

        self.epochs = epochs
        # default selection: the first validation set's loss, or the last epoch without one
        if selection is None:
            names = list(valid_loaders)
            selection = [(f"{names[0]}_loss", "min")] if names else [("epoch", "max")]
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

            # update bests and checkpoints, log the epoch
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

    def predict(self, loader, selection=None, keep=None):
        """
        Named values on any loader from all processes, as numpy with one row per dataset
        index: `keep` (default: the model's outputs) and "index". Call it on every process.
        `selection` first loads that best checkpoint from disk; otherwise the current
        weights are used. #TODO this docstring is ass. please fix it, it doesn't have a proper opening like "A function to test incoming dataloder ..."
        """
        self._load(selection)
        keep = [*(keep or self.outputs), "index"]
        return self._run_loader(self._prepare_eval(loader), keep=keep, score=False)[1]

    def evaluate(self, loader, selection=None):
        """Loss and metrics on any loader, scored like a validation set; see predict()."""
        self._load(selection)
        return self._score(self._prepare_eval(loader))


    # =================== Under-the-hood methods ===================


    def _setup(self):
        """Fit objects to the hardware, build the scheduler, reset run state."""
        # adapt to the hardware: model and optimizer to the device (DDP-wrapped if several
        # processes), train loader split across them, padded to equal length (DDP syncs each step)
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
        """Loss and metrics of one pass; see Metric for the modes."""
        names = {name for m in self.metrics.values() if m.mode == "gather" for name in m.inputs}
        keep = sorted(names | {"index"}) if names else ()
        totals, kept = self._run_loader(loader, train, keep)
        n = totals["n"].item()

        scores = {"loss": (totals["loss"] / n).item()}
        for name, metric in self.metrics.items():
            if metric.mode == "mean":
                value = (totals["mean"][name] / n).item()
            elif metric.mode == "sum":
                value = metric.fn(totals["sum"][name].cpu().numpy())
            else:
                value = metric.fn(*[kept[k] for k in metric.inputs])
            _merge(scores, name, value)
        return scores

    def _run_loader(self, loader, train=False, keep=(), score=True):
        """
        Do one pass over a prepared loader, training if `train`. Returns the totals over all 
        processes (loss, sample count n, "mean" and "sum" metric terms) when `score`, and the
        `keep` values from all processes as numpy, one row per dataset index. # TODO about poor comments. here for example I added Do in the very beginning to make it clearer. function typically does something; objects are more likely to be described as nouns
        """
        self.model.train(train)
        total_stats, kept = {"loss": 0.0, "n": 0, "mean": {}, "sum": {}}, [] # TODO same about naming here, I renamed total_stats. kept is still a bit unclear. 

        for batch in loader:
            batch = {self.rename.get(name, name): value for name, value in batch.items()}

            # forward and loss; backward and steps when training
            with torch.set_grad_enabled(train):
                values = {**batch, **self._forward(batch)} # TODO we are starting to get too many helper functions. I think some of them like forward here can br unrolled in place. otherwise the place where model does the work is hidden a bit.
                loss = self.loss.fn(*_pick(values, self.loss.inputs, "the loss")) if score else None
            if train:
                self.accelerator.backward(loss)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            # accumulate on the device, so batches don't wait on CPU copies or other processes
            values = recursively_apply(torch.Tensor.detach, values)
            if score:
                self._accumulate(total_stats, values, loss)
            if keep:
                kept.append(dict(zip(keep, _pick(values, keep, "keep"))))

        # sum this process's totals over processes
        if score:
            total_stats["n"] = torch.tensor(float(total_stats["n"]), device=self.accelerator.device)
            total_stats = self.accelerator.reduce(total_stats, "sum")
        if not keep:
            return total_stats, None

        # collect all processes' kept values in one gather; gather needs equal sizes, so each
        # process pads its values, with index -1 marking the padding rows
        kept = self.accelerator.pad_across_processes(concatenate(kept), pad_index=-1)
        kept = self.accelerator.gather(kept)

        # keep one row per dataset index, dropping padding and repeated samples
        index = kept["index"].cpu().numpy()
        _, first = np.unique(index, return_index=True)
        first = first[index[first] >= 0]
        return total_stats, recursively_apply(lambda t: t.cpu().numpy()[first], kept)

    def _forward(self, batch):
        """The model's outputs on a batch, by name.""" # TODO action words to functions
        outputs = self.model(*_pick(batch, self.inputs, "the model"))
        if not isinstance(outputs, dict):
            outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
            if len(outputs) != len(self.outputs):
                raise ValueError(
                    f"the model returned {len(outputs)} outputs; OUTPUTS names {self.outputs}"
                )
            outputs = dict(zip(self.outputs, outputs))
        clash = sorted(batch.keys() & outputs.keys())
        if clash:
            raise ValueError(f"model outputs {clash} have the names of batch fields")
        return outputs


    def _accumulate(self, total_stats, values, loss):
        """Add a batch's loss and its "mean" and "sum" metric terms to this process's totals."""
        n = len(_pick(values, ["index"], "the trainer")[0])
        total_stats["loss"] += loss.detach() * n
        total_stats["n"] += n
        for name, metric in self.metrics.items():
            args = _pick(values, metric.inputs, f"metric {name!r}")
            if metric.mode == "mean":
                value = torch.as_tensor(metric.fn(*args), dtype=torch.float32)
                total_stats["mean"][name] = total_stats["mean"].get(name, 0) + value.to(loss.device) * n
            elif metric.mode == "sum":
                total_stats["sum"][name] = total_stats["sum"].get(name, 0) + metric.per_batch(*args)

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

        # combine all processes' values: max for memory, mean for utilization and power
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
                "inputs": self.inputs,
                "outputs": getattr(model, "OUTPUTS", None),
            },
            "optimizer": {"class": _name(optimizer), **optimizer.defaults},
            "scheduler": scheduler,
            "loss": _describe(self.loss),
            "metrics": {name: _describe(metric) for name, metric in self.metrics.items()},
            "rename": self.rename,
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

        shown = [k for k in row if k != "epoch"
                 and (k.endswith("_loss") or k in dict(self.selection))]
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


class _GPUMonitor: # TODO think thisn can be moved to utils.py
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


def _names(value):
    """A name or names, as a tuple."""
    return (value,) if isinstance(value, str) else tuple(value)


def _arg_names(fn):
    """Names of a function's required positional arguments."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    params = inspect.signature(fn).parameters.values()
    return [p.name for p in params if p.kind in kinds and p.default is p.empty]


def _pick(values, names, user):
    """Values by name, in order; a missing name raises, listing the available ones."""
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"{user} needs {missing}; batch fields and outputs: {sorted(values)}")
    return [values[name] for name in names]


def _merge(scores, name, value):
    """Add a metric's value to scores: a number under `name`, a dict under its keys."""
    for key, v in (value.items() if isinstance(value, dict) else [(name, value)]):
        if key in scores:
            raise ValueError(f"metric name {key!r} is used twice")
        scores[key] = v


def _describe(metric): # TODO do we need these helper functions, can we do it in place/move to utils those thatare reusable anywhere else potentially? 
    """A Metric as plain values, for config.json."""
    info = {"fn": _name(metric.fn), "inputs": metric.inputs, "mode": metric.mode}
    return {**info, "per_batch": _name(metric.per_batch)} if metric.per_batch else info


def _to_cpu(tensor):
    """Detached CPU copy, safe to write while training continues."""
    return tensor.detach().to("cpu", copy=True)


def _save_atomic(obj, paths):
    """torch.save via a temp file and rename, so a crash keeps the previous file."""
    for path in paths:
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
