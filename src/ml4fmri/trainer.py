"""
Lean trainer: fit on train, track the best epochs on validation sets, log and checkpoint.
Test evaluation happens outside, facilitated by `predict()` (raw outputs) and `evaluate()` (metrics) methods.
"""

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import accelerate
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs, broadcast_object_list, concatenate, recursively_apply,
)

from .metrics import Metric
from .utils import GPUMonitor, name_of, ram_gb, save_atomic, to_cpu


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
    loss : callable or Metric
        Loss function on each batch, taking its inputs by argument name, e.g.
        criterion(logits, label); backpropagated and logged as `<set>_loss`. Pass 
        Metric(fn, inputs) to customize input names for, e.g., cross_entropy(logit, label). # TODO where is cross_entropy function defined? I no longer can see any simple losses for mdoels like meanMLP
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
        self.loss = loss if isinstance(loss, Metric) else Metric(loss)
        self.metrics = metrics or {}
        if self.loss.mode != "mean":
            raise ValueError("the loss is computed per batch: use mode='mean'")

        # names of the model's inputs and outputs
        if not hasattr(model, "INPUTS"):
            raise ValueError("the model needs INPUTS: names of the batch fields forward() takes")
        self.inputs = tuple(model.INPUTS)
        self.outputs = tuple(getattr(model, "OUTPUTS", ("logits",)))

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
        Run the model on any loader and return named values from all processes, as
        {name: numpy array} with one row per dataset index: the `keep` names (default: the
        model's outputs), plus "index". Call it on every process. `selection` first loads
        that selection's best checkpoint; otherwise the current weights are used.

        # TODO what does "Call it on every process." mean? e.g., if I fitted the model on something in python notebook and then I want to test it, do I need to do anything special?
        """
        self._load(selection)
        gather = [*(keep or self.outputs), "index"]
        return self._run_loader(self._prepare_eval_loader(loader), gather=gather, score=False)[1]

    def evaluate(self, loader, selection=None):
        """Compute the loss and metrics on any loader, like for a validation set; see predict().""" #TODO can I run predict, and then feed its outputs to evaluate without refunning the loader? that was my idea for how these function should work, change if its not, it's for metrics computation only.
        self._load(selection)
        return self._score(self._prepare_eval_loader(loader))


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
                self._monitor = GPUMonitor(self.accelerator.device)
            except Exception as error:  # e.g. no nvidia-ml-py; never fail a run for it
                self._log(f"GPU utilization and power not logged: {error}")

    def _score(self, loader, train=False):
        """Compute the loss and metrics of one pass over a loader; see Metric for the modes."""
        gathered_metrics = {name for m in self.metrics.values() if m.mode == "gather" for name in m.inputs} #TODO names here is better called gathered_metrics. we are hitting the style comments again and again, let's revirew the code again. check the variable names, they should not be too general if it's not immidiately clear what is the names going to be without looking at the stuff right of =. besides, review the logic at twisted places, naming logic if good but clear code is even better, maybe clear names won't be as needed
        gather = sorted(gathered_metrics | {"index"}) if gathered_metrics else () # TODO are we always assume that "index" is in the batch? my dataloaders work this way, but I am not sure how good it is to encode it here.
        total_stats, gathered = self._run_loader(loader, train, gather) # TODO reusing variable names is ok btw, if you want to redefine gathered_metrics to gathered here then it's an ok move that doesn't interfere with clarity too much
        n = total_stats["n"].item()

        # turn totals and gathered values into metrics; a dict result adds its keys
        scores = {"loss": (total_stats["loss"] / n).item()}
        for name, metric in self.metrics.items():
            if metric.mode == "mean":
                value = (total_stats["mean"][name] / n).item()
            elif metric.mode == "sum":
                value = metric.fn(total_stats["sum"][name].cpu().numpy())
            else:
                value = metric.fn(*[gathered[k] for k in metric.inputs])
            for key, v in (value.items() if isinstance(value, dict) else [(name, value)]):
                if key in scores:
                    raise ValueError(f"metric name {key!r} is used twice")
                scores[key] = v
        return scores

    def  _run_loader(self, loader, train=False, gather=(), score=True):
        """
        Do one pass over a prepared loader, training if `train`. Return the totals over all
        processes (loss, sample count n, "mean" and "sum" metric terms) when `score`, and
        the values named in `gather` from all processes as numpy, one row per dataset index.
        """
        self.model.train(train)
        total_stats = {"loss": 0.0, "n": 0, "mean": {}, "sum": {}}
        means, sums, to_gather = total_stats["mean"], total_stats["sum"], []

        for batch in loader:
            # run the model and name its outputs, then compute the loss
            with torch.set_grad_enabled(train):
                outputs = self.model(*_pick(batch, self.inputs, "the model")) # TODO going back to the idea of having rename dict, let's think about how to reimplement it. I didn't like the name of it, and I don't like the idea of creating another layer of interconnectedness between modules that matches io names, but we may need it if it can make other things easier.
                if not isinstance(outputs, dict):
                    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
                    if len(outputs) != len(self.outputs):
                        raise ValueError(f"the model returned {len(outputs)} outputs, "
                                         f"but OUTPUTS names {self.outputs}")
                    outputs = dict(zip(self.outputs, outputs))
                if batch.keys() & outputs.keys():
                    raise ValueError(f"outputs {sorted(batch.keys() & outputs.keys())} "
                                     "have the names of batch fields")
                values = {**batch, **outputs}
                loss = self.loss.fn(*_pick(values, self.loss.inputs, "the loss")) if score else None

            # backward and steps when training
            if train:
                self.accelerator.backward(loss)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            # accumulate the loss and metric terms on the device, so batches don't wait on
            # CPU copies or other processes
            values = recursively_apply(torch.Tensor.detach, values)
            if score:
                n = len(_pick(values, ["index"], "the trainer")[0])
                total_stats["loss"] += loss.detach() * n
                total_stats["n"] += n
                for name, metric in self.metrics.items():
                    args = _pick(values, metric.inputs, f"metric {name!r}")
                    if metric.mode == "mean":
                        value = torch.as_tensor(metric.fn(*args), dtype=torch.float32)
                        means[name] = means.get(name, 0) + value.to(loss.device) * n
                    elif metric.mode == "sum":
                        sums[name] = sums.get(name, 0) + metric.per_batch(*args)
            if gather:
                to_gather.append(dict(zip(gather, _pick(values, gather, "gather"))))

        # sum this process's totals over processes
        if score:
            total_stats["n"] = torch.tensor(float(total_stats["n"]), device=self.accelerator.device)
            total_stats = self.accelerator.reduce(total_stats, "sum")
        if not gather:
            return total_stats, None

        # collect all processes' values in one gather; gather needs equal sizes, so each
        # process pads its values, with index -1 marking the padding rows
        gathered = self.accelerator.pad_across_processes(concatenate(to_gather), pad_index=-1)
        gathered = self.accelerator.gather(gathered)

        # keep one row per dataset index, dropping padding and repeated samples
        index = gathered["index"].cpu().numpy()
        _, first = np.unique(index, return_index=True)
        first = first[index[first] >= 0]
        return total_stats, recursively_apply(lambda t: t.cpu().numpy()[first], gathered)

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
                weights = {k: to_cpu(v) for k, v in weights.items()}
                self._write_async(weights, [f"best_{metric}" for metric in improved])
        return improved

    def _prepare_eval_loader(self, loader):
        """Shard an eval loader with no repeated samples; every rank needs a batch."""
        if len(loader) < self.accelerator.num_processes:
            raise ValueError(
                f"an eval loader has {len(loader)} batches for "
                f"{self.accelerator.num_processes} processes; give it smaller batches"
            )
        return self.accelerator.prepare(loader)

    def _plain_model(self):
        """Return the model without its DDP and compile wrappers, so state_dict keys stay clean."""
        return self.accelerator.unwrap_model(self.model, keep_torch_compile=False)

    # ===== Files and logs: rank 0, checkpoints from one background thread =====

    def _load(self, selection): # TODO style comment here. the name is to general, you can load different things, not just selections. are there any other names like this? # TODO overall, review the code and identify pieces of code and logic in the trainer that grew a lot or take a lot of space. I want to compress it a bit and make it leaner
        """Load a selection's best weights from disk, unless already loaded."""
        if selection is not None and selection != self.loaded:
            path = os.path.join(self.logdir, "checkpoints", f"best_{selection}.pt")
            weights = torch.load(path, map_location="cpu", weights_only=True)
            self._plain_model().load_state_dict(weights)
            self.loaded = selection

    def _write_async(self, obj, names):
        """Save `obj` as checkpoints/<name>.pt for each name; one write in flight at a time."""
        if self._job is not None:
            # wait for the previous write: keeps one snapshot in memory, surfaces write errors
            self._job.result()
        paths = [os.path.join(self.logdir, "checkpoints", f"{name}.pt") for name in names]
        self._job = self._writer.submit(save_atomic, obj, paths)

    def _finish(self):
        """Stop the GPU sampler, wait for rank 0's last write, then for every rank."""
        if self._monitor is not None:
            self._monitor.stop.set()
        if self._job is not None:
            self._job.result()
        self.accelerator.wait_for_everyone()

    def _save_last(self, epoch):
        """Save the resume state as last.pt, copied to CPU and written in the background."""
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
            self._write_async(recursively_apply(to_cpu, state), ["last"])

    def _write_config(self):
        """Write config.json: settings, objects, data sizes, processes, versions, `config`."""
        model, optimizer = self._plain_model(), self.optimizer.optimizer
        scheduler = None
        if self.scheduler is not None:
            state = self.scheduler.state_dict()
            scheduler = {"class": name_of(self.scheduler)}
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
                "class": name_of(model),
                "parameters": sum(p.numel() for p in model.parameters()),
                "inputs": self.inputs,
                "outputs": getattr(model, "OUTPUTS", None),
            },
            "optimizer": {"class": name_of(optimizer), **optimizer.defaults},
            "scheduler": scheduler,
            "loss": self.loss.describe(),
            "metrics": {name: metric.describe() for name, metric in self.metrics.items()},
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
        """Add the epoch to epochs.csv and log its losses and selections, marking improvements."""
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
        """Write a line to log.txt on rank 0, and print it when verbose."""
        if self.accelerator.is_main_process:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
            with open(os.path.join(self.logdir, "log.txt"), "a") as handle:
                handle.write(line + "\n")
            if self.verbose:
                print(line, flush=True)

    def _write_json(self, name, obj):
        """Write logdir/<name> as indented JSON, on rank 0."""
        if self.accelerator.is_main_process:
            with open(os.path.join(self.logdir, name), "w") as handle:
                json.dump(obj, handle, indent=2, default=str)

    def _resources(self):
        """Measure RAM and peak GPU memory (max over processes), GPU use and power (mean)."""
        local = [ram_gb()]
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

def _pick(values, names, user):
    """Pick values by name, in order; a missing name raises, listing the available ones."""
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"{user} needs {missing}; batch fields and outputs: {sorted(values)}")
    return [values[name] for name in names]
