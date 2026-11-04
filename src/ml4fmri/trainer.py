"""
Lean trainer: fit on train, pick the best valid epochs, test with their weights.

Runs on CPU, one GPU, or several under `accelerate launch` / `torchrun`;
accelerate handles DDP, mixed precision, loader sharding and gathering.
Rank 0 writes everything to `logdir`:
    config.json, log.txt, epochs.csv, summary.json, predictions.csv,
    checkpoints/best_<metric>.pt, checkpoints/last.pt
"""

import os
import time

import torch
from accelerate import Accelerator
from accelerate.utils import concatenate, recursively_apply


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
    train_loader, valid_loader, test_loader : DataLoader
        Unsharded; test_loader is optional. # TODO how about multiple test loaders?
    optimizer : torch.optim.Optimizer
        Built on model.parameters() externally. # TODO catalyst had some weied bug with TPUs that model and optimizer had to be built inside one rank or call or something? can you check it, is our dewsign friendly with it?
    criterion : callable
        (outputs, target) -> scalar loss.
    epochs : int
    logdir : str, optional
        Default: logs/<timestamp>.
    scheduler_fn : callable, optional
        (optimizer, total_steps) -> LR scheduler, stepped every batch. # TODO this comment above about catalyst might also be related here.
    metrics_fn : callable, optional
        (preds, targets) as numpy -> {name: float}; loss is always logged.
    selection : list of (metric, mode)
        Valid metrics that pick best epochs, mode "min" or "max"; each is tested.
    patience : int, optional
        Stop once no selection improved for `patience` epochs; off by default.
    test_every_epoch : bool # TODO wild idea for simplification, le'ts remove test functionality from the trainer alltogether. it shoudl only train and log it properly and return trained model and report, or class object, or something else?, true evalueation should happen outside. additional metrics are thus optional, loss is primary. note, let's add support for multiple validation sets, and selection metrics should be able to be specified per validation set.
        Also log test metrics every epoch; selection never sees them.
    save_predictions : bool
        Write predictions.csv; turn off for dense outputs.
    mixed_precision : str
        "no", "fp16" or "bf16".
    config : dict, optional
        Extra run info for config.json (seeds, data, model params).
    """

    def __init__(
        self,
        model,
        train_loader,
        valid_loader,
        test_loader=None,
        *,
        optimizer,
        criterion,
        epochs: int,
        logdir: str = None,
        scheduler_fn=None,
        metrics_fn=None,
        selection=(("loss", "min"),),
        patience: int = None,
        test_every_epoch: bool = False,
        save_predictions: bool = True,
        mixed_precision: str = "no",
        config: dict = None,
    ):
        self.model = model
        self.loaders = {"train": train_loader, "valid": valid_loader}
        if test_loader is not None:
            self.loaders["test"] = test_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler_fn = scheduler_fn
        self.metrics_fn = metrics_fn

        self.epochs = epochs
        self.logdir = logdir or os.path.join("logs", time.strftime("%Y%m%d_%H%M%S"))
        self.selection = [tuple(s) for s in selection]
        if any(mode not in ("min", "max") for _, mode in self.selection):
            raise ValueError(f"selection modes must be 'min' or 'max', got {self.selection}")
        self.patience = patience
        self.test_every_epoch = test_every_epoch
        self.save_predictions = save_predictions
        self.config = config or {}

        # one state per process: mixed precision can't change later
        self.accelerator = Accelerator(mixed_precision=mixed_precision) # btw, circrna code had support for .compile option. can we add it to the trainer, or should it be done outside? ddp or xla may require redoing it or something.

    def fit(self):
        """Train all epochs (or until early stop), then test each selection's best weights."""
        self._setup()

        for epoch in range(self.epochs):
            start = time.time() 

            # train, then score valid (and test, if asked)
            row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
            row.update(self._run_loader("train")[0])
            row.update(self._run_loader("valid")[0]) # multiple TODO validation sets
            if self.test_every_epoch and "test" in self.loaders:
                row.update(self._run_loader("test")[0])
            row["seconds"] = round(time.time() - start, 1)
            self.history.append(row) 

            # bests, checkpoints and logs
            improved = self._update_bests(row)
            self._save_checkpoints(epoch, improved)
            self._log_epoch(row, improved)

            # early stop: no selection improved for `patience` epochs
            if self.patience and epoch - self.last_improved >= self.patience:
                self._log(f"Early stop at epoch {epoch}, last improved at {self.last_improved}")
                break

        summary = {"epochs_run": len(self.history), "selections": self._test_bests()} # TODO is this resume safe? self.history may not survive unless restored
        self._write_summary(summary)
        return summary

    def _setup(self):
        """Fit objects to the hardware, build the scheduler, reset run state."""
        self.model, self.optimizer, *loaders = self.accelerator.prepare(
            self.model, self.optimizer, *self.loaders.values()
        ) # TODO how does this work? im not familiar with accelerate, you can give me a brief explainer on how it is used
        self.loaders = dict(zip(self.loaders, loaders))

        # built on sharded loaders, outside prepare() which would step it W times
        self.scheduler = None
        if self.scheduler_fn is not None:
            total_steps = self.epochs * len(self.loaders["train"])
            self.scheduler = self.scheduler_fn(self.optimizer, total_steps) # TODO is this enough for arbitrary schedulers? just asking

        # best valid value, epoch and weights per selection
        self.bests = {
            metric: {"value": float("inf") if mode == "min" else -float("inf"), "epoch": None}
            for metric, mode in self.selection
        }
        self.history, self.last_improved, self.started = [], 0, time.time()
        self._write_config()

    def _run_loader(self, name):
        """
        One pass over a loader, training on "train". Returns prefixed metrics and
        (preds, targets, indices) gathered from all ranks as numpy, padding dropped.
        """
        train = name == "train"
        self.model.train(train)
        loss_sum, n_seen, gathered = 0.0, 0, []

        for batch in self.loaders[name]:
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

            # accumulate on device: no host syncs per batch
            preds = outputs[0] if isinstance(outputs, tuple) else outputs
            loss_sum += loss.detach() * len(index)
            n_seen += len(index)
            gathered.append(self.accelerator.gather_for_metrics(
                recursively_apply(torch.Tensor.detach, (preds, target, index))
            ))

        # metrics on all samples, identical on every rank
        loss = self.accelerator.reduce(loss_sum / n_seen, "mean").item()
        preds, targets, indices = recursively_apply(
            lambda t: t.cpu().numpy(), concatenate(gathered)
        )
        metrics = {"loss": loss, **(self.metrics_fn(preds, targets) if self.metrics_fn else {})}
        return {f"{name}_{k}": v for k, v in metrics.items()}, (preds, targets, indices)

    def _update_bests(self, row):
        """Track each selection's best valid epoch; returns the improved metrics."""
        improved = []
        for metric, mode in self.selection:
            sign = 1 if mode == "min" else -1
            value = row[f"valid_{metric}"]
            if sign * value < sign * self.bests[metric]["value"]:  # NaN never improves
                self.bests[metric] = {"value": value, "epoch": row["epoch"]}
                improved.append(metric)

        # one CPU copy of the weights, shared by improved selections
        if improved:
            weights = self.accelerator.unwrap_model(self.model).state_dict() #TODO is it not interfering with the speed? or epoch end is always slowdown anyway?
            weights = {k: v.detach().to("cpu", copy=True) for k, v in weights.items()}
            for metric in improved:
                self.bests[metric]["weights"] = weights
            self.last_improved = row["epoch"]
        return improved

    def _test_bests(self):
        """Test every selection's best weights; selections sharing an epoch share a pass."""
        summary, tested = {}, {}
        for metric, mode in self.selection:
            epoch = self.bests[metric]["epoch"]
            summary[metric] = {"mode": mode, "epoch": epoch}
            if epoch is None:  # never finite, nothing to test
                continue
            valid = {k: v for k, v in self.history[epoch].items() if k.startswith("valid_")}
            summary[metric].update(valid)

            # load the best weights once per distinct epoch
            if "test" in self.loaders:
                if epoch not in tested:
                    weights = self.bests[metric]["weights"]
                    self.accelerator.unwrap_model(self.model).load_state_dict(weights)
                    tested[epoch] = self._run_loader("test")
                metrics, outputs = tested[epoch]
                summary[metric].update(metrics)
                self._write_predictions(metric, *outputs)
        return summary

    # ===== Files and logs: rank 0 writes; empty for now =====

    def _write_config(self):
        """config.json: trainer settings, world size, object classes, and `config`."""

    def _log(self, message):
        """Print on rank 0 and append to log.txt."""

    def _log_epoch(self, row, improved):
        """One console line and one epochs.csv row; marks improved selections."""

    def _save_checkpoints(self, epoch, improved):
        """Atomic writes: last.pt (resume state) every epoch, best_<metric>.pt when improved."""

    def _write_predictions(self, selection, preds, targets, indices):
        """predictions.csv rows keyed by (selection, index); skipped without save_predictions."""

    def _write_summary(self, summary):
        """summary.json: per-selection epoch and metrics, epochs run, minutes, world size."""
