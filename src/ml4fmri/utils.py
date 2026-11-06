"""
Helpers shared across the package: named values, checkpoint and log files, resources.
"""

import csv
import inspect
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
import torch
from accelerate.utils import recursively_apply
from omegaconf import OmegaConf


def name_of(obj):
    """Return a readable name for a function, method or object's class."""
    return getattr(obj, "__qualname__", type(obj).__name__)


def arg_names(fn):
    """List the names of a function's required positional arguments."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    params = inspect.signature(fn).parameters.values()
    return [p.name for p in params if p.kind in kinds and p.default is p.empty]


def pick(values, names, user):
    """Pick values by name, in order; a missing name raises, listing the available ones."""
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"{user} needs {missing}; available: {sorted(values)}")
    return [values[name] for name in names]


class CheckpointWriter:
    """Checkpoint files saved in a background thread, one write at a time; only when `active`."""

    def __init__(self, directory, active=True):
        self.directory, self.active = directory, active
        self.executor, self.job = ThreadPoolExecutor(max_workers=1), None
        if active:
            os.makedirs(directory, exist_ok=True)

    def path(self, name):
        """Return the path of checkpoint `name`."""
        return os.path.join(self.directory, f"{name}.pt")

    def save(self, checkpoint, names):
        """Copy `checkpoint` to CPU now, then save it as each of `names` in the background."""
        if self.active:
            self.wait()  # keeps one snapshot in memory; raises the previous write's error
            snapshot = recursively_apply(lambda t: t.detach().to("cpu", copy=True), checkpoint)
            self.job = self.executor.submit(self._write, snapshot, [self.path(n) for n in names])

    def wait(self):
        """Wait for the pending write; raise its error if it failed."""
        if self.job is not None:
            self.job.result()

    def remove(self, name):
        """Delete checkpoint `name` if it exists."""
        if self.active and os.path.exists(self.path(name)):
            os.remove(self.path(name))

    @staticmethod
    def _write(snapshot, paths):
        """Save via a temp file and a rename, so a crash keeps the previous file."""
        for path in paths:
            torch.save(snapshot, path + ".tmp")
            os.replace(path + ".tmp", path)


class RunLog:
    """A run's text files, written only when `active`: log.txt, epochs.csv, JSON and YAML."""

    def __init__(self, logdir, active=True, verbose=True):
        self.logdir, self.active, self.verbose, self.rows = logdir, active, verbose, 0
        if active:
            os.makedirs(logdir, exist_ok=True)
            open(os.path.join(logdir, "log.txt"), "w").close()

    def line(self, message):
        """Add a timestamped line to log.txt, and print it when verbose."""
        if self.active:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
            with open(os.path.join(self.logdir, "log.txt"), "a") as handle:
                handle.write(line + "\n")
            if self.verbose:
                print(line, flush=True)

    def row(self, row):
        """Add a row to epochs.csv, after a header for the first one."""
        if self.active:
            path = os.path.join(self.logdir, "epochs.csv")
            with open(path, "a" if self.rows else "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not self.rows:
                    writer.writeheader()
                writer.writerow(row)
            self.rows += 1

    def json(self, name, obj):
        """Write `obj` as indented JSON."""
        if self.active:
            with open(os.path.join(self.logdir, name), "w") as handle:
                json.dump(obj, handle, indent=2, default=str)

    def yaml(self, name, config):
        """Write a config (dict or OmegaConf) as YAML."""
        if self.active:
            OmegaConf.save(config, os.path.join(self.logdir, name))


def ram_gb():
    """Measure the resident memory of this process and its children (loader workers), in GB."""
    process, total = psutil.Process(), 0
    for p in [process, *process.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:  # a worker that just exited
            pass
    return total / 1e9


def measure_resources(accelerator, monitor=None):
    """Measure RAM and peak GPU memory (max over processes), GPU use and power (mean)."""
    measured = [ram_gb()]
    if accelerator.device.type == "cuda":
        measured.append(torch.cuda.max_memory_reserved() / 1e9)
        torch.cuda.reset_peak_memory_stats()
    if monitor is not None:
        measured.extend(monitor.pop())

    # combine all processes' values: max for memory, mean for utilization and power
    per_process = accelerator.gather(torch.tensor([measured], device=accelerator.device))
    names = ["ram_gb", "gpu_mem_gb", "gpu_util", "gpu_power_w"]
    return {
        name: round(float(column.max() if name.endswith("_gb") else column.mean()), 2)
        for name, column in zip(names, per_process.cpu().numpy().T)
    }


class GPUMonitor:
    """A background thread sampling a GPU's utilization (%) and power (W) every `interval` s."""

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
        """Return the mean (utilization, power) since the last call; NaN without samples."""
        samples, self.samples = self.samples, []
        return list(np.mean(samples, axis=0)) if samples else [np.nan, np.nan]
