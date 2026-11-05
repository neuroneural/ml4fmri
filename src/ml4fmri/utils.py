"""
Helpers shared across the package: readable names, checkpoint files, resource monitoring.
"""

import os
import threading

import numpy as np
import psutil
import torch


def name_of(obj):
    """Return a readable name for a function, method or object's class."""
    return getattr(obj, "__qualname__", type(obj).__name__)


def to_cpu(tensor):
    """Copy a tensor to CPU, detached, so it can be saved while training continues."""
    return tensor.detach().to("cpu", copy=True)


def save_atomic(obj, paths):
    """Save obj to each path via a temp file and a rename, so a crash keeps the previous file."""
    for path in paths:
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)


def ram_gb():
    """Measure the resident memory of this process and its children (loader workers), in GB."""
    process, total = psutil.Process(), 0
    for p in [process, *process.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:  # a worker that just exited
            pass
    return total / 1e9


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
