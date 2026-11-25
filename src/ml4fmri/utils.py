"""
Helpers shared across the package:
    - named values and config entries: arg_names, pick, nested, resolve, with_defaults;
    - checkpoint and log files: CheckpointWriter, RunLog;
    - resources: ram_gb, measure_resources, GPUMonitor;
    - jobs, run one by one or in one worker per GPU: run_jobs.
"""

import csv
import importlib
import inspect
import json
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import cloudpickle
import numpy as np
import psutil
import torch
from accelerate.utils import recursively_apply
from omegaconf import OmegaConf


def arg_names(fn):
    """List the names of a function's required positional arguments."""
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    params = inspect.signature(fn).parameters.values()
    return [p.name for p in params if p.kind in kinds and p.default is p.empty]


def pick(values, names, needed_by):
    """
    Pick values from a dictionary in the order given by names; a missing name raises an 
    error, listing the available ones, as do values not in a dict. `needed_by` names the
    caller in that error, e.g. "the model needs ['fnc']".
    """
    if not isinstance(values, Mapping):
        raise TypeError(f"{needed_by} takes values by name, from a dict, "
                        f"not from a {type(values).__name__}")
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"{needed_by} needs {missing}; available: {sorted(values)}")
    return [values[name] for name in names]


def nested(dotted):
    """
    Turn dotted config keys into a nested config, e.g. {"optimizer.params.lr": 1e-3} into
    {"optimizer": {"params": {"lr": 1e-3}}}, as Experiment.replace() takes it.
    """
    config = OmegaConf.create()
    for key, value in dotted.items():
        OmegaConf.update(config, key, value, merge=True)
    return config


def resolve(name, registry, kind, passed=None):
    """
    Return one input of an experiment, passed in code or named in its config, with the name
    its config records for it: (object, name).
        - name: what the config names, e.g. config.model.name: a registry key ("meanMLP"),
          a dotted path ("mypkg.nets.MyNet"), or None;
        - registry: the built-in objects by name, e.g. MODELS; {} when there are none;
        - kind: what it is, for error messages, e.g. "model";
        - passed: the class or function passed in code, e.g. model=MyNet, or None.
    The passed object wins, recorded by its dotted path (e.g. "__main__.MyNet"); else the name
    is looked up in the registry, else imported; with neither, it returns (None, None).
    """
    if passed is not None:
        if not hasattr(passed, "__qualname__"):  # e.g. MyNet(): each run builds its own
            raise TypeError(f"{kind}= takes a class or function, not an object "
                            f"({type(passed).__name__}); set its arguments in {kind}.params")
        return passed, f"{passed.__module__}.{passed.__qualname__}"
    if name is None:
        return None, None
    if name in registry:
        return registry[name], name
    module, _, attribute = str(name).rpartition(".")
    if not module:
        raise KeyError(f"no {kind} named {name!r}; use one of {sorted(registry)} or a dotted path")
    return getattr(importlib.import_module(module), attribute), name


def with_defaults(function, params, kind):
    """
    Return params over the function's simple defaults (numbers, strings, booleans, None), so a
    config shows what gets built. A name the function doesn't take raises, unless it takes
    any (**kwargs).
    """
    parameters = inspect.signature(function).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    unknown = sorted(set(params) - set(parameters))
    if unknown and not takes_any:
        raise ValueError(f"{kind} {function.__name__} takes no params {unknown}")
    simple = (bool, int, float, str, type(None))
    defaults = {
        name: parameter.default for name, parameter in parameters.items()
        if parameter.default is not parameter.empty and isinstance(parameter.default, simple)
    }
    return {**defaults, **params}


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
    """
    A run's text files, written only when `active`: log.txt, epochs.csv, JSON and YAML.
    log.txt starts empty, unless `append` keeps its lines, e.g. for a resumed run.
    """

    def __init__(self, logdir, active=True, verbose=True, append=False):
        self.logdir, self.active, self.verbose, self.rows = logdir, active, verbose, 0
        if active:
            os.makedirs(logdir, exist_ok=True)
            if not append:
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


# ===== Jobs: here one by one, or in one worker process per GPU =====

def run_jobs(function, jobs, shared, devices=None):
    """
    Yield (job, function(job, **shared)) for each job: in this process, or, with `devices`,
    in one spawned worker per GPU id (results then come in completion order). GPU ids count
    the GPUs this process sees, e.g. a SLURM job's: 0 is the first in CUDA_VISIBLE_DEVICES.
    `function` and `shared` reach the workers by value (cloudpickle), so they may hold
    lambdas and classes defined in a script or notebook.
    """
    if not devices:
        for job in jobs:
            yield job, function(job, **shared)
        return
    yield from _run_parallel(function, jobs, shared, devices)


def _run_parallel(function, jobs, shared, devices):
    """Yield (job, result) as workers, one per GPU, finish them."""
    ctx = mp.get_context("spawn")
    todo, done = ctx.Queue(), ctx.Queue()
    jobs = list(jobs)  # read twice: queued, then counted
    for job in jobs:
        todo.put(job)

    # send the function and shared objects by value: plain pickle sends functions and classes
    # by name, which a lambda, or a class defined in a notebook, doesn't have
    payload = cloudpickle.dumps((function, shared))

    # start one worker per device, each seeing only its own GPU, picked among the GPUs this
    # process sees (SLURM may list them by their numbers on the node, e.g. "2,3")
    workers, visible = [], os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else None
    if gpus and max(devices) >= len(gpus):
        raise ValueError(f"devices {devices} ask for more GPUs than the {len(gpus)} this "
                         f"process sees (CUDA_VISIBLE_DEVICES={visible})")
    try:
        for device in devices:
            todo.put(None)  # one stop signal per worker, queued after all jobs
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[device] if gpus else str(device)
            worker = ctx.Process(target=_worker, args=(payload, todo, done))
            worker.start()
            workers.append(worker)
    finally:
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible

    # collect results as workers finish; a dead worker or a failed job stops the run
    try:
        for _ in jobs:
            while True:
                try:
                    job, result, error = done.get(timeout=1)
                    break
                except queue.Empty:  # a worker that died stops the run
                    codes = [worker.exitcode for worker in workers]  # None: still running
                    if any(codes) or None not in codes:
                        raise RuntimeError("workers exited before finishing their jobs: "
                                           f"exit codes {codes}")
            if error is not None:
                raise RuntimeError(f"job {job} failed in its worker:\n{error}")
            yield job, result
    finally:
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()


def _worker(payload, todo, done):
    """Run jobs on the one GPU this process sees, until a stop signal."""
    function, shared = cloudpickle.loads(payload)
    for job in iter(todo.get, None):
        try:
            done.put((job, function(job, **shared), None))
        except Exception:
            done.put((job, None, traceback.format_exc()))
