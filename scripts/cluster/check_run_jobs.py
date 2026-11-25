"""
Check run_jobs on a node with several GPUs: where its workers run, whether two workers can
share a GPU, and how fast the same fits go with more workers.

Run it inside a GPU allocation, e.g. through scripts/cluster/check_gpus.sh. It prints:
    - placement: the GPU each worker sees, which must be one of the job's;
    - sharing: two workers on GPU 0; this fails when the GPU takes one process at a time
      (its "exclusive-process" compute mode, which nvidia-smi shows);
    - speed: minutes for the same 10 fits with 1 worker, 1 per GPU, and 2 or 3 per GPU,
      and the largest test-loss difference from the 1-worker fits.
This process never starts CUDA itself, so it holds no GPU its workers need.
"""

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import torch

from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.splits import make_splits
from ml4fmri.utils import run_jobs


def visible_gpus():
    """List the IDs (UUIDs) of the GPUs this process sees."""
    return [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]


def report_worker(job):
    """Return the process, GPU and CPU threads that a worker runs a job with."""
    torch.ones(1, device="cuda")  # start CUDA in this worker
    time.sleep(2)  # hold the job, so that every worker takes one
    return {
        "pid": os.getpid(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": visible_gpus()[0],
        "threads": torch.get_num_threads(),
    }


def check_placement(devices, job_gpus):
    """Run probe jobs on one worker per entry in `devices`; print where the workers ran."""
    probes = run_jobs(report_worker, range(4 * len(devices)), {}, devices)
    workers = pd.DataFrame([result for _, result in probes]).drop_duplicates("pid")
    print(workers.to_string(index=False))

    # every worker on one of the job's GPUs, and a GPU per distinct id in devices
    outside = sorted(set(workers["gpu"]) - set(job_gpus))
    if outside:
        print(f"FAIL: workers ran on GPUs outside this job: {outside}")
    if len(workers) == len(devices) and workers["gpu"].nunique() != len(set(devices)):
        print(f"FAIL: {len(set(devices))} device ids ran on {workers['gpu'].nunique()} GPUs")


def time_layouts(model, layouts, epochs):
    """Fit 10 folds of synthetic data with each layout of workers; return a row per layout."""
    rng = np.random.default_rng(0)
    timeseries = rng.normal(size=(600, 140, 53)).astype("float32")
    labels = rng.integers(0, 2, 600)
    timeseries[labels == 1, :, :5] += 0.3  # a weak class signal in 5 regions
    dataset = ArrayDataset(make_splits(labels, n_folds=10), timeseries=timeseries, label=labels)
    config = {"model": {"name": model, "params": {"input_size": 53, "output_size": 2}},
              "experiment": {"epochs": epochs, "predictions_csv": []}}
    experiment = Experiment(config, dataset)

    rows = []
    for name, devices in layouts.items():
        started = time.time()
        results = experiment.run(devices=devices)
        rows.append({
            "model": model, "layout": name, "workers": len(devices),
            "minutes": round((time.time() - started) / 60, 2),
            "losses": np.array([results[k]["tests"][0]["test_loss"] for k in sorted(results)]),
        })

    # speed and test losses compared with the 1-worker fits
    table = pd.DataFrame(rows).set_index("layout")
    one_worker = table.loc["1 worker"]
    table["speedup"] = (one_worker["minutes"] / table["minutes"]).round(2)
    table["max_loss_gap"] = [np.abs(losses - one_worker["losses"]).max()
                             for losses in table["losses"]]
    return table.drop(columns="losses").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["meanMLP", "LSTM"],
                        help="models to time: a fast one and a slower one by default")
    parser.add_argument("--epochs", type=int, default=30, help="epochs per fit")
    args = parser.parse_args()

    # the job's GPUs, listed by a child process: CUDA started here would occupy GPU 0
    with mp.get_context("spawn").Pool(1) as pool:
        job_gpus = pool.apply(visible_gpus)
    if not job_gpus:
        raise SystemExit("no GPUs visible: run this inside a GPU allocation")
    gpus = range(len(job_gpus))
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
          f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')}, "
          f"{len(job_gpus)} GPUs, {len(os.sched_getaffinity(0))} CPU cores")

    print("\n== Placement: one worker per GPU")
    check_placement(list(gpus), job_gpus)

    print("\n== Sharing: two workers on GPU 0")
    try:
        check_placement([0, 0], job_gpus)
    except RuntimeError as error:
        print(f"FAIL: two workers can't share GPU 0; check its compute mode\n{error}")

    print("\n== Speed: the same 10 fits with each layout")
    layouts = {
        "1 worker": [0],
        "1 per GPU": list(gpus),
        "2 per GPU": [gpu for gpu in gpus for _ in range(2)],
        "3 per GPU": [gpu for gpu in gpus for _ in range(3)],
    }
    for model in args.models:
        print(time_layouts(model, layouts, args.epochs).to_string(index=False), flush=True)


if __name__ == "__main__":  # spawned processes import this file; only the main one runs it
    main()
