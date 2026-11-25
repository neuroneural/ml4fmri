"""
Check the Trainer on several GPUs at once: one fit split across processes, one per GPU
(DDP: PyTorch's distributed data parallel training, which accelerate sets up).

Launch it with one process per GPU, as scripts/cluster/check_gpus.sh does:
    accelerate launch --multi_gpu --num_processes 2 scripts/cluster/check_ddp.py
The main process prints:
    - per model: minutes, test AUC, and whether the predictions hold every test sample once
      (the processes split the test set, then gather their predictions);
    - for a run interrupted before its epoch 3 and continued with fit(resume=True): the
      largest loss difference from the same run without the interruption.
"""

import argparse
import os
import time

import numpy as np
import torch
from accelerate import PartialState

from ml4fmri.cvbench import make_inputs
from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.models import MODELS, input_names, meanMLP
from ml4fmri.schedulers import cosine
from ml4fmri.splits import make_splits
from ml4fmri.trainer import Trainer


class Interrupted(Exception):
    """Stops a run, as a crash or a time limit would."""


def check_models(models, timeseries, labels, args):
    """Fit each model on fold 0 with all processes; print its time, AUC and test rows."""
    for model in models:
        inputs = make_inputs(timeseries, input_names(MODELS[model]))
        dataset = ArrayDataset(make_splits(labels, n_folds=5), **inputs, label=labels)
        config = {
            "model": {"name": model, "params": {"input_size": 53, "output_size": 2}},
            "experiment": {"epochs": args.epochs, "metrics": ["classification"],
                           "logdir": os.path.join(args.out, model),
                           "trainer": {"mixed_precision": args.mixed_precision}},
        }
        started = time.time()
        result = Experiment(config, dataset).fit(0)

        # every test sample predicted once, though each process scored a share
        if PartialState().is_main_process:
            once = sorted(result["predictions"]["sample_id"]) == sorted(dataset.splits[0]["test"])
            print(f"{model}: {(time.time() - started) / 60:.1f} min, test AUC "
                  f"{result['tests'][0]['test_auc']:.3f}, each test sample once: {once}",
                  flush=True)


def check_resume(timeseries, labels, args):
    """Interrupt a run before its epoch 3, resume it, and compare with an uninterrupted run."""
    dataset = ArrayDataset(make_splits(labels, n_folds=5), timeseries=timeseries, label=labels)
    split = dataset.splits[0]

    def interrupt(epoch):  # the model's set_epoch hook, stopping the run
        if epoch == 3:
            raise Interrupted

    def trainer(name, interrupted=False):
        torch.manual_seed(0)
        model = meanMLP(53, 2, dropout=0.0)  # no dropout: its random masks aren't resumed
        if interrupted:
            model.set_epoch = interrupt
        loaders = [dataset.loader_for(split[part], 64, fields=["timeseries", "label"])
                   for part in ("train", "valid")]  # unshuffled, so both runs can agree
        return Trainer(model, *loaders, optimizer=torch.optim.AdamW(model.parameters(), lr=5e-3),
                       loss=model.criterion, epochs=6, scheduler_fn=cosine,
                       mixed_precision=args.mixed_precision, verbose=False,
                       logdir=os.path.join(args.out, name))

    full = trainer("resume_full")
    full.fit()
    first = trainer("resume_run", interrupted=True)
    try:
        first.fit()
    except Interrupted:
        first.writer.wait()  # last.pt is written in the background
        first.accelerator.wait_for_everyone()
    resumed = trainer("resume_run")
    resumed.fit(resume=True)
    if resumed.accelerator.is_main_process:
        gap = max(abs(a[key] - b[key]) for a, b in zip(full.history, resumed.history)
                  for key in ("train_loss", "valid_loss"))
        print(f"resume: epochs {[row['epoch'] for row in resumed.history]}, largest loss "
              f"difference from the uninterrupted run {gap:.1e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["meanMLP", "DICE", "FBNetGen", "BolT"],
                        help="models to fit; DICE needs DDP's find_unused_parameters")
    parser.add_argument("--epochs", type=int, default=10, help="epochs per fit")
    parser.add_argument("--mixed-precision", default="bf16", help="no, fp16 or bf16")
    parser.add_argument("--out", default="assets/checks/ddp", help="the runs' folder")
    args = parser.parse_args()

    # synthetic data, the same in every process: a weak class signal in 5 regions
    rng = np.random.default_rng(0)
    timeseries = rng.normal(size=(600, 140, 53)).astype("float32")
    labels = rng.integers(0, 2, 600)
    timeseries[labels == 1, :, :5] += 0.3

    check_models(args.models, timeseries, labels, args)
    check_resume(timeseries, labels, args)


if __name__ == "__main__":
    main()
