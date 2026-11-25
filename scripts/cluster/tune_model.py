"""
Tune one model's settings on the cross-validation folds of a dataset, e.g. the UKB tuning
subset that ukb_tuning_subset.py makes.

    python scripts/cluster/tune_model.py --data assets/tune/ukb_sexes/subset.npz --model meanMLP

scripts/cluster/tune_models.sh runs it on SLURM, one array task per model.
    - data: an .npz file with X, the time series (subjects, time points, regions), and y, the
      labels; each model's inputs are built from X (z-scored time series, or FNC);
    - search spaces: one per model, in tune_spaces.yaml beside this script.
Each fit's best epoch is picked by validation cross-entropy, and settings are ranked by test
cross-entropy: not by the model's own loss, whose extra terms (e.g. an L1 penalty) score better
with smaller weights whatever the classification.
Results go to a folder per model beside the data, e.g. assets/tune/ukb_sexes/meanMLP/: tune's
files, with the best settings in best.json (see ml4fmri/tune.py).
"""

import argparse
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from ml4fmri.cvbench import make_inputs
from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.losses import cross_entropy
from ml4fmri.metrics import Metric
from ml4fmri.models import MODELS, input_names
from ml4fmri.splits import make_splits
from ml4fmri.tune import load_config, tune


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help=".npz file with X and y")
    parser.add_argument("--model", required=True, help="a model name, e.g. meanMLP")
    parser.add_argument("--folds", type=int, default=5, help="cross-validation folds")
    parser.add_argument("--trials", type=int, default=32,
                        help="settings to sample; a power of 2 keeps Sobol points balanced")
    parser.add_argument("--halving", type=int, default=3,
                        help="successive halving factor over folds; 0 fits every trial on all")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config changes for every fit, e.g. experiment.epochs=100")
    parser.add_argument("--spaces", default=os.path.join(os.path.dirname(__file__),
                                                         "tune_spaces.yaml"),
                        help="YAML file of search spaces, one per model")
    args = parser.parse_args()

    # the model's inputs, built from the time series, and the folds
    data = np.load(args.data)
    timeseries, labels = data["X"], data["y"]
    inputs = make_inputs(timeseries, input_names(MODELS[args.model]))
    dataset = ArrayDataset(make_splits(labels, n_folds=args.folds), **inputs, label=labels)

    # the experiment every trial starts from: the package defaults, classification metrics,
    # plain cross-entropy as "ce" (the loss without a model's extra terms) and the --set changes
    experiment = Experiment({
        "model": {"name": args.model, "params": {"input_size": timeseries.shape[2],
                                                 "output_size": len(np.unique(labels))}},
        "experiment": {"metrics": ["classification"]},
    }, dataset, metrics={"ce": Metric(per_batch_fn=cross_entropy)})
    experiment = experiment.replace(OmegaConf.from_dotlist(args.set))

    # the settings to search for this model, from tune_spaces.yaml
    search_space = load_config(args.spaces)[args.model]

    # tune with one worker per GPU (or more), or in this process without GPUs
    devices = [gpu for gpu in range(torch.cuda.device_count()) for _ in range(args.workers_per_gpu)]
    tuning = tune(experiment, search_space, trials=args.trials, halving=args.halving or None,
                  select=("valid_ce", "min"), devices=devices or None,  # ranks by test_ce
                  save_dir=os.path.join(os.path.dirname(args.data), args.model))
    print(f"{args.model}, best: {tuning['best']}", flush=True)


if __name__ == "__main__":  # spawned workers import this file; only the main process runs it
    main()
