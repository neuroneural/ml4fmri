"""
Test tuning on one model, in two steps:
    1. tune its settings on the cross-validation folds of a dataset, e.g. a UKB subset;
    2. cross-validate the tuned and the default settings (or one, --cv-settings) on other
       subjects (--cv-data), to see whether tuning helps on subjects it never saw.

    python scripts/cluster/tune_model.py --model meanMLP \
        --tuning-data assets/tune/ukb_sexes/tuning.npz --cv-data assets/tune/ukb_sexes/remaining.npz

Inputs:
    - data: .npz files with X, the time series (subjects, time points, regions), and y, the
      labels, e.g. from ukb_tuning_subset.py; each model's inputs are built from X (z-scored
      time series, or FNC);
    - search spaces: one per model, in tune_spaces.yaml beside this script.
Best epochs are picked by validation cross-entropy, and tuning ranks settings by test
cross-entropy: not by the model's own loss, whose extra terms (e.g. an L1 penalty) score better
with smaller weights whatever the classification.
Results, beside the data (e.g. in assets/tune/ukb_sexes/):
    - <model>/: tune's files, with the best settings in best.json (see ml4fmri/tune.py), which
      --skip-tuning reads instead of tuning again;
    - remaining_cv/<tuned or default>/<model>/split_NN/: a run per fold of the --cv-data
      subjects (the folder is named after the file); compare the models with
      Report.from_runs("assets/tune/ukb_sexes/remaining_cv/tuned", levels=["model"]).
scripts/cluster/tune_models.sh runs it on SLURM, one array task per model.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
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
from ml4fmri.utils import nested


def main():
    args = parse_arguments()
    devices = [gpu for gpu in range(torch.cuda.device_count())
               for _ in range(args.workers_per_gpu)] or None  # None: in this process
    tuning_dir = os.path.join(os.path.dirname(args.tuning_data), args.model)

    # 1. tune on the tuning data's folds, or read an earlier tuning's best settings
    if args.skip_tuning:
        with open(os.path.join(tuning_dir, "best.json")) as handle:
            best_params = json.load(handle)["best"]["params"]
    else:
        experiment = make_experiment(args.model, args.tuning_data, args.folds, args.set)
        search_space = load_config(args.spaces)[args.model]
        tuning = tune(experiment, search_space, trials=args.trials, halving=args.halving or None,
                      select=("valid_ce", "min"), devices=devices,  # ranks by test_ce
                      save_dir=tuning_dir)
        best_params = tuning["best"]["params"]
    print(f"{args.model}, best settings: {best_params}", flush=True)

    # 2. cross-validate the chosen settings (--cv-settings) on the other subjects
    if args.cv_data:
        experiment = make_experiment(args.model, args.cv_data, args.folds, args.set)
        cv_dir = os.path.splitext(args.cv_data)[0] + "_cv"  # e.g. remaining_cv for remaining.npz
        params_by_settings = {"tuned": best_params, "default": {}}
        for settings in args.cv_settings:
            logdir = os.path.join(cv_dir, settings, args.model)
            params = {**params_by_settings[settings], "experiment.logdir": logdir}
            cv_experiment = experiment.replace(nested(params))
            results = cv_experiment.run(devices)
            tests = pd.DataFrame([row for result in results.values() for row in result["tests"]])
            scores = tests[["test_auc", "test_ce"]].agg(["mean", "std"]).round(3)
            print(f"{args.model}, {settings} settings, {len(tests)} folds:\n{scores}", flush=True)


def make_experiment(model, data_path, folds, changes):
    """Build one model's experiment on the cross-validation folds of an .npz file of X and y."""
    data = np.load(data_path)
    timeseries, labels = data["X"], data["y"]
    inputs = make_inputs(timeseries, input_names(MODELS[model]))
    dataset = ArrayDataset(make_splits(labels, n_folds=folds), **inputs, label=labels)

    # the package defaults, classification metrics and plain cross-entropy as "ce" (the loss
    # without a model's extra terms), which picks best epochs; then the changes (--set)
    experiment = Experiment({
        "model": {"name": model, "params": {"input_size": timeseries.shape[2],
                                            "output_size": len(np.unique(labels))}},
        "experiment": {"metrics": ["classification"], "selection": [["valid_ce", "min"]],
                       "predictions_csv": ["logits", "label"]},  # not BolT's other outputs
    }, dataset, metrics={"ce": Metric(per_batch_fn=cross_entropy)})
    return experiment.replace(OmegaConf.from_dotlist(changes))


def parse_arguments():
    """Read the command line; the module docstring describes the steps."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a model name, e.g. meanMLP")
    parser.add_argument("--tuning-data", required=True,
                        help=".npz file with X and y to tune on; its folder gets the results")
    parser.add_argument("--cv-data", help=".npz file with X and y of other subjects, to "
                                          "cross-validate the tuned and the default settings on")
    parser.add_argument("--cv-settings", nargs="+", choices=["tuned", "default"],
                        default=["tuned", "default"], help="the settings to cross-validate")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="read the best settings of an earlier tuning on --tuning-data")
    parser.add_argument("--folds", type=int, default=5,
                        help="cross-validation folds, for tuning and for --cv-data")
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
    return parser.parse_args()


if __name__ == "__main__":  # spawned workers import this file; only the main process runs it
    main()
