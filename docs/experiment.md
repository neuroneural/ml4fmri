# The ml4fmri Experiment

An `Experiment` trains and tests one model on each split of a dataset: cross-validation folds, or repeated runs on data that makes its own splits. It is set up by a config, builds what every run needs once, then trains and tests one split at a time; each method also works on its own.
The training loop is the [Trainer](trainer.md)'s; the code is in [`src/ml4fmri/experiment.py`](../src/ml4fmri/experiment.py), the folds in [`splits.py`](../src/ml4fmri/splits.py) and the LR schedules in [`schedulers.py`](../src/ml4fmri/schedulers.py).

```python
from ml4fmri.data import ArrayDataset
from ml4fmri.experiment import Experiment
from ml4fmri.splits import make_splits

dataset = ArrayDataset(make_splits(y, n_folds=10), timeseries=X, label=y)  # X: (samples, time, regions)
config = {
    "model": {"name": "meanMLP", "params": {"input_size": X.shape[2], "output_size": 2}},
    "experiment": {"epochs": 100, "metrics": ["classification"], "logdir": "runs/meanMLP"},
}
experiment = Experiment(config, dataset)
for split_idx, result in experiment.run(devices=[0, 1]):  # one worker per GPU
    print(split_idx, result["tests"][0]["test_auc"])
```

## The dataset

The Experiment reads data only through the dataset, so any source works:

- `splits`: a list of `{part: spec}`, one per run, with parts `train`, `valid` and `test*`; a spec is whatever `loader_for` reads, e.g. sample indices or `("train", run)`;
- `loader_for(spec, batch_size, shuffle, fields)`: a DataLoader of dict batches with those fields and `"index"`; if its dataset has `ids`, they name the samples in predictions.csv, else their positions do;
- `metrics` (optional): `{name: Metric}` that score every model on it.

[`ArrayDataset`](../src/ml4fmri/data.py) holds arrays in memory. A database-backed dataset (e.g. MongoDB) can read its labels once and make its folds with `make_splits`; a generated one (e.g. satellite scenes) can give one split per run.

Subclassing [`Dataset`](../src/ml4fmri/data.py) is optional; it adds:

- `with_splits(splits)`: a copy with other splits, e.g. inner folds for nested cross-validation;
- `report()`: a table of every part's size, a row per split.

## Inputs

The dataset is passed in code. Every other input comes in code or by name in the config, whose defaults are [`config.yaml`](../src/ml4fmri/config.yaml); the config records what was used (the dataset's class included), and an object passed in code wins over a name.

- Required:
  - `dataset`: an object as above;
  - `model=`: a class, or `model.name` and `model.params`; each run builds a fresh model.
- Optional, otherwise derived from the model, the dataset and `config.yaml`:
  - `loss=`: a function of outputs and batch fields, or a class of such losses built per run, or `loss.name`; default: the model's `criterion`;
  - `optimizer=`: a class, or `optimizer.name`; default: AdamW over the model's paper settings;
  - `scheduler=`: a function `(optimizer, total_steps, **params)` returning an LR scheduler stepped every batch, or `scheduler.name`; default: cosine;
  - `metrics=`: `{name: Metric}`, besides the `experiment.metrics` names.

The dataset's and the model's `metrics` join them, e.g. a model's loss terms. A name used twice raises an error, or only a warning when both metrics use the same functions.

In the figure, white boxes on the left are what you pass, teal boxes are methods you call, dashed boxes are built for you and grey ones are files on disk.

![Map of the Experiment. Required inputs (config, dataset, model) and optional ones (loss, optimizer, scheduler, metrics) come in code or by name in config.yaml, and each becomes one piece of the experiment's state; the dataset brings its splits. For each split k, train(k) fits a fresh model with the Trainer and test(k) scores each selection's best weights on the test parts; fit(k) runs both, run repeats fit for every target split, and each run's files land in its folder.](img/experiment_map.svg)

## Methods

| Call | Returns | Writes to `split_NN/` |
|---|---|---|
| `Experiment(config, dataset, model, ...)` | the experiment, set up | nothing |
| `replace(overrides, **inputs)` | a copy with some settings changed, shaped like the config (e.g. `{"optimizer": {"params": {"lr": 1e-3}}}`), or some inputs replaced (e.g. `dataset=`) | nothing |
| `train(split_idx)` | the fitted Trainer | the Trainer's files |
| `test(split_idx, trainer=None)` | `{"tests", "predictions"}` | `tests.csv`, `predictions.csv` |
| `fit(split_idx)` | `test()`'s result, plus history, n_params, minutes | all of the above |
| `run(devices=None)` | `(split_idx, result)` pairs, as runs finish | each run's files |

They come in three layers:

- setup: `Experiment(...)` and `replace(...)`, e.g. for a tuning trial;
- one run, on `dataset.splits[k]`: `fit(k)` is `train(k)` then `test(k, trainer)`; `test(k)` alone re-tests a saved run;
- multiple runs: `run(devices)` fits the splits in `experiment.target_splits` (default: all), in this process or one worker per GPU; separate jobs can each take a share of the splits.

A single train/test experiment is one run: its dataset holds one split.

## Folds

[`make_splits`](../src/ml4fmri/splits.py) makes cross-validation folds of sample indices:

- stratified: every part keeps the `strata` (e.g. labels, or rows of label and site) in proportion across `n_folds`;
- leave one group out: `groups=site, n_folds=None`;
- within some samples: `within=`, e.g. an outer fold's train and valid parts for nested cross-validation; the folds still hold dataset indices.

Every part named `test*` is tested, so a split can carry extra test sets. For nested cross-validation, a copy of the dataset holds the inner folds (the arrays are shared):

```python
from ml4fmri import tune
from ml4fmri.utils import nested

outer = Experiment(config, dataset)
fold = dataset.splits[0]
inner_data = dataset.with_splits(
    make_splits(y, within=np.concatenate([fold["train"], fold["valid"]]), n_folds=5)
)

# pick settings on the inner folds, then train and test outer fold 0 with them
space = {"optimizer.params.lr": {"type": "float", "range": [1e-4, 1e-2], "scale": "log"}}
best = tune(outer.replace(dataset=inner_data), space, trials=9)["best"]
outer.replace(nested(best["params"])).fit(0)
```

## Notes

- A loss or model with `set_epoch(epoch)` gets each epoch before it trains, e.g. a curriculum of loss weights; a reloaded `test(k)` scores with the loss as built.
- `experiment.predictions_csv` lists the values written per test sample to predictions.csv; `[]` writes no file (e.g. per-pixel outputs).
- Without `experiment.logdir`, `fit(k)` works in a temporary folder; `keep_checkpoints: false` deletes the weights after testing, so `test(k)` can't reload them.
- Scikit-learn-style models (e.g. LR) don't train with the Trainer: `sklearn_fit.fit_sklearn(experiment, k)` fits them, as cvbench does.
- Scripts that call `run(devices=...)` need the `if __name__ == "__main__":` guard, as worker processes import the script.
