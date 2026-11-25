"""
Hyperparameter tuning on cross-validation folds: Sobol (or random) configs with successive
halving over folds, or Optuna's TPE with pruning (optional: pip install optuna).

The search space maps dotted config keys (see ml4fmri/config.yaml), as cvbench params set
them, to specs:
    model.params.hidden_size: {type: int, range: [32, 512], scale: log}
    model.params.dropout: {type: float, range: [0.0, 0.7], step: 0.05}
    optimizer.params.lr: {type: float, range: [1.0e-5, 1.0e-2], scale: log}
    scheduler.name: {type: choice, values: [null, cosine, onecycle]}  # null: no schedule
    scheduler.params.pct_start: {type: float, range: [0.1, 0.5], when: {scheduler.name: onecycle}}
A `when` param is sampled only under its condition, which must come earlier in the space.

The folds are the splits of the experiment's dataset, e.g. inner folds within an outer
fold's train and valid parts for nested CV (splits.make_splits(within=...)).
A config's score on a fold is its `objective`, a test-part score, at the best valid epoch of
`select`; by default, select's test counterpart, e.g. test_auc for ("valid_auc", "max").
Successive halving scores every config on one fold, keeps the best 1/halving for more
folds, and so on until all folds. A fit that fails, e.g. out of GPU memory, scores NaN.

Results in save_dir:
    tune_meta.json             # settings, space, seed, the experiment's config
    tuning_folds.csv           # trial, fold, params, score, epoch, n_params, minutes: every fit
    tuning_log.csv             # trial, params, folds, mean, sd, se: one row per trial
    best.json                  # best and 1-SE configs, top trials; params as dotted keys
    tuning_params.png          # score against each param
    trials/<trial>/split_NN/   # each fit's Trainer logs
"""

import json
import math
import os
import warnings
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf
from scipy.stats import qmc

from .utils import nested, run_jobs

FIT_COLUMNS = ["score", "epoch", "epochs_run", "n_params", "minutes", "error"]


def load_config(path):
    """Read a YAML tuning config, to call tune(experiment, **load_config(path))."""
    with open(path) as handle:
        return yaml.safe_load(handle)


def tune(
    experiment,
    space,
    trials=32,
    halving=3,
    select=("valid_loss", "min"),
    objective=None,
    sampler="sobol",
    seed=42,
    devices=None,
    save_dir=None,
):
    """
    Tune an experiment's settings over `space` on its dataset's splits, the folds; return
    {"model", "select", "objective", "best", "one_se", "top", "trials", "folds"}.
        - experiment: the Experiment to tune, e.g. on inner folds within an outer fold's
          train and valid parts, for nested cross-validation; trials vary it by replace().
        - space: {dotted config key: spec}, as in the module docstring.
        - trials: the configs to sample; Sobol and random drop duplicates, and a power of 2
          keeps Sobol's points balanced.
        - halving: the halving factor over folds; None fits every trial on every fold.
        - select: (valid column, "min" or "max") picking each fit's best epoch.
        - objective: (test column, "min" or "max") scoring the configs at those epochs;
          default: select's test counterpart, e.g. ("test_auc", "max") for ("valid_auc", "max").
        - sampler: "sobol", "random" or "optuna"; seed seeds it.
        - devices: GPU ids, one worker per GPU; None fits one by one in this process.
    """
    space = {name: _parse(name, spec) for name, spec in space.items()}
    objective, mode = objective or ("test_" + select[0].split("_", 1)[1], select[1])
    sign = 1 if mode == "min" else -1
    folds = len(experiment.dataset.splits)
    budgets = _budgets(folds, halving)

    # tune's settings over the experiment's: best epochs by `select`, scores only
    base = experiment.replace({"experiment": {
        "selection": [list(select)], "predictions_csv": [], "keep_checkpoints": False,
    }})
    model = base.model_cls.__name__
    started = datetime.now()
    out_dir = os.fspath(save_dir or f"tune_{model}_{started:%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "status": "running",
        "ml4fmri_version": version("ml4fmri"),
        "created": started.isoformat(timespec="seconds"),
        "model": model,
        "space": space,
        "trials": trials,
        "folds": folds,
        "halving": halving,
        "budgets": budgets,
        "select": list(select),
        "objective": objective,
        "sampler": sampler,
        "seed": seed,
        "devices": devices,
        "experiment": OmegaConf.to_container(base.config),
    }
    _write_json(out_dir, "tune_meta.json", meta)

    # run (trial, fold) fits; each result goes to tuning_folds.csv as it finishes
    shared = {"experiment": base, "objective": objective, "out_dir": out_dir}
    rows = []

    def evaluate(jobs):
        for (trial, fold, params), result in run_jobs(_tune_job, jobs, shared, devices):
            if "error" in result:
                warnings.warn(f"trial {trial} failed on fold {fold}: {result['error']}")
            rows.append({"trial": trial, "fold": fold, **params, **result})
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tuning_folds.csv"), index=False)

    def mean_score(trial):
        scores = [row["score"] for row in rows if row["trial"] == trial]
        return np.mean(scores) if scores else np.nan

    # Optuna: sample one trial at a time, pruning between budgets
    if sampler == "optuna":
        _run_optuna(space, trials, budgets, halving, mode, seed, evaluate, mean_score)

    # Sobol or random: fit every surviving config per budget, then keep the best 1/halving
    else:
        configs = _sample(space, trials, sampler, seed)
        meta["configs"] = len(configs)
        alive, done = list(range(len(configs))), 0
        for budget in budgets:
            evaluate([(t, f, configs[t]) for t in alive for f in range(done, budget)])
            done = budget
            if budget < folds:
                ranked = sorted(alive, key=lambda t: _rank_key(sign * mean_score(t)))
                alive = ranked[: max(1, math.ceil(len(alive) / halving))]

    # summarize: one row per trial, the best and 1-SE picks, and the plot
    table = _summarize(pd.DataFrame(rows), sign)
    table.to_csv(os.path.join(out_dir, "tuning_log.csv"), index=False)
    complete = table[table["folds"] == folds]
    if complete["mean"].isna().all():
        raise RuntimeError(f"every config failed; see the errors in {out_dir}/tuning_folds.csv")
    best = complete.iloc[0]
    se = best["se"] if pd.notna(best["se"]) else 0.0

    # 1-SE pick: the smallest model within one standard error of the best
    near = complete[sign * complete["mean"] <= sign * best["mean"] + se]
    one_se = near.sort_values(["n_params", "rank"]).iloc[0]

    # each trial's params as sampled: a table row would turn ints into floats
    sampled = {row["trial"]: {k: row[k] for k in space if k in row} for row in rows}

    def pick(row):
        return {
            "trial": int(row["trial"]),
            "params": sampled[int(row["trial"])],
            **{k: _plain(row[k]) for k in ("mean", "sd", "se", "folds", "n_params")},
        }

    report = {
        "model": model,
        "select": list(select),
        "objective": objective,
        "best": pick(best),
        "one_se": pick(one_se),
        "top": [pick(row) for _, row in complete.head(5).iterrows()],
    }
    _write_json(out_dir, "best.json", report)
    _plot(table, space, objective, os.path.join(out_dir, "tuning_params.png"))

    meta.update(status="completed", finished=datetime.now().isoformat(timespec="seconds"))
    _write_json(out_dir, "tune_meta.json", meta)
    return {**report, "trials": table, "folds": pd.DataFrame(rows)}


def _tune_job(job, experiment, objective, out_dir):
    """Fit one trial's config on one fold; module-level so worker processes can run it."""
    trial, fold, params = job
    logdir = os.path.join(out_dir, "trials", f"{trial:03d}")  # its runs go in split_NN
    trial_experiment = experiment.replace(nested({**params, "experiment.logdir": logdir}))

    # a fit that fails, e.g. out of GPU memory, scores NaN, so the search goes on
    try:
        result = trial_experiment.fit(fold)
    except Exception as error:
        return {"score": np.nan, "error": f"{type(error).__name__}: {error}"}

    # no test row when the valid metric was never finite
    test = result["tests"][0] if result["tests"] else {}
    return {
        "score": test.get(objective, np.nan),
        "epoch": test.get("epoch"),
        "epochs_run": test.get("epochs_run"),
        "n_params": result["n_params"],
        "minutes": result["minutes"],
    }


def _budgets(folds, halving):
    """List the folds each rung evaluates: 1, halving, halving^2, ..., then all."""
    budgets, budget = [], 1
    while halving and halving > 1 and budget < folds:
        budgets.append(budget)
        budget *= halving
    return budgets + [folds]


def _parse(name, spec):
    """Check a param spec: type, range or values, log scale, step, when."""
    kind, when = spec.get("type"), spec.get("when", {})
    if kind == "choice":
        return {"type": kind, "values": list(spec["values"]), "when": when}
    if kind not in ("int", "float"):
        raise ValueError(f"{name}: type must be int, float or choice, got {kind!r}")
    cast = int if kind == "int" else float
    low, high = (cast(float(v)) for v in spec["range"])  # YAML reads 1e-5 as a string
    log, step = spec.get("scale", "linear") == "log", spec.get("step")
    if log and step:
        raise ValueError(f"{name}: a log scale takes no step")
    return {"type": kind, "low": low, "high": high, "log": log,
            "step": cast(float(step)) if step else None, "when": when}


def _active(spec, params):
    """Check whether a param's `when` conditions hold for the params sampled so far."""
    return all(
        params.get(key) in (allowed if isinstance(allowed, list) else [allowed])
        for key, allowed in spec["when"].items()
    )


def _value(spec, u):
    """Map u in [0, 1) to a param value: uniform over choices, steps, ints, or the (log) range."""
    if spec["type"] == "choice":
        values = spec["values"]
        return values[min(int(u * len(values)), len(values) - 1)]
    low, high, step = spec["low"], spec["high"], spec["step"]
    if step or (spec["type"] == "int" and not spec["log"]):
        step = step or 1
        n = int((high - low) // step) + 1
        return _clean(low + min(int(u * n), n - 1) * step)
    if spec["log"]:
        value = math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
    else:
        value = low + u * (high - low)
    return int(round(value)) if spec["type"] == "int" else float(value)


def _sample(space, n, sampler, seed):
    """Sample n distinct configs from a scrambled Sobol sequence or uniform random draws."""
    if sampler == "sobol":
        # draw the next power of 2 of Sobol points (scipy warns on other counts), keep the first n
        m = math.ceil(math.log2(max(n, 2)))
        points = qmc.Sobol(len(space), scramble=True, seed=seed).random_base2(m)[:n]
    elif sampler == "random":
        points = np.random.default_rng(seed).random((n, len(space)))
    else:
        raise ValueError(f"sampler must be 'sobol', 'random' or 'optuna', got {sampler!r}")

    configs = {}
    for point in points:
        params = {}
        for (name, spec), u in zip(space.items(), point):
            if _active(spec, params):
                params[name] = _value(spec, u)
        configs.setdefault(json.dumps(params, sort_keys=True), params)
    return list(configs.values())


def _run_optuna(space, trials, budgets, halving, mode, seed, evaluate, mean_score):
    """Run Optuna's TPE, one trial at a time, with successive-halving pruning between budgets."""
    import optuna

    pruner = optuna.pruners.NopPruner()
    if halving and halving > 1:
        pruner = optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=halving)
    study = optuna.create_study(
        direction="minimize" if mode == "min" else "maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=pruner,
    )
    for t in range(trials):
        trial, params, done = study.ask(), {}, 0
        for name, spec in space.items():
            if not _active(spec, params):
                continue
            if spec["type"] == "choice":
                params[name] = trial.suggest_categorical(name, spec["values"])
            elif spec["type"] == "int":
                params[name] = trial.suggest_int(
                    name, spec["low"], spec["high"], step=spec["step"] or 1, log=spec["log"])
            else:
                value = trial.suggest_float(
                    name, spec["low"], spec["high"], step=spec["step"], log=spec["log"])
                params[name] = _clean(value) if spec["step"] else value

        # add folds budget by budget, stopping if pruned
        for budget in budgets:
            evaluate([(t, f, params) for f in range(done, budget)])
            done = budget
            value = mean_score(t)
            trial.report(value, step=budget)
            if budget < budgets[-1] and trial.should_prune():
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                break
        else:
            study.tell(trial, value)


def _summarize(rows, sign):
    """Summarize trials, one row each: params, folds, mean/sd/se of scores; complete, best first."""
    params = [c for c in rows.columns if c not in ["trial", "fold"] + FIT_COLUMNS]
    grouped = rows.groupby("trial")
    table = rows.drop_duplicates("trial").set_index("trial")[params]  # the same in every fold
    table["folds"] = grouped["score"].size()
    table["mean"] = grouped["score"].mean()
    table["sd"] = grouped["score"].std(ddof=1)
    table["se"] = table["sd"] / np.sqrt(table["folds"])
    table["n_params"] = grouped["n_params"].first()
    table["minutes"] = grouped["minutes"].sum()
    table = table.reset_index()

    # rank trials: most folds first, then best mean; NaN ranks last
    order = sorted(
        table.index, key=lambda i: (-table.at[i, "folds"], *_rank_key(sign * table.at[i, "mean"]))
    )
    table = table.loc[order].reset_index(drop=True)
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    return table


def _rank_key(value):
    """Return a sort key that puts NaN last."""
    return (np.isnan(value), value if not np.isnan(value) else 0.0)


def _plot(table, space, objective, path):
    """Plot the mean score against each param, one panel each; log axes for log-scale params."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in space if name in table]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3), squeeze=False)
    for ax, name in zip(axes[0], names):
        # the trials that sampled it; choices by position, so a null choice is plotted too
        spec = space[name]
        rows = table[[_active(spec, row) for _, row in table.iterrows()]]
        if spec["type"] == "choice":
            x = rows[name].map(spec["values"].index)
            ax.set_xticks(range(len(spec["values"])), [str(v) for v in spec["values"]])
        else:
            x = rows[name]
            ax.set_xscale("log" if spec["log"] else "linear")
        points = ax.scatter(x, rows["mean"], c=rows["folds"], cmap="viridis", s=18)
        ax.set_xlabel(name)
    axes[0][0].set_ylabel(f"mean {objective}")
    fig.colorbar(points, ax=axes[0][-1], label="folds")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _clean(value):
    """Round step values to drop float noise, e.g. 0.3 instead of 0.30000000000000004."""
    return round(value, 10) if isinstance(value, float) else value


def _plain(value):
    """Convert numpy scalars to Python ones, for JSON."""
    return value.item() if hasattr(value, "item") else value


def _write_json(out_dir, name, obj):
    with open(os.path.join(out_dir, name), "w") as handle:
        json.dump(obj, handle, indent=2, default=str)
