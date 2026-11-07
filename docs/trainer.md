# The ml4fmri Trainer

The trainer runs the training loop, it is designed to be agnostic to the training task. You hand it:

- a model,
- loaders of named batches,
- a loss and metrics.

It trains, scores every epoch, keeps the best weights and writes a run folder.
The code is in [`src/ml4fmri/trainer.py`](../src/ml4fmri/trainer.py).

## How batch is generated and handled

Every part (dataloader+batch sampler, model, loss and metrics) talks using field names:

- the loader yields a dict of input data (e.g., `timeseries`, prediction `label` and sample `index` (dataset IDs));
- the model takes the fields named by its `forward` arguments, e.g. `forward(self, timeseries)`;
- `forward` returns a dict, e.g. `{"logits": ...}`, whose keys join the batch;
- the loss and metrics pick their arguments by name.

A name that isn't there stops the run with an error that lists the names that are.
In the figure, solid boxes are what you pass to the Trainer; dashed boxes are derived from them for every batch.

![A loader yields a batch of named fields. The model takes the fields named by its forward's arguments and returns a dict, whose keys join the batch; the loss and metrics read logits and label from the batch by name. Loaders, model, loss and metrics are Trainer arguments; the batch and the batch with outputs are derived for every batch.](img/trainer_batch.svg)

## What `fit()` does

![fit() writes config.yaml, then each epoch runs a train pass and, optionally, the validation passes, combines results across GPUs, saves the weights of any new best, logs the epoch to epochs.csv and log.txt, and optionally stops early. At the end it writes summary.json and returns the report.](img/trainer_fit.svg)

Each epoch:

- trains once and scores every validation set, if any (without one, the best epoch is the last);
- saves the weights of any new best epoch, for each selection;
- records a row in `epochs.csv` and a line in `log.txt`;
- stops early if `patience` is set and no selection improved for that many epochs.

Every GPU runs the same code on its share of batches. Their results are combined before the row is written; only one process writes files.

## Three ways a metric adds up

A `Metric` wraps a function and says how to combine it over batches and GPUs:

| Mode | On each batch | At the end of a pass | Use it for |
|---|---|---|---|
| `mean` | `fn(inputs)` gives a number | average, weighted by batch size | accuracy, MSE |
| `gather` | keep the inputs | `fn` on all samples at once | AUC, any exact score |
| `sum` | `per_batch(inputs)` counts | `fn` on the total counts | IoU from a confusion matrix |

## Minimal use

A minimal run needs:

- a model whose `forward` takes batch fields by argument name and returns a dict;
- a train loader of dict batches, each with an `index` field;
- a loss whose arguments name outputs and fields, e.g. `criterion(logits, label)`;
- an optimizer and the number of epochs.

Usually you also pass:

- validation loaders, to select the best epochs and stop early;
- metrics, as `{name: Metric}`;
- a `logdir` for the run folder, a scheduler (`scheduler_fn`) and a `config` to save.

Model and dataset modules offer their metrics and loss; typically all you need is to pass them in the trainer.

Once training is complete, the trainer can be used to test trained models:

- `predict` runs the model once and returns named values;
- `evaluate` scores those values without running the model again.

```python
trainer = Trainer(
    model, train_loader, valid_loader,    # forward(timeseries) -> {"logits": ...}
    loss=model.criterion,                 # criterion(logits, label)
    metrics={"classification": Metric(classification, mode="gather")},
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    epochs=100,
    config=cfg,                           # saved as config.yaml
)
report = trainer.fit()                    # best epoch per selection
values = trainer.predict(test_loader, selection="valid_loss")
scores = trainer.evaluate(values)         # {"loss": ..., "auc": ..., ...}
```
