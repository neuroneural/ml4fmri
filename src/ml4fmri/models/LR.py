"""
LR model module.

Logistic regression on the lower triangle of FNC matrices, with scikit-learn. It is also the
template for scikit-learn-style models, which Experiment.fit hands to sklearn_fit.py: one fit
on the training set, then every part is scored (there are no epochs to select). They hold:
    - BIB: the paper's BibTeX
    - __init__(input_size, output_size, **hyperparameters)
    - predict(timeseries and/or fnc) -> {"logits": ...}, named outputs as a torch model's
      forward returns them; argument names are batch fields (see ml4fmri.data)
    - fit(the same inputs, label) -> self
    - criterion(...) -> the loss, from outputs and batch fields, as torch models have
    - n_params: the number of fitted weights
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import cross_entropy

BIB = """
@article{logit,
    author = {Joseph Berkson},
    title = {Application of the Logistic Function to Bio-Assay},
    journal = {Journal of the American Statistical Association},
    volume = {39},
    number = {227},
    pages = {357--365},
    year = {1944},
    doi = {10.1080/01621459.1944.10500699},
    URL = {https://doi.org/10.1080/01621459.1944.10500699},
    eprint = {https://doi.org/10.1080/01621459.1944.10500699}
}
"""


class LR:
    """
    FNC model: [batch_size, input_feature_size, input_feature_size] -> class logits.
    """

    def __init__(self, input_size: int, output_size: int, scale: bool = True, **kwargs):
        """
        Standardize each feature on the training set (scale), then fit sklearn's
        LogisticRegression with kwargs over these defaults: max_iter=1000, and C=0.01429 with
        class_weight="balanced", tuned on UK Biobank sex classification (ml4fmri 2.0).
        """
        steps = [StandardScaler()] if scale else []
        self.model = make_pipeline(*steps, LogisticRegression(**{"max_iter": 1000, "C": 0.01429, "class_weight": "balanced", **kwargs}))
        self.tril = np.tril_indices(input_size, k=-1)

    def fit(self, fnc, label):
        self.model.fit(fnc[:, self.tril[0], self.tril[1]], label)
        return self

    def predict(self, fnc):
        """Return the named outputs, {"logits": ...}, whose softmax is predict_proba's."""
        scores = self.model.decision_function(fnc[:, self.tril[0], self.tril[1]])
        if scores.ndim == 1:  # two classes: one score, the logit of class 1 against class 0
            scores = np.stack([np.zeros_like(scores), scores], axis=1)
        return {"logits": scores}

    def criterion(self, logits, label):
        """Compute cross-entropy: LogisticRegression's loss, without its penalty."""
        return cross_entropy(logits, label)

    @property
    def n_params(self):
        """Count the fitted weights."""
        return int(self.model[-1].coef_.size)
