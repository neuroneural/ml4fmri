"""
LR model module.

Logistic regression on the lower triangle of FNC matrices, with scikit-learn. It is also the
template for scikit-learn-style models, which cv.fit_fold fits without the Trainer, on the
training and validation sets merged (there are no epochs to select). They hold:
    - BIB: the paper's BibTeX
    - __init__(input_size, output_size, **hyperparameters)
    - predict_proba(timeseries and/or fnc) -> class probabilities: argument names are batch
      fields (see ml4fmri.data)
    - fit(the same inputs, labels) -> self
    - n_params: the number of fitted weights
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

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
    FNC model: [batch_size, input_feature_size, input_feature_size] -> class probabilities.
    """

    def __init__(self, input_size: int, output_size: int, **kwargs):
        """Pass kwargs to sklearn's LogisticRegression (max_iter defaults to 1000 here)."""
        self.model = LogisticRegression(**{"max_iter": 1000, **kwargs})
        self.tril = np.tril_indices(input_size, k=-1)

    def fit(self, fnc, labels):
        self.model.fit(fnc[:, self.tril[0], self.tril[1]], labels)
        return self

    def predict_proba(self, fnc):
        return self.model.predict_proba(fnc[:, self.tril[0], self.tril[1]])

    @property
    def n_params(self):
        """Count the fitted weights."""
        return int(self.model.coef_.size)
