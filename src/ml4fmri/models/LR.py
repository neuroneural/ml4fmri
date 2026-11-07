"""
LR model module.

Logistic regression on the lower triangle of FNC matrices, with scikit-learn. It is fit
directly, not by the Trainer: cvbench merges the training and validation sets for it.

# TODO ignore LR model for now, it's too different from the rest of them, should make things simpler for now. Use it only for solving ties on design decisions that are the same for other architectures but may make integrating skLeanrs LR (not necessarily in this implementation) easier 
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
