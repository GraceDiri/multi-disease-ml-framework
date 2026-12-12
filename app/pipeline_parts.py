"""Imputer step used by the notebook and the app. Kept in its own file so the saved models load anywhere."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MedianModeImputer(BaseEstimator, TransformerMixin):
    """Median for numeric columns, most frequent value for categorical ones, learned on the training rows only."""

    def __init__(self, categorical=()):
        self.categorical = categorical

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.fill_ = {}
        for c in self.columns_:
            col = X[c].dropna()
            self.fill_[c] = col.mode().iloc[0] if c in self.categorical else col.median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_).copy()
        return X.fillna(self.fill_).astype(float)
