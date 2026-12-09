"""Pipeline step shared by the training notebook and the app. It lives in its
own small module so a saved model can be loaded anywhere this file is present."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MedianModeImputer(BaseEstimator, TransformerMixin):
    """Fills missing values with the column median (numeric) or most frequent
    value (categorical), learned from the training rows only. It sits inside
    every model pipeline, so the fill values never see a test patient."""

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
