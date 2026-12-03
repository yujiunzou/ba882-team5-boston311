"""Shared preprocessing for Boston 311 CatBoost models."""

import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CatBoostPreprocessor(TransformerMixin, BaseEstimator):

    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if not X.columns.is_unique:
            raise ValueError("Duplicate feature columns")

        self.feature_names_in_ = X.columns.to_numpy(
            dtype=object
        )

        self.n_features_in_ = len(
            self.feature_names_in_
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "feature_names_in_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Feature contract mismatch")

        return (
            X.astype(object)
            .fillna("(unknown)")
            .astype(str)
        )

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "feature_names_in_")

        if input_features is not None:
            if list(input_features) != list(self.feature_names_in_):
                raise ValueError("Feature contract mismatch")

        return self.feature_names_in_.copy()
