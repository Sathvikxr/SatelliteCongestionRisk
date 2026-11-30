"""Reusable training-only imputation and categorical encoding pipeline."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_preprocessor(training_features: pd.DataFrame) -> ColumnTransformer:
    """Fit preprocessing on training features and safely encode unseen categories."""
    if training_features.empty:
        raise ValueError("Cannot fit preprocessing without training feature rows.")

    numeric_columns = training_features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in training_features.columns if column not in numeric_columns
    ]
    if not numeric_columns and not categorical_columns:
        raise ValueError("No model input features were supplied for preprocessing.")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        )
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def concatenate_sequences(sequences: dict[object, pd.DataFrame]) -> pd.DataFrame:
    """Flatten eligible rows for fitting without adding event IDs as features."""
    if not sequences:
        raise ValueError("Cannot process an empty sequence collection.")
    return pd.concat(list(sequences.values()), ignore_index=True)
