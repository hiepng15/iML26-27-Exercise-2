"""Compare fit and explanation stability using shared splits and an untouched holdout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import centered_ale, centered_ice, feature_grid
from iml_feature_effects.models import mlp_candidates, tree_candidates

FIT_LEVELS = ("Underfit", "Good fit", "Overfit")


@dataclass(frozen=True)
class Explanation:
    model: str
    validation_r2: float
    test_r2: float
    ice: np.ndarray
    pdp: np.ndarray
    ale: np.ndarray
    refit_sd: np.ndarray

    @property
    def stability(self) -> float:
        """Mean pointwise standard deviation across refits, in prediction units."""
        return float(self.refit_sd.mean())


@dataclass(frozen=True)
class StudyResult:
    dataset: str
    feature: str
    reference: float
    grid: np.ndarray
    heldout_values: np.ndarray
    ice_rows: np.ndarray
    validation: pd.DataFrame
    effects: dict[str, dict[str, Explanation]]


def _splits(dataset: Dataset, indices: np.ndarray, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    X = dataset.X.iloc[indices]
    if dataset.groups is None:
        splitter = ShuffleSplit(n_splits=count, test_size=0.25, random_state=seed)
        return [(indices[train], indices[heldout]) for train, heldout in splitter.split(X)]
    splitter = GroupShuffleSplit(n_splits=count, test_size=0.25, random_state=seed)
    return [(indices[train], indices[heldout]) for train, heldout in splitter.split(X, groups=dataset.groups.iloc[indices])]


def select_fit_levels(validation: pd.DataFrame) -> dict[str, str]:
    """Select fit levels by mean scores, with candidates ordered by increasing flexibility."""
    means = validation.groupby("model", sort=False)[["train_r2", "validation_r2"]].mean()
    best = means["validation_r2"].idxmax()
    if means.at[best, "validation_r2"] <= 0:
        return {}
    levels = {"Good fit": best}
    best_index = means.index.get_loc(best)
    underfit = means.iloc[:best_index]
    underfit = underfit[
        (underfit["validation_r2"] < means.at[best, "validation_r2"])
        & (underfit["train_r2"] < means.at[best, "train_r2"])
    ]
    if not underfit.empty:
        levels["Underfit"] = underfit.index[0]
    overfit = means.iloc[best_index + 1 :]
    overfit = overfit[
        (overfit["validation_r2"] < means.at[best, "validation_r2"])
        & (overfit["train_r2"] > means.at[best, "train_r2"])
    ]
    if not overfit.empty:
        levels["Overfit"] = overfit.index[-1]
    return levels


def _validate(
    dataset: Dataset, candidates: dict[str, BaseEstimator], splits: list[tuple[np.ndarray, np.ndarray]], family: str
) -> tuple[pd.DataFrame, dict[str, list[BaseEstimator]]]:
    records, refits = [], {}
    for model, estimator in candidates.items():
        refits[model] = []
        for split, (train, validation) in enumerate(splits, start=1):
            fitted = clone(estimator).fit(dataset.X.iloc[train], dataset.y.iloc[train])
            refits[model].append(fitted)
            records.append({
                "dataset": dataset.name,
                "family": family,
                "model": model,
                "split": split,
                "train_r2": fitted.score(dataset.X.iloc[train], dataset.y.iloc[train]),
                "validation_r2": fitted.score(dataset.X.iloc[validation], dataset.y.iloc[validation]),
            })
    return pd.DataFrame(records), refits


def run_study(
    dataset: Dataset, feature: str, reference: float | None = None,
    *, seed: int = 0, repeats: int = 5, include_mlp: bool = False,
) -> StudyResult:
    """Select models on development splits, then compare explanations on fixed held-out rows."""
    if repeats < 2:
        raise ValueError("At least two validation splits are required to estimate stability.")
    development, holdout = _splits(dataset, np.arange(len(dataset.X)), 1, seed)[0]
    splits = _splits(dataset, development, repeats, seed + 1)
    X_holdout, y_holdout = dataset.X.iloc[holdout], dataset.y.iloc[holdout]
    if reference is None:
        reference = float(dataset.X.iloc[development][feature].median())
    grid = np.union1d(feature_grid(X_holdout[feature]), [reference])

    families = {"Tree": tree_candidates(seed)}
    if include_mlp:
        families["MLP"] = mlp_candidates(seed)

    validation_tables = []
    effects = {}
    for family, candidates in families.items():
        validation, refits = _validate(dataset, candidates, splits, family)
        validation_tables.append(validation)
        mean_validation = validation.groupby("model")["validation_r2"].mean()
        effects[family] = {}
        for level, model in select_fit_levels(validation).items():
            fitted = clone(candidates[model]).fit(dataset.X.iloc[development], dataset.y.iloc[development])
            ice = centered_ice(fitted, X_holdout, feature, grid, reference)
            refit_pdps = [centered_ice(refit, X_holdout, feature, grid, reference).mean(axis=0) for refit in refits[model]]
            effects[family][level] = Explanation(
                model=model,
                validation_r2=mean_validation[model],
                test_r2=fitted.score(X_holdout, y_holdout),
                ice=ice,
                pdp=ice.mean(axis=0),
                ale=centered_ale(fitted, X_holdout, feature, grid, reference),
                refit_sd=np.std(refit_pdps, axis=0, ddof=1),
            )

    ice_rows = np.random.default_rng(seed).choice(len(holdout), size=min(25, len(holdout)), replace=False)
    return StudyResult(
        dataset.name, feature, reference, grid, X_holdout[feature].to_numpy(), ice_rows,
        pd.concat(validation_tables, ignore_index=True), effects,
    )
