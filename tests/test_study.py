"""Check fit label selection and safeguards in the held-out feature effect comparison."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import centered_ale, centered_ice
from iml_feature_effects.study import _splits, select_fit_levels


def test_unrestricted_tree_can_win_without_an_overfit_label():
    validation = pd.DataFrame({
        "model": ["1", "3", "6", "unrestricted"],
        "train_r2": [0.3, 0.6, 0.8, 1.0],
        "validation_r2": [0.2, 0.5, 0.7, 0.8],
    })
    assert select_fit_levels(validation) == {"Underfit": "1", "Good fit": "unrestricted"}
    validation.loc[3, "validation_r2"] = 0.6
    assert select_fit_levels(validation) == {"Underfit": "1", "Good fit": "6", "Overfit": "unrestricted"}


def test_all_measurements_for_a_mix_stay_together_in_every_split():
    groups = pd.Series(np.repeat(np.arange(12), 4))
    dataset = Dataset("mixes", pd.DataFrame({"age": np.tile([3, 7, 14, 28], 12)}), groups, groups)
    development, holdout = _splits(dataset, np.arange(len(groups)), 1, seed=0)[0]
    held_out_groups = set(groups.iloc[holdout])
    for training, validation in _splits(dataset, development, 5, seed=1):
        assert set(groups.iloc[training]).isdisjoint(groups.iloc[validation])
        assert held_out_groups.isdisjoint(groups.iloc[training])
        assert held_out_groups.isdisjoint(groups.iloc[validation])


def test_centered_ice_anchors_every_row_to_the_same_feature_value():
    X = pd.DataFrame({"age": [1, 2, 4, 1, 2, 4], "mix": [0, 0, 0, 1, 1, 1]})
    fitted = LinearRegression().fit(X, 3 * X["age"] + 5 * X["mix"])
    ice = centered_ice(fitted, X, "age", np.array([1, 2, 4]), reference=2)
    np.testing.assert_allclose(ice, np.broadcast_to([-3, 0, 6], (6, 3)), atol=1e-12)


def test_ale_accumulates_local_differences_within_each_bin():
    class InteractionModel(BaseEstimator):
        def predict(self, X):
            return (X["x"] * X["z"]).to_numpy()

    X = pd.DataFrame({"x": [0, 1, 2, 3, 4], "z": [1, 1, 1, 3, 3]})
    grid = np.array([0, 2, 4])
    ale = centered_ale(InteractionModel(), X, "x", grid, reference=2, bins=2)
    np.testing.assert_allclose(ale, [-2, 0, 6])
