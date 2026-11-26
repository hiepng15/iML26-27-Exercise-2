"""Load tabular regression datasets for the feature effects experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular regression dataset.

    :param name: Human-readable dataset name, used in result tables and plots.
    :param X: Numeric feature matrix. Models handle missing values during fitting.
    :param y: Target vector.
    :param groups: Rows that must stay together when splitting this dataset, if applicable.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def load_bike_sharing(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load the hourly Bike Sharing Demand dataset from OpenML (data id 42712).

    The target is the number of rented bikes per hour. The download is cached in ``data_home``, so
    network access is only needed on the first call.

    :param data_home: Cache directory for the download, relative paths are resolved against the
        current working directory.
    :return: The preprocessed Bike Sharing dataset.
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff", data_home=data_home)
    # This OpenML version already excludes ``casual`` and ``registered``, which sum to the target.
    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float)
    y = bunch.target.astype(float).rename("count")
    return Dataset(name="bike_sharing", X=X.astype(float), y=y)


def _load_uci_csv(data_home: str | Path, filename: str, dataset_id: int) -> pd.DataFrame:
    path = Path(data_home) / filename
    if not path.is_file():
        url = f"https://archive.ics.uci.edu/static/public/{dataset_id}/data.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as response:
            contents = response.read()
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(contents)
        try:
            Path(temporary.name).replace(path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    return pd.read_csv(path)


def load_concrete(data_home: str | Path = DATA_HOME) -> Dataset:
    """Predict compressive strength in MPa, grouping samples with the same ingredients."""
    data = _load_uci_csv(data_home, "concrete.csv", 165)
    y = data.pop("Concrete compressive strength")
    ingredients = data.columns.drop("Age").tolist()
    return Dataset("Concrete Strength", data, y, data.groupby(ingredients, sort=False).ngroup())


def load_auto_mpg(data_home: str | Path = DATA_HOME) -> Dataset:
    """Predict city-cycle fuel economy using seven predictors, including nominal origin."""
    data = _load_uci_csv(data_home, "auto_mpg.csv", 9)
    y = data.pop("mpg")
    X = data.drop(columns="car_name")
    # UCI defines origin as a three-level category. Use its declared levels in every split.
    X["origin"] = pd.Categorical(X["origin"], categories=[1, 2, 3])
    return Dataset("Auto MPG", pd.get_dummies(X, columns=["origin"], dtype=float), y)
