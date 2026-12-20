"""
Dataset download, fixed splits and leakage-safe preprocessing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

from tabm_project.utils import read_json, write_json

logger = logging.getLogger(__name__)

OPENML_PAGE = "https://www.openml.org/d/{id}"
CALIFORNIA_PAGE = (
    "https://scikit-learn.org/stable/modules/generated/"
    "sklearn.datasets.fetch_california_housing.html"
)


@dataclass
class PreparedData:
    """
    Preprocessed arrays and metadata for one dataset.
    """

    name: str
    task_type: str
    n_classes: int | None
    n_num_features: int
    cat_cardinalities: list[int]
    x_num_train: np.ndarray
    x_num_val: np.ndarray
    x_num_test: np.ndarray
    x_cat_train: np.ndarray | None
    x_cat_val: np.ndarray | None
    x_cat_test: np.ndarray | None
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    label_mean: float
    label_std: float
    split_seed: int
    source: str = ""


def data_paths(config: dict[str, Any]) -> dict[str, Path]:
    """
    Return configured data directories.

    Args:
        config: Configuration dictionary.

    Returns:
        Dictionary of results.
    """
    data_cfg = config.get("data", {})
    return {
        "raw": Path(data_cfg.get("raw_dir", "data/raw")),
        "processed": Path(data_cfg.get("processed_dir", "data/processed")),
        "splits": Path(data_cfg.get("splits_dir", "data/splits")),
        "cache": Path(data_cfg.get("cache_dir", "data/cache")),
    }


def _encode_target(
    y_raw: pd.Series, task_type: str, n_classes: int | None
) -> np.ndarray:
    """
    Encode labels into the integer / float targets used by the models.

    Args:
        y_raw: Input parameter.
        task_type: Input parameter.
        n_classes: Number of classes.

    Returns:
        Result of the operation.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    if task_type == "regression":
        values = pd.to_numeric(y_raw, errors="raise").to_numpy(
            dtype=np.float32
        )
        if np.isnan(values).any():
            raise ValueError("Regression target contains missing values")
        return values

    text = y_raw.astype(str).str.strip()
    if task_type == "binclass":
        text = text.str.rstrip(".")
        classes = sorted(text.unique())
        if len(classes) != 2:
            raise ValueError(f"Expected two binary classes, got {classes}")
        mapping = {label: index for index, label in enumerate(classes)}
        encoded = text.map(mapping).to_numpy(dtype=np.int64)
        if np.isnan(encoded).any():
            raise ValueError("Binary target contains missing values")
        return encoded

    if task_type == "multiclass":
        numeric = pd.to_numeric(text, errors="coerce")
        if numeric.notna().all():
            values = numeric.astype(np.int64)
            unique = sorted(values.unique().tolist())
            if n_classes is not None and unique == list(
                range(1, n_classes + 1)
            ):
                values = values - 1
            elif n_classes is not None and unique == list(range(n_classes)):
                pass
            else:
                mapping = {label: index for index, label in enumerate(unique)}
                values = values.map(mapping)
            if n_classes is not None and values.max() >= n_classes:
                raise ValueError(
                    f"Multiclass labels exceed n_classes={n_classes}"
                )
            return values.to_numpy(dtype=np.int64)
        classes = sorted(text.unique())
        mapping = {label: index for index, label in enumerate(classes)}
        return text.map(mapping).to_numpy(dtype=np.int64)

    raise ValueError(f"Unknown task type: {task_type}")


def _split_indices(
    y: np.ndarray,
    task_type: str,
    split_seed: int,
    splits_dir: Path,
    dataset_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create or load a fixed 64/16/20 train/val/test split.

    Args:
        y: Second value or tensor.
        task_type: Input parameter.
        split_seed: Input parameter.
        splits_dir: Input parameter.
        dataset_name: Input parameter.

    Returns:
        Tuple of results.
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / f"{dataset_name}_seed{split_seed}.npz"
    if path.exists():
        data = np.load(path)
        return data["train"], data["val"], data["test"]

    indices = np.arange(len(y))
    stratify = y if task_type != "regression" else None
    try:
        trainval, test = train_test_split(
            indices,
            test_size=0.2,
            random_state=split_seed,
            stratify=stratify,
        )
        train, val = train_test_split(
            trainval,
            test_size=0.2,
            random_state=split_seed,
            stratify=y[trainval] if task_type != "regression" else None,
        )
    except ValueError as exc:
        logger.warning(
            "Stratified split failed (%s); using a plain split", exc
        )
        trainval, test = train_test_split(
            indices, test_size=0.2, random_state=split_seed
        )
        train, val = train_test_split(
            trainval, test_size=0.2, random_state=split_seed
        )
    np.savez_compressed(path, train=train, val=val, test=test)
    return train, val, test


def _load_raw_dataframe(
    dataset_name: str,
    dataset_config: dict[str, Any],
    raw_dir: Path,
    cache_dir: Path,
) -> pd.DataFrame:
    """
    Load the raw CSV, downloading it if it is not present.

    Args:
        dataset_name: Input parameter.
        dataset_config: Input parameter.
        raw_dir: Input parameter.
        cache_dir: Input parameter.

    Returns:
        Result of the operation.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{dataset_name}.csv"
    if path.exists():
        return pd.read_csv(path)
    parquet_path = raw_dir / f"{dataset_name}.pq"
    if parquet_path.exists():
        frame = pd.read_parquet(parquet_path)
        frame.to_csv(path, index=False)
        return frame

    loader = dataset_config.get("loader", "openml")
    if loader == "openml":
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(
            data_id=int(dataset_config["openml_id"]),
            as_frame=True,
            parser="auto",
            data_home=str(cache_dir),
        )
        frame = bunch.frame
    elif loader == "sklearn_california_housing":
        from sklearn.datasets import fetch_california_housing

        bunch = fetch_california_housing(
            as_frame=True, data_home=str(cache_dir)
        )
        frame = bunch.frame
    else:
        raise ValueError(f"Unknown loader: {loader}")
    frame.to_csv(path, index=False)
    return frame


def _subsample_indices(
    indices: np.ndarray,
    y: np.ndarray,
    fraction: float,
    seed: int,
    task_type: str,
) -> np.ndarray:
    """
    Take a fixed stratified subset of indices for a reduced budget.

    Args:
        indices: Input parameter.
        y: Second value or tensor.
        fraction: Input parameter.
        seed: Random seed.
        task_type: Input parameter.

    Returns:
        Result of the operation.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    if fraction >= 1.0:
        return indices
    if fraction <= 0.0:
        raise ValueError("Subsample fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    if task_type == "regression":
        size = max(1, int(round(len(indices) * fraction)))
        return np.sort(rng.choice(indices, size=size, replace=False))
    selected = []
    labels = y[indices]
    for label in np.unique(labels):
        label_indices = indices[labels == label]
        size = max(1, int(round(len(label_indices) * fraction)))
        size = min(size, len(label_indices))
        selected.append(rng.choice(label_indices, size=size, replace=False))
    return np.sort(np.concatenate(selected))


def _try_load_cached(
    dataset_name: str,
    dataset_config: dict[str, Any],
    split_seed: int,
    *,
    processed_dir: Path,
    source: str = "",
) -> PreparedData | None:
    """
    Load a processed cache when its metadata matches the current setup.

    Args:
        dataset_name: Input parameter.
        dataset_config: Input parameter.
        split_seed: Input parameter.
        processed_dir: Input parameter.
        source: Input parameter.

    Returns:
        Result of the operation.
    """
    cache_path = processed_dir / f"{dataset_name}_seed{split_seed}.npz"
    meta_path = processed_dir / f"{dataset_name}_seed{split_seed}.json"
    if not (cache_path.exists() and meta_path.exists()):
        return None
    task_type = dataset_config["task_type"]
    n_classes = dataset_config.get("n_classes")
    target_column = dataset_config["target_column"]
    train_fraction = float(dataset_config.get("train_subsample_fraction", 1.0))
    val_fraction = float(dataset_config.get("val_subsample_fraction", 1.0))
    meta = read_json(meta_path)
    if not (
        meta.get("task_type") == task_type
        and meta.get("n_classes") == n_classes
        and meta.get("target_column") == target_column
        and meta.get("split_seed") == split_seed
        and float(meta.get("train_subsample_fraction", 1.0)) == train_fraction
        and float(meta.get("val_subsample_fraction", 1.0)) == val_fraction
    ):
        return None
    arrays = np.load(cache_path)
    has_cat = bool(meta.get("has_cat"))
    return PreparedData(
        name=dataset_name,
        task_type=task_type,
        n_classes=n_classes,
        n_num_features=int(meta["n_num_features"]),
        cat_cardinalities=list(meta.get("cat_cardinalities", [])),
        x_num_train=arrays["x_num_train"],
        x_num_val=arrays["x_num_val"],
        x_num_test=arrays["x_num_test"],
        x_cat_train=arrays["x_cat_train"] if has_cat else None,
        x_cat_val=arrays["x_cat_val"] if has_cat else None,
        x_cat_test=arrays["x_cat_test"] if has_cat else None,
        y_train=arrays["y_train"],
        y_val=arrays["y_val"],
        y_test=arrays["y_test"],
        label_mean=float(meta.get("label_mean", 0.0)),
        label_std=float(meta.get("label_std", 1.0)),
        split_seed=split_seed,
        source=meta.get("source", source),
    )


def prepare_from_frame(
    frame: pd.DataFrame,
    dataset_name: str,
    dataset_config: dict[str, Any],
    split_seed: int,
    *,
    processed_dir: Path,
    splits_dir: Path,
    use_cache: bool = True,
    source: str = "",
) -> PreparedData:
    """
    Preprocess a dataframe, fitting all stateful steps on the training
    split.

    Args:
        frame: Input parameter.
        dataset_name: Input parameter.
        dataset_config: Input parameter.
        split_seed: Input parameter.
        processed_dir: Input parameter.
        splits_dir: Input parameter.
        use_cache: Input parameter.
        source: Input parameter.

    Returns:
        Result of the operation.

    Raises:
        KeyError: If the target column is missing.
        RuntimeError: If categorical data is missing.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / f"{dataset_name}_seed{split_seed}.npz"
    meta_path = processed_dir / f"{dataset_name}_seed{split_seed}.json"
    task_type = dataset_config["task_type"]
    n_classes = dataset_config.get("n_classes")
    target_column = dataset_config["target_column"]
    train_fraction = float(dataset_config.get("train_subsample_fraction", 1.0))
    val_fraction = float(dataset_config.get("val_subsample_fraction", 1.0))

    if use_cache:
        cached = _try_load_cached(
            dataset_name,
            dataset_config,
            split_seed,
            processed_dir=processed_dir,
            source=source,
        )
        if cached is not None:
            return cached

    if target_column not in frame.columns:
        raise KeyError(
            f"Target column {target_column!r} not found in {dataset_name}"
        )

    y = _encode_target(frame[target_column], task_type, n_classes)
    features = frame.drop(columns=[target_column]).copy()
    features = features.replace("?", np.nan)

    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    for column in features.columns:
        dtype = features[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            categorical_columns.append(column)
        elif pd.api.types.is_numeric_dtype(dtype):
            numeric_columns.append(column)
        else:
            categorical_columns.append(column)

    numeric = features[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric_array = numeric.to_numpy(dtype=np.float32)
    if categorical_columns:
        categorical = features[categorical_columns].copy()
        for column in categorical_columns:
            categorical[column] = (
                categorical[column]
                .where(categorical[column].notna(), "__MISSING__")
                .astype(str)
            )
    else:
        categorical = None

    train_idx_full, val_idx_full, test_idx = _split_indices(
        y, task_type, split_seed, splits_dir, dataset_name
    )
    train_idx = _subsample_indices(
        train_idx_full, y, train_fraction, split_seed + 1, task_type
    )
    val_idx = _subsample_indices(
        val_idx_full, y, val_fraction, split_seed + 2, task_type
    )
    np.savez_compressed(
        splits_dir / f"{dataset_name}_seed{split_seed}_used.npz",
        train=train_idx,
        val=val_idx,
        test=test_idx,
    )

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    numeric_imputed = imputer.fit_transform(numeric_array[train_idx])
    numeric_val = imputer.transform(numeric_array[val_idx])
    numeric_test = imputer.transform(numeric_array[test_idx])

    n_quantiles = min(1000, max(10, len(train_idx) // 30))
    n_quantiles = min(n_quantiles, max(1, len(train_idx)))
    quantile = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution="normal",
        subsample=10**9,
        random_state=split_seed,
    )
    numeric_train = quantile.fit_transform(numeric_imputed)
    numeric_val = quantile.transform(numeric_val)
    numeric_test = quantile.transform(numeric_test)
    numeric_train = np.nan_to_num(numeric_train).astype(np.float32)
    numeric_val = np.nan_to_num(numeric_val).astype(np.float32)
    numeric_test = np.nan_to_num(numeric_test).astype(np.float32)

    if categorical is not None:
        cat_codes = []
        cat_cardinalities: list[int] = []
        for column in categorical_columns:
            train_values = categorical[column].iloc[train_idx]
            categories = sorted(train_values.unique().tolist())
            mapping = {value: index for index, value in enumerate(categories)}
            unknown = len(categories)
            codes = (
                categorical[column]
                .map(mapping)
                .fillna(unknown)
                .astype(np.int64)
                .to_numpy()
            )
            cat_codes.append(codes)
            cat_cardinalities.append(len(categories) + 1)
        cat_matrix = np.column_stack(cat_codes)
        x_cat_train = cat_matrix[train_idx]
        x_cat_val = cat_matrix[val_idx]
        x_cat_test = cat_matrix[test_idx]
    else:
        cat_cardinalities = []
        x_cat_train = x_cat_val = x_cat_test = None

    label_mean, label_std = 0.0, 1.0
    if task_type == "regression":
        label_mean = float(np.mean(y[train_idx]))
        label_std = float(np.std(y[train_idx]))
        if label_std == 0.0:
            label_std = 1.0

    prepared = PreparedData(
        name=dataset_name,
        task_type=task_type,
        n_classes=n_classes,
        n_num_features=len(numeric_columns),
        cat_cardinalities=cat_cardinalities,
        x_num_train=numeric_train,
        x_num_val=numeric_val,
        x_num_test=numeric_test,
        x_cat_train=x_cat_train,
        x_cat_val=x_cat_val,
        x_cat_test=x_cat_test,
        y_train=y[train_idx],
        y_val=y[val_idx],
        y_test=y[test_idx],
        label_mean=label_mean,
        label_std=label_std,
        split_seed=split_seed,
        source=source,
    )

    if use_cache:
        payload: dict[str, np.ndarray] = {
            "x_num_train": prepared.x_num_train,
            "x_num_val": prepared.x_num_val,
            "x_num_test": prepared.x_num_test,
            "y_train": prepared.y_train,
            "y_val": prepared.y_val,
            "y_test": prepared.y_test,
        }
        has_cat = x_cat_train is not None
        if has_cat:
            if (
                prepared.x_cat_train is None
                or prepared.x_cat_val is None
                or prepared.x_cat_test is None
            ):
                raise RuntimeError("categorical data is missing")
            payload.update(
                {
                    "x_cat_train": prepared.x_cat_train,
                    "x_cat_val": prepared.x_cat_val,
                    "x_cat_test": prepared.x_cat_test,
                }
            )
        np.savez_compressed(cache_path, **payload)  # type: ignore[arg-type]
        write_json(
            meta_path,
            {
                "name": dataset_name,
                "task_type": task_type,
                "n_classes": n_classes,
                "n_num_features": prepared.n_num_features,
                "cat_cardinalities": cat_cardinalities,
                "has_cat": has_cat,
                "label_mean": label_mean,
                "label_std": label_std,
                "split_seed": split_seed,
                "target_column": target_column,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(test_idx)),
                "train_subsample_fraction": train_fraction,
                "val_subsample_fraction": val_fraction,
                "source": source,
            },
        )
    logger.info(
        "%s: train=%d val=%d test=%d num_features=%d cat_features=%d",
        dataset_name,
        len(train_idx),
        len(val_idx),
        len(test_idx),
        len(numeric_columns),
        len(cat_cardinalities),
    )
    return prepared


def prepare_dataset(dataset_name: str, config: dict[str, Any]) -> PreparedData:
    """
    Download (if needed) and prepare one configured dataset.

    Args:
        dataset_name: Input parameter.
        config: Configuration dictionary.

    Returns:
        Result of the operation.
    """
    dataset_cfg = dict(config["datasets"][dataset_name])
    paths = data_paths(config)
    split_seed = int(config.get("split_seed", 42))
    if dataset_cfg.get("loader") == "openml":
        source = OPENML_PAGE.format(id=dataset_cfg["openml_id"])
    elif dataset_cfg.get("loader") == "sklearn_california_housing":
        source = CALIFORNIA_PAGE
    else:
        source = ""
    cached = _try_load_cached(
        dataset_name,
        dataset_cfg,
        split_seed,
        processed_dir=paths["processed"],
        source=source,
    )
    if cached is not None:
        return cached
    frame = _load_raw_dataframe(
        dataset_name, dataset_cfg, paths["raw"], paths["cache"]
    )
    return prepare_from_frame(
        frame,
        dataset_name,
        dataset_cfg,
        split_seed,
        processed_dir=paths["processed"],
        splits_dir=paths["splits"],
        use_cache=True,
        source=source,
    )


def download_all(config: dict[str, Any]) -> dict[str, int]:
    """
    Download raw data for all configured datasets and return row counts.

    Args:
        config: Configuration dictionary.

    Returns:
        Dictionary of results.
    """
    paths = data_paths(config)
    counts: dict[str, int] = {}
    for name, dataset_cfg in config["datasets"].items():
        frame = _load_raw_dataframe(
            name, dataset_cfg, paths["raw"], paths["cache"]
        )
        counts[name] = len(frame)
    return counts
