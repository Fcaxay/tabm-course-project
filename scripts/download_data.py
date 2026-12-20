"""
Download datasets, prepare splits and write the data card.
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from tabm_project.config import load_config
from tabm_project.data import data_paths, prepare_dataset
from tabm_project.utils import read_json, write_json

LOGGER = logging.getLogger(__name__)


def fetch_openml_metadata(openml_id: int, metadata_dir: Path) -> dict:
    """
    Fetch and persist the OpenML dataset description.

    Args:
        openml_id: Input parameter.
        metadata_dir: Input parameter.

    Returns:
        Dictionary of results.
    """
    metadata_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://api.openml.org/api/v1/json/data/{openml_id}"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)
    write_json(metadata_dir / f"openml_{openml_id}.json", payload)
    return payload


def write_data_card(config: dict) -> None:
    """
    Write ``data/README.md`` from persisted raw data and metadata.

    Args:
        config: Configuration dictionary.
    """
    paths = data_paths(config)
    lines = [
        "# 数据说明",
        "",
        f"数据获取日期：{date.today().isoformat()}",
        "",
        "所有预处理（缺失值填补、分位数变换、类别编码、回归标签标准化统计）",
        "都只在训练集上拟合，再应用到验证集和测试集。固定划分种子为 "
        f"`{config.get('split_seed', 42)}`，划分比例为 64% / 16% / 20%。",
        "",
        "| 数据集 | 来源 | 版本/许可 | 行数 | 特征数 | 任务 "
        "| 缺失值总数 | 划分 (train/val/test) |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    metadata_dir = paths["raw"].parent / "metadata"
    notes: list[str] = []
    for name, dataset_cfg in config["datasets"].items():
        prepared = prepare_dataset(name, config)
        raw_path = paths["raw"] / f"{name}.csv"
        raw = pd.read_csv(raw_path)
        missing = int(raw.isna().sum().sum())
        if raw.dtypes.astype(str).eq("object").any():
            missing += int(
                (raw.select_dtypes(include="object") == "?").sum().sum()
            )
        source = prepared.source or "-"
        version = "-"
        if dataset_cfg.get("loader") == "openml":
            meta_path = (
                metadata_dir / f"openml_{dataset_cfg['openml_id']}.json"
            )
            if meta_path.exists():
                meta = read_json(meta_path).get("data_set_description", {})
                version = (
                    f"{meta.get('version', '-')} / {meta.get('licence', '-')}"
                )
        else:
            version = "scikit-learn / see source page"
        split_sizes = (
            f"{len(prepared.y_train)}/{len(prepared.y_val)}/"
            f"{len(prepared.y_test)}"
        )
        lines.append(
            f"| {name} | {source} | {version} | {len(raw)} | "
            f"{prepared.n_num_features + len(prepared.cat_cardinalities)} | "
            f"{prepared.task_type} | {missing} | {split_sizes} |"
        )
        train_fraction = float(
            dataset_cfg.get("train_subsample_fraction", 1.0)
        )
        val_fraction = float(dataset_cfg.get("val_subsample_fraction", 1.0))
        if train_fraction < 1.0 or val_fraction < 1.0:
            notes.append(
                f"- {name}: train 子采样 {train_fraction:.0%}，"
                f"val 子采样 {val_fraction:.0%}；test 保持完整。"
            )

    lines.extend(
        [
            "",
            "## 原始文件",
            "",
            "- `data/raw/adult.csv`：OpenML dataset 1590（Adult）。",
            "- `data/raw/covertype.csv`：OpenML dataset 1596（Covertype）。",
            "- `data/raw/california.csv`：scikit-learn 的 California Housing。",
            "- `data/metadata/openml_*.json`：OpenML 返回的元数据快照。",
            "",
            "原始数据不提交 Git（见 `.gitignore`）；下载脚本会自动重建。",
            "",
            "## 本地获取说明（网络不稳定时的等价回退）",
            "",
            "- Adult：本地从 OpenML parquet 缓存转换为 CSV，"
            "行数和列名与 OpenML 1590 一致。",
            "- Covertype：本地从 UCI `covtype.data.gz` 转换为 CSV，"
            "54 个特征与 7 类标签与 OpenML 1596 一致。",
            "- California Housing：本地从 StatLib `houses.zip` 的 `cadata.txt` 按",
            "  scikit-learn 的特征定义派生，得到 20,640 行、8 个特征和目标列。",
            "",
            "## 划分",
            "",
            "划分索引保存在 `data/splits/*_seed42.npz`。训练/验证/测试互不重叠，",
            "测试集只在训练结束、模型固定后评估一次；模型选择只使用验证集。",
            "实际使用的（含子采样）索引保存在 `*_used.npz`。",
            "",
            "### 课程规模缩减",
            "",
            *(notes if notes else ["- 无额外子采样。"]),
            "",
            "## 许可与引用",
            "",
            "- Adult、Covertype：OpenML 页面标注的 licence 为 Public；原始来源见 UCI。",
            "- California Housing：通过 scikit-learn 特征定义 / StatLib 原始数据获取；",
            "  版本、许可和使用条款以 scikit-learn 页面及原始来源页面为准。",
            "",
        ]
    )
    (paths["raw"].parent / "README.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    """
    Parse CLI arguments, prepare datasets and write the data card.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = data_paths(config)
    metadata_dir = paths["raw"].parent / "metadata"
    for _name, dataset_cfg in config["datasets"].items():
        if dataset_cfg.get("loader") == "openml":
            fetch_openml_metadata(int(dataset_cfg["openml_id"]), metadata_dir)
    for name in config["datasets"]:
        prepared = prepare_dataset(name, config)
        LOGGER.info(
            "%s: rows train/val/test = %s/%s/%s, n_num=%s, cat=%s",
            name,
            len(prepared.y_train),
            len(prepared.y_val),
            len(prepared.y_test),
            prepared.n_num_features,
            prepared.cat_cardinalities,
        )
    write_data_card(config)
    LOGGER.info("Wrote %s", paths["raw"].parent / "README.md")


if __name__ == "__main__":
    main()
