# 数据说明

数据获取日期：2026-12-15

所有预处理（缺失值填补、分位数变换、类别编码、回归标签标准化统计）
都只在训练集上拟合，再应用到验证集和测试集。固定划分种子为 `42`，划分比例为 64% / 16% / 20%。

| 数据集 | 来源 | 版本/许可 | 行数 | 特征数 | 任务 | 缺失值总数 | 划分 (train/val/test) |
|---|---|---|---:|---:|---|---:|---|
| adult | https://www.openml.org/d/1590 | 2 / Public | 48842 | 14 | binclass | 6465 | 31258/7815/9769 |
| covertype | https://www.openml.org/d/1596 | 4 / Public | 581012 | 54 | multiclass | 0 | 37186/9296/116203 |
| california | https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html | scikit-learn / see source page | 20640 | 8 | regression | 0 | 13209/3303/4128 |

## 原始文件

- `data/raw/adult.csv`：OpenML dataset 1590（Adult）。
- `data/raw/covertype.csv`：OpenML dataset 1596（Covertype）。
- `data/raw/california.csv`：scikit-learn 的 California Housing。
- `data/metadata/openml_*.json`：OpenML 返回的元数据快照。

原始数据不提交 Git（见 `.gitignore`）；下载脚本会自动重建。

## 本地获取说明（网络不稳定时的等价回退）

- Adult：本地从 OpenML parquet 缓存转换为 CSV，行数和列名与 OpenML 1590 一致。
- Covertype：本地从 UCI `covtype.data.gz` 转换为 CSV，54 个特征与 7 类标签
  与 OpenML 1596 一致。
- California Housing：本地从 StatLib `houses.zip` 的 `cadata.txt` 按
  scikit-learn 的特征定义派生，得到 20,640 行、8 个特征和目标列。

## 划分

划分索引保存在 `data/splits/*_seed42.npz`。训练/验证/测试互不重叠，
测试集只在训练结束、模型固定后评估一次；模型选择只使用验证集。
实际使用的（含子采样）索引保存在 `*_used.npz`。

### 课程规模缩减

- covertype: train 子采样 10%，val 子采样 10%；test 保持完整。

## 文件完整性

本地保存的原始数据文件大小与 SHA256 见 [checksums.json](checksums.json)（由
[write_data_checksums.py](../scripts/write_data_checksums.py) 生成）。原始文件不提交 Git，
该校验文件用于确认后续重新获取的 CSV 与本实验使用的副本一致。主要文件如下：

| 文件 | 行数 | 字节数 | SHA256 |
|---|---:|---:|---|
| `data/raw/adult.csv` | 48,842 | 5,612,951 | `1b9a499f55c08531a69cfd9ca846a39396c7c29873bf1ed1b70e6060646e9587` |
| `data/raw/covertype.csv` | 581,012 | 75,751,072 | `fe7693c0c2722e2eb2112ec84c180439c8583872db87fbbd848e1ce5a5c3e158` |
| `data/raw/california.csv` | 20,640 | 1,975,539 | `32aeed471dc6c82880efa4372e1b594b92bb4a80f4dc8f0592053c858c8678de` |

California Housing 没有单一的 OpenML 版本号；本实验记录的是 StatLib
`houses.zip` 中的 `cadata.txt` 在 2026-12-15 的获取快照，并按 scikit-learn 的特征定义
派生，其哈希也记录在 `checksums.json`。

## 许可与引用

- Adult、Covertype：OpenML 页面标注的 licence 为 Public；原始来源见 UCI。
- California Housing：通过 scikit-learn 特征定义 / StatLib 原始数据获取；
  版本、许可和使用条款以 scikit-learn 页面及原始来源页面为准。
