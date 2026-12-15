# 架构说明

## 数据流

1. `tabm_project.data.prepare_dataset`
   - 下载/读取 `data/raw/*.csv`；
   - 生成固定 split 索引 `data/splits/*_seed42.npz`；
   - 在训练集上拟合 `SimpleImputer`、`QuantileTransformer` 和类别映射；
   - 把预处理后的数组缓存到 `data/processed/`。
2. `tabm_project.train.train_torch_model`
   - 创建 MLP 或官方 `TabM`；
   - 使用 AdamW、批量打乱、梯度裁剪和验证集早停；
   - 保存最佳权重。
3. `tabm_project.evaluate`
   - 对验证/测试集分批预测；
   - 分类：先对每个成员做 softmax，再平均概率；
   - 回归：先反标准化，再平均成员预测。
4. `tabm_project.metrics`
   - 计算 Accuracy、Macro-F1、ROC-AUC、LogLoss、ECE；
   - 计算 RMSE、MAE、R²；
   - 计算成员准确率、成员间分歧/误差相关、预测方差。
5. `tabm_project.experiment`
   - 把配置、指标、历史曲线、预测和运行环境写入 `results/raw/` 与 `artifacts/`。

## 模块职责

| 模块 | 职责 |
|---|---|
| `data.py` | 下载、数据划分、无泄漏预处理、缓存 |
| `model.py` | MLP 基线、官方 TabM 工厂 |
| `train.py` | 神经模型早停训练、HGB/Dummy 基线 |
| `evaluate.py` | 批预测、验证集打分、测试评估 |
| `metrics.py` | 指标与成员分析 |
| `experiment.py` | 单次实验编排、持久化与版本记录 |
| `cli.py` | 下载、准备、单次运行、全矩阵运行 |

## 关键设计

- 预处理的状态只在训练集上拟合，测试信息不参与训练。
- 测试集只在最佳模型确定后评估一次，不用于早停或调参。
- 所有主表由 `scripts/aggregate_results.py` 从 `metrics.json` 生成。
- 所有图由 `scripts/make_figures.py` 从汇总表或预测文件生成。
