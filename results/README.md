# 实验结果说明

- 实验对应的训练/评估代码提交：`860c505`（`chore: initialize TabM course-scale reproduction and results`）。
- 由于 93 次实验在 `git init` 之前启动，`results/raw/**/run_info.json` 中的
  `git_commit` 字段为 `null`。此后训练、数据划分、模型和评估代码未再修改；
  结果生成后只更新了结果汇总脚本、绘图脚本、文档和课程规模说明。
  [run_manifest.csv](run_manifest.csv) 为每个运行统一记录了实验使用的代码版本，
  原始 `run_info.json` 不做事后改写。
- 每个运行的证据：
  - `results/raw/<dataset>/<run_id>/metrics.json`：测试/验证指标、早停历史、训练/推理时间、参数量、内存、成员分析；
  - `config.json`：该次运行的完整配置；
  - `run_info.json`：Python/依赖版本、设备、平台信息；
  - `predictions.npz`：测试集逐样本预测（大文件，不提交 Git）；
  - `member_preds.npz`：TabM k=16 的逐成员预测（大文件，不提交 Git）。
- 汇总表：
  - [run_manifest.csv](run_manifest.csv)：93 次运行与配置、指标、环境文件和代码版本（`860c505` / 实验版本 `v0.2.1`）的映射；
  - [all_runs.csv](summary/all_runs.csv)：93 次运行逐个展开；
  - [main_results.csv](summary/main_results.csv)：按 数据集/模型/k 聚合的均值与标准差；
  - [tabm_k_ablation.csv](summary/tabm_k_ablation.csv)：TabM k 消融；
  - [member_analysis.csv](summary/member_analysis.csv)：成员分析；
  - [error_analysis_classification.csv](summary/error_analysis_classification.csv)：逐类 recall/precision/F1；
  - [error_analysis_regression.csv](summary/error_analysis_regression.csv)：按目标四分位的 RMSE/MAE。
- 图表在 [figures/](figures/)，其中 `error_analysis.png` 展示逐类召回与回归误差。
- 权重保存在被 Git 忽略的 `artifacts/` 目录，仅本地保留。
