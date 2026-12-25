# TabM Course-Scale Reproduction (ICLR 2025)

[![CI](https://github.com/Fcaxay/tabm-course-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fcaxay/tabm-course-project/actions/workflows/ci.yml)

本项目是《深度学习》期末项目的课程规模复现：在主论文
[TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210)
的官方实现基础上，比较 TabM、普通 MLP 和树模型在三个公开表格数据集上的性能、效率与成员多样性。

> 本仓库是课程规模复现，不是论文完整实验设置的逐位复刻。设置差异见“实验设置与课程缩减”。

## 问题定义与主要功能

- 研究问题：在固定数据划分和相同训练预算下，参数高效的 TabM 集成是否比普通 MLP 和树模型取得更好的验证/测试表现？
- 主方法：官方 `tabm` 包中的 `TabM`（ICLR 2025），k 个成员共享大部分主干参数。
- 基线：同宽度/深度的 MLP、HistGradientBoosting、常数预测。
- 分析：k∈{1,4,8,16} 消融、5 个训练种子、参数量、训练/推理时间、峰值内存、成员分歧与错误相关性。
- 数据集：Adult（OpenML 1590）、Covertype（OpenML 1596）、California Housing。

## 方法概述

TabM 用共享主干 + 低成本成员特定缩放/适配参数，一次并行产生 k 个预测：

- 训练时对 k 个成员的损失取平均，而不是对平均预测计算损失；
- 分类推理时先对每个成员做 softmax，再平均概率；
- 回归推理时平均 k 个回归输出；
- 本项目的 TabM 与 MLP 使用相同的数值/类别预处理、优化器、批大小、最大 epoch 和早停规则，目的是隔离“集成”因素。

## 项目结构

```text
tabm-course-project/
├─ .github/                 # CI 与 PR 模板
├─ configs/                 # 实验配置
├─ data/                    # 数据说明、校验和与本地数据目录（大文件不入库）
├─ notebooks/               # 可选探索；不承载最终核心实现
├─ docs/                    # 架构、实验说明与 Sphinx API 文档
├─ scripts/                 # 下载、汇总、绘图、报告与 PPT 入口
├─ src/tabm_project/        # 正式业务代码
├─ tests/                   # 单元测试与冒烟测试
├─ results/                 # 原始结果、汇总表、运行清单和图表
├─ artifacts/               # 本地权重（gitignore）
├─ paper/                   # 论文式报告与答辩 PPT（生成）
├─ requirements.txt         # 运行依赖
├─ requirements.lock        # 已验证环境的精确锁定版本
├─ setup.py                 # setuptools 打包入口
├─ pyproject.toml
├─ .flake8
├─ .pre-commit-config.yaml
├─ Makefile
├─ .gitignore
├─ LICENSE
└─ README.md
```

## 环境要求

- Python 3.11 或 3.12（本机验证版本见 `results/raw/*/run_info.json`）
- PyTorch 2.x
- 官方包 `tabm>=0.0.3`、`rtdl_num_embeddings>=0.0.12`
- scikit-learn、pandas、numpy、scipy、matplotlib、PyYAML、psutil
- CPU 可完成；有 CUDA GPU 时自动使用（见 `configs/default.yaml` 的 `device`）
- 本机验证环境：Windows 11，Python 3.12.14，PyTorch 2.15.0（CPU 构建），
  tabm 0.0.3，rtdl_num_embeddings 0.0.12，scikit-learn 1.10.0，numpy 2.5.5，
  pandas 3.1.2，matplotlib 3.11.2；实际 device 为 CPU。
- 实验环境精确依赖见 [requirements.lock](requirements.lock)；运行依赖见
  [requirements.txt](requirements.txt)；开发工具见 `pyproject.toml` 的 `dev`
  依赖；硬件、线程和随机性记录见 [environment.md](docs/environment.md)。
- 开发与检查工具：black、isort、flake8、mypy、pre-commit、pytest、ruff。

### 安装

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

> 也可以直接运行 `make install`；开发工具和测试依赖通过 `.[dev]` 安装。

Linux/macOS：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

## 数据准备

数据来源与许可见 [`data/README.md`](data/README.md)。运行：

```powershell
python scripts/download_data.py --config configs/default.yaml
```

这会下载/缓存三个数据集到 `data/raw/`，生成固定划分文件 `data/splits/` 和预处理缓存 `data/processed/`，并写入 `data/README.md`。原始数据和缓存不提交 Git。
本地保存的原始文件大小与 SHA256 见 [`data/checksums.json`](data/checksums.json)；可用 `python scripts/write_data_checksums.py` 生成。

## 快速开始（最小可运行）

```powershell
python -m tabm_project.cli prepare --config configs/smoke.yaml
python -m tabm_project.cli run --config configs/smoke.yaml --dataset adult --model tabm --k 2 --seed 0
```

单次正式实验示例：

```powershell
python -m tabm_project.cli run --config configs/default.yaml --dataset adult --model tabm --k 16 --seed 0
```

## 训练、评估与完整实验矩阵

完整矩阵（3 数据集 × {MLP, HGB, Dummy, TabM k∈{1,4,8,16}} × 5 种子）：

```powershell
python -m tabm_project.cli run-all --config configs/default.yaml
```

每一步都会在 `results/raw/<dataset>/<run_id>/` 保存：

- `config.json`：唯一配置和运行参数；
- `metrics.json`：验证/测试指标、历史曲线、时间、显存、成员分析；
- `run_info.json`：Python/依赖版本、设备、git commit；
- `predictions.npz`：测试集逐样本预测；
- 根目录 `artifacts/` 下的最佳模型（gitignore）。

## 测试与质量检查

```powershell
black --check src tests scripts setup.py docs/conf.py
isort --check-only src tests scripts setup.py docs/conf.py
flake8 --jobs=1 src tests scripts setup.py docs/conf.py
mypy src scripts
ruff check .
ruff format --check .
pytest -q
```

也可以使用 `make lint`、`make format`、`make test`，或安装 pre-commit 后运行
`pre-commit run --all-files`。

文档构建：

```powershell
sphinx-build -b html docs docs/_build
```

目前 16 项测试通过，覆盖数据划分与无泄漏、指标、模型输出形状/梯度、端到端冒烟、配置加载、CLI 参数解析和实验标识/环境版本。

## 主要结果与指标口径

完整逐次结果见 [all_runs.csv](results/summary/all_runs.csv)，均值 ± 标准差见
[main_results.csv](results/summary/main_results.csv)，k 消融见
[tabm_k_ablation.csv](results/summary/tabm_k_ablation.csv)，成员分析见
[member_analysis.csv](results/summary/member_analysis.csv)。关键图在
[results/figures/](results/figures/)。

### 主结果摘要（5 个训练种子的均值）

| 数据集 | 主指标（方向） | MLP | HGB | TabM k=1 | TabM k=4 | TabM k=8 | TabM k=16 |
|---|---|---:|---:|---:|---:|---:|---:|
| Adult | ROC-AUC（越高越好） | 0.9137 ± 0.0007 | **0.9283 ± 0.0003** | 0.9137 ± 0.0005 | 0.9144 ± 0.0011 | 0.9154 ± 0.0003 | 0.9163 ± 0.0005 |
| Covertype | Macro-F1（越高越好） | 0.6212 ± 0.0128 | **0.7062 ± 0.0199** | 0.6338 ± 0.0276 | 0.6350 ± 0.0107 | 0.6282 ± 0.0090 | 0.6101 ± 0.0175 |
| California | RMSE（越低越好） | 51299.4 ± 285.1 | **45296.9 ± 469.4** | 50942.1 ± 291.9 | 50352.4 ± 150.9 | 50273.2 ± 260.0 | 50415.8 ± 179.5 |

说明：上表每个单元格是同设置 5 个种子的均值；逐种子的标准差和更多指标（Accuracy、LogLoss、ECE、MAE、R²、训练/推理时间、参数量、峰值内存）见
[main_results.csv](results/summary/main_results.csv)。

主要观察：

- **Adult**：TabM k=16 的 ROC-AUC（0.9163）比 MLP（0.9137）高约 0.0026，但 HGB（0.9283）仍明显更强。
- **Covertype**：HGB 的 Macro-F1（0.7062）最高；在测试集上 TabM 中最高的是 k=4（0.6350），k=16 反而降到 0.6101。ROC-AUC 上 TabM k=1 最高（0.9591），与 HGB（0.9330）呈现不同排序。
- **California**：HGB 的 RMSE（45296.9）最低；在测试集上 TabM 中最高的是 k=8（50273.2），k=16 略回升到 50415.8。
- 上述“测试集上最高”只是结果描述；早停和模型选择只使用验证集，测试集不参与调参或选模。
- **效率**：TabM 训练时间随 k 明显增长。Adult 从 k=1 的约 6.1 秒到 k=16 的约 107.7 秒；Covertype 从 5.2 秒到 63.0 秒；California 从 6.4 秒到 64.3 秒。参数量也从约 2–3 万增到约 3–5 万（见
  [efficiency_vs_k.png](results/figures/efficiency_vs_k.png)）。
- **成员分析**：k=16 的成员正确性/残差相关较高（Adult 约 0.88，Covertype 约 0.81，California 约 0.97），集成相对成员平均的提升较小；这与“成员高度相似、集成收益有限”的解释一致（见
  [member_analysis.png](results/figures/member_analysis.png)）。
- **误差分析**：Covertype 上 TabM k=16 对少数类召回明显低于 HGB（class 4：0.137 vs 0.431；class 5：0.352 vs 0.586）；Adult 正类召回 0.618 vs 0.653；California 高房价 Q4 的 RMSE 最大（TabM 约 77013 vs HGB 约 68595）。见
  [error_analysis.png](results/figures/error_analysis.png)、
  [error_analysis_classification.csv](results/summary/error_analysis_classification.csv) 和
  [error_analysis_regression.csv](results/summary/error_analysis_regression.csv)。

**假设检验（课程规模）**：

- H1（TabM 优于 MLP）：Adult 有很小幅支持；Covertype 的 Macro-F1 上 TabM k≥1 略高于 MLP 但 k=16 下降；California 上 TabM 优于 MLP。整体只能说**部分支持**，且明显受课程规模与树模型基线影响。
- H2（收益来自成员多样性与集成）：成员相关性高、集成提升有限，只得到**部分支持**；不能把任何增益归因于机制。
- H3（k 增大边际递减）：效率随 k 快速上升，性能在 Covertype/California 上并不随 k 单调提高，支持“成本上升、收益递减”；但不能据此断言论文完整设置下的结论。

分类指标：Accuracy、Macro-F1、ROC-AUC（二分类为 positive class，多分类为 macro OvR）、LogLoss、ECE（15 bins）。回归指标：RMSE、MAE、R²。所有指标方向在
[experiments.md](docs/experiments.md) 中说明。

### 复现全部结果

```powershell
python scripts/download_data.py --config configs/default.yaml
python -m tabm_project.cli prepare --config configs/default.yaml
python -m tabm_project.cli run-all --config configs/default.yaml
python scripts/aggregate_results.py --config configs/default.yaml
python scripts/make_figures.py --config configs/default.yaml
python scripts/error_analysis.py --config configs/default.yaml
```

`run-all` 会跳过已有 `metrics.json` 的运行；需要重跑时加 `--force`。

预期输出：`results/raw/**/metrics.json` 共 93 个；`results/summary/main_results.csv` 共 21 行汇总；
`results/figures/` 中共 6 张 PNG（performance_vs_k、efficiency_vs_k、metric_vs_params、
member_analysis、calibration、error_analysis）。实际生成的逐样本预测保存在 `results/raw/**/predictions.npz`，
逐成员预测保存在 TabM k=16 的 `member_preds.npz`（这些大文件不提交 Git）。

## 实验设置与课程缩减

- 固定数据划分：64%/16%/20% train/val/test，划分种子 42，所有方法共用同一划分。
- **Covertype 课程规模子采样**：在固定划分上，训练集和验证集按类别分层各保留 10%（37,186 / 9,296 行），测试集保持完整（116,203 行）；所有模型共用同一子集，详细索引见 `data/splits/*_used.npz`。
- 5 个训练种子：0–4；报告均值 ± 标准差。
- 模型选择：只使用验证集；测试集在整个训练结束后评估一次。
- 预处理：仅用训练集拟合缺失值中位数、分位数变换、类别映射和回归目标标准化统计。
- **网络规模**：MLP 与 TabM 统一为 2 个隐藏层、宽度 128、dropout 0.1（TabM 论文默认是 3×512，本课程规模缩小以适配 CPU 预算）。
- **训练预算**：AdamW，lr 2e-3，weight decay 3e-4；batch size 512（Adult/California）或 1024（Covertype）；max epochs 40 / 60 / 20，早停耐心 8 / 8 / 5。
- 与论文的差异：未启用数值特征嵌入（`num_embeddings=None`）；固定超参数，不做逐模型大规模搜索；Covertype 训练/验证子采样；结果只用于课程规模的相对比较，不能直接等同于论文完整规模数字。

## 项目状态

- 已完成：三个数据集准备、工程代码、93 次课程规模实验、汇总表与图、论文式报告（DOCX/PDF）和答辩 PPT。
- 最终提交版本：tag `v1.1.0`；实验运行对应版本：tag `v0.2.1`。
- GitHub 仓库：<https://github.com/Fcaxay/tabm-course-project>
- 协作记录：`feature/compliance-fixes` 已通过 PR #1 合并到 `main`；`main` 的 CI 通过，工作流见
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml)。

## 报告与答辩材料

- 报告 DOCX：[吴浩骏202425310717-夏文轶202425310718_深度学习期末项目报告.docx](paper/吴浩骏202425310717-夏文轶202425310718_深度学习期末项目报告.docx)
- 报告 PDF：[吴浩骏202425310717-夏文轶202425310718_深度学习期末项目报告.pdf](paper/吴浩骏202425310717-夏文轶202425310718_深度学习期末项目报告.pdf)
- 答辩 PPT：[深度学习期末项目答辩_吴浩骏_夏文轶.pptx](paper/深度学习期末项目答辩_吴浩骏_夏文轶.pptx)
- 生成脚本：[build_report.py](scripts/build_report.py)、[build_ppt.py](scripts/build_ppt.py)

## 团队分工与贡献

- 成员：吴浩骏（202425310717）、夏文轶（202425310718）；专业班级：24计算机科学与技术7班。
- 分工与工作量：吴浩骏主要负责项目统筹、代码实现、实验运行、结果分析与报告整理，工作量占 50%；夏文轶主要负责数据准备、实验复核、图表核对、答辩材料与文档校对，工作量占 50%。两人共同参与最终结果核对与报告定稿。
- 生成式 AI 使用说明：本项目使用生成式 AI 辅助代码编写、调试、数据准备、绘图与文档整理；实验由本地代码运行，测试结果与主要结论由小组成员核验，提交者需对正确性承担责任。

## 已知问题

- 部分网络环境下 OpenML/figshare 下载不稳定；[data/README.md](data/README.md) 记录了本地使用的等价来源。
- 在当前 Windows 沙箱中，sklearn HistGradientBoosting 的 joblib 并行会触发管道权限错误；
  `train_tree_model` 已改为单线程路径（详见 `docs/environment.md` 和代码注释）。
- 93 次实验启动时 Git 尚未初始化，因此 `run_info.json` 的 `git_commit` 为 `null`；训练代码与提交
  `860c505` 一致，之后未修改训练逻辑（见 [results/README.md](results/README.md)）。

## 已知限制、许可证与第三方来源

- TabM 官方实现：https://github.com/yandex-research/tabm ，Apache-2.0。
- 数据集：Adult/Covertype 对应 OpenML 1590/1596（本地网络不稳定时使用等价来源，详见
  [`data/README.md`](data/README.md)）；California Housing 使用 StatLib 原始数据按
  scikit-learn 的特征定义派生。
- 本项目代码：MIT（见 `LICENSE`）。
