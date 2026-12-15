# 运行环境记录

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11（10.0.26200） |
| Python | 3.12.14 |
| PyTorch | 2.15.0（CPU 构建，`torch.cuda.is_available() == False`） |
| TabM | 0.0.3（官方 PyPI 包） |
| rtdl_num_embeddings | 0.0.12 |
| scikit-learn / numpy / pandas | 1.10.0 / 2.5.5 / 3.1.2 |
| matplotlib / pyyaml / psutil | 3.11.2 / 6.0.5 / 7.2.2 |
| 实际训练设备 | CPU（4 个 torch CPU 线程） |
| GPU 硬件 | NVIDIA GeForce RTX 4060，8188 MiB 显存；驱动 581.80，CUDA 13.0（本实验未使用 GPU） |

## 随机性控制

- 数据划分种子固定为 42，所有模型共用同一划分。
- 每个训练种子（0–4）固定 Python、NumPy、PyTorch 随机种子；
- 开启 `torch.use_deterministic_algorithms(True, warn_only=True)`；
- 数据划分索引见 `data/splits/`；实际使用的子采样索引见 `*_used.npz`。

## 环境锁定

精确版本见仓库根目录的 [`requirements.lock`](../requirements.lock)。本机实际
Python 包版本也记录在每次运行的 `run_info.json` 中。

## nvidia-smi 快照（仅确认硬件存在，本实验未启用 GPU）

```text
NVIDIA-SMI 581.80    Driver Version: 581.80    CUDA Version: 13.0
GPU 0: NVIDIA GeForce RTX 4060, 8188 MiB
```
