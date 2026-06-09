# AMR CIL

面向自动调制识别论文实验的阶段式类别增量学习框架。

当前版本只实现类别增量学习（Class-Incremental Learning, CIL）。数据、场景、
方法和训练引擎相互解耦，后续可在 `src/amr_cil/scenarios/` 中增加域增量或
任务增量场景，而无需重写基线方法与结果记录模块。

## 实验协议

- 使用统一分类空间，推理时不提供任务 ID。
- 当前任务训练集只包含本任务新增调制类别。
- 普通方法不能直接访问旧任务训练数据；旧样本只能来自方法自己的回放缓存。
- 每个阶段包含全部配置 SNR，避免把类别增量与域增量混合。
- 验证集从训练集按“类别 × SNR”固定分层划分。
- 每个任务使用全部已见类别验证准确率选择最佳模型。

首版实现以下方法：

| 方法 | 类型 | 历史数据访问 |
|---|---|---|
| FineTune | 顺序微调下界 | 无 |
| Joint Training | 联合训练上界 | 全部已见训练数据 |
| Experience Replay | 样本回放 | 固定容量 Reservoir 缓存 |
| DER++ | 回放与 logits 蒸馏 | 固定容量 Reservoir 缓存 |
| EWC | 参数正则化 | 无 |
| LwF | 知识蒸馏 | 上一阶段模型 |

## 数据格式

默认配置使用：

```text
C:\code\iq_osr\dataset\rml2016
├── radio11CTrainX.npy
├── radio11CTrainSnrY.npy
├── radio11CTestX.npy
└── radio11CTestSnrY.npy
```

- 原始 I/Q 数据形状：`(N, 128, 2)`。
- 框架内部形状：`(N, 2, 128)`。
- 标签文件第一列为类别编号，第二列为 SNR。
- 类别名称、标签编号、SNR 列表和任务划分在
  `configs/dataset/radioml2016.yaml` 与
  `configs/scenario/class_incremental.yaml` 中配置。

任务配置示例：

```yaml
tasks:
  - name: task_1
    classes: [BPSK, QPSK]
  - name: task_2
    classes: [8PSK, PAM4]
  - name: task_3
    classes: [QAM16, QAM64]
```

## 安装

建议使用已有的 `osr` Conda 环境：

```powershell
C:\Users\zhoushujin\.conda\envs\osr\python.exe -m pip install -e ".[dev]"
```

## 运行实验

单次实验：

```powershell
C:\Users\zhoushujin\.conda\envs\osr\python.exe scripts/train.py method=derpp head=dynamic seed=42
```

可通过 Hydra 覆盖任意配置：

```powershell
C:\Users\zhoushujin\.conda\envs\osr\python.exe scripts/train.py method=finetune head=fixed training.epochs_per_task=1
```

运行六种方法、两种分类头和三个随机种子：

```powershell
$env:AMR_CIL_PYTHON='C:\Users\zhoushujin\.conda\envs\osr\python.exe'
powershell -ExecutionPolicy Bypass -File scripts/run_baselines.ps1
```

## 分类头

- `head=fixed`：实验开始时建立协议中全部类别的输出节点。
- `head=dynamic`：每个任务到达时扩展新类别输出节点，并保留旧节点参数。

## 输出

单次运行保存在：

```text
outputs/<method>_<head>_seed<seed>/
├── resolved_config.yaml
├── protocol.json
├── environment.json
├── accuracy_matrix.csv
├── task_metrics.json
├── training_log.csv
├── summary.json
└── checkpoints/
```

核心指标包括平均增量准确率、最终准确率、平均遗忘、新类准确率、旧类准确率、
各 SNR 准确率、训练与推理时间，以及实际回放缓存大小。

生成汇总和基础论文图表：

```powershell
C:\Users\zhoushujin\.conda\envs\osr\python.exe scripts/summarize.py
C:\Users\zhoushujin\.conda\envs\osr\python.exe scripts/plot_results.py
```

## 测试

```powershell
C:\Users\zhoushujin\.conda\envs\osr\python.exe -m pytest -q
```

测试覆盖数据读取、分层划分、协议缓存、类别增量场景、固定与动态分类头、
六种基线方法、检查点、指标和小规模端到端实验。
