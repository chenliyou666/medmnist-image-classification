# medmnist-image-classification

本项目是《深度学习》课程期末项目，围绕 **BSCE-GRA** 在 PneumoniaMNIST 二分类任务上的课程规模复现，比较 CE、Focal Loss 与 BSCE-GRA 的分类性能、概率校准、选择性预测和误差表现。

项目不是临床系统，所有结论仅代表公开基准数据集上的课程实验结果，不构成医学诊断依据。

> **课程规模说明**：课程指导书项目 4 的最低要求中写明输入分辨率为 64/128。本项目实际训练使用 PneumoniaMNIST 原始 **28×28** 输入，未在 64/128 设置下重跑。本文结论仅代表 28×28 课程设置下的相对趋势，不能与论文或 64/128 设置下的绝对数值直接比较。

## 项目内容

- 数据集：MedMNIST v2 / PneumoniaMNIST（肺炎 / 正常二分类）；
- 模型：SimpleCNN，105,346 参数；
- 损失：CE、Focal Loss、BSCE-GRA；
- 主实验：3 种损失 × 3 个随机种子；
- 关键消融：A-1，将 BSCE-GRA 的不确定性权重固定为 1，等价于 CE；
- 后处理：温度缩放 T 仅在 calibration 集上拟合；
- 误差分析：高置信错误、假阳性/假阴性统计、失败样本网格；
- 效率统计：训练耗时、参数量、本地 CPU 推理延迟。

## 指标定义

- **Accuracy**：预测正确的样本比例；
- **AUROC**：二分类阈值无关的排序指标，正类固定为肺炎类别 1；
- **Macro-F1**：对每个类别分别计算 F1 后取平均；
- **Precision / Recall / F1**：正类（肺炎）的精确率、召回率与 F1；
- **NLL**：负对数似然，同时惩罚错误预测与过度自信；
- **Brier Score**：预测概率与 one-hot 标签之间的均方误差；
- **ECE（15 bins）**：按最大置信度等宽分成 15 个 bin，计算加权校准误差

  ```text
  ECE = Σ_b (n_b / N) · |acc_b - conf_b|
  ```

  空 bin 不参与加权；
- **Risk@Coverage**：将 test 样本按置信度从高到低排序，取置信度最高的 `ceil(C × N)` 个样本，计算其中的错误率；
- **AURC**：Selective Risk–Coverage 曲线下面积的经验估计，越低越好；
- **AUGRC**：Generalized Risk–Coverage 曲线下面积的经验估计，越低越好。Generalized risk 是在覆盖率 c 下“样本被接受且预测错误”的联合风险；AUGRC 不是用整体风险对 AURC 做归一化。

本文在二分类设置下使用温度缩放。T 只改变 softmax 的温度，不改变 argmax；在该设置下也不改变置信度排序，因此 Risk–Coverage 曲线与 pre-T 相同。

## 结果摘要

以下为主结果均值±标准差，完整表格由脚本生成于 `results/tables/`。

### 分类与校准指标

| 方法 | Accuracy | AUROC | Macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| CE | 0.8520 ± 0.0109 | 0.9240 ± 0.0077 | 0.8277 ± 0.0162 | 0.5314 ± 0.1168 | 0.1195 ± 0.0082 | 0.0787 ± 0.0316 |
| CE + 温度缩放 | 0.8520 ± 0.0109 | 0.9241 ± 0.0077 | 0.8277 ± 0.0162 | 0.5908 ± 0.0908 | 0.1223 ± 0.0072 | 0.0964 ± 0.0108 |
| Focal | 0.8542 ± 0.0155 | 0.9260 ± 0.0054 | 0.8313 ± 0.0179 | 0.3853 ± 0.0296 | 0.1148 ± 0.0110 | 0.0705 ± 0.0307 |
| Focal + 温度缩放 | 0.8542 ± 0.0155 | 0.9260 ± 0.0054 | 0.8313 ± 0.0179 | 0.5338 ± 0.0310 | 0.1164 ± 0.0058 | 0.0865 ± 0.0033 |
| BSCE-GRA | 0.8563 ± 0.0176 | 0.9317 ± 0.0064 | 0.8319 ± 0.0241 | 0.3764 ± 0.0222 | 0.1128 ± 0.0085 | 0.0571 ± 0.0077 |
| BSCE-GRA + 温度缩放 | 0.8563 ± 0.0176 | 0.9317 ± 0.0064 | 0.8319 ± 0.0241 | 0.5620 ± 0.0622 | 0.1175 ± 0.0128 | 0.0878 ± 0.0166 |

### 选择性预测

| 方法 | Risk@80% | Risk@90% | Risk@100% | AURC | AUGRC |
|---|---|---|---|---|---|
| CE | 0.0940 ± 0.0087 | 0.1192 ± 0.0031 | 0.1480 ± 0.0109 | 0.0794 ± 0.0102 | 0.0437 ± 0.0027 |
| Focal | 0.0913 ± 0.0061 | 0.1168 ± 0.0098 | 0.1458 ± 0.0155 | 0.0752 ± 0.0035 | 0.0412 ± 0.0024 |
| BSCE-GRA | 0.0907 ± 0.0136 | 0.1151 ± 0.0107 | 0.1437 ± 0.0176 | 0.0746 ± 0.0107 | 0.0417 ± 0.0056 |

主要观察：

- BSCE-GRA 的校准指标优于 CE，Accuracy/AUROC 仅有小幅提高；
- 温度缩放虽然只在 calibration 集上拟合，但 post-T 的 test NLL/ECE 反而高于 pre-T。calibration 平均准确率约 95.3%，test 约 85.4%，两个集合难度不一致，H2 的“训练期校准与温度缩放互补”未得到支持；
- A-1 消融（权重固定为 1）与 CE 逐项一致，验证了消融实现等价于 CE；
- 高置信错误主要是真实 normal 被误判为 pneumonia 的假阳性，Focal/BSCE-GRA 显著减少了高置信假阳性。

## 环境

训练环境记录：

```text
GPU: NVIDIA GeForce RTX 3090 (12GB)
Python: 3.12.3
PyTorch: 2.8.0a0+5228986c39.nv25.06
CUDA: 12.9（PyTorch 运行时；nvidia-smi 显示驱动 CUDA 13.0）
驱动: 580.105.08
```

本地环境安装：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

环境锁定文件为 `requirements.lock`，由训练环境执行 `pip freeze > requirements.lock` 生成；如果使用 conda，也可以使用 `environment.yml`。当前代码还依赖 `pyproject.toml` 中声明的 `scipy`。

## 数据与划分

- 数据：PneumoniaMNIST，输入为 `28×28` 灰度图像；
- 官方 train：4708 例，全部用于参数训练；
- 官方 val：524 例，按标签分层、`data_split_seed=42` 随机拆成：
  - val：262 例，用于早停和模型选择；
  - calibration：262 例，仅用于拟合温度 T；
- 官方 test：624 例，只在最后做一次性评估；
- 四个子集互不重叠；
- 当前实现不在仓库中保存划分索引文件，而是每次运行由数据集模块按固定 `data_split_seed` 重新生成；同一种子下划分可复现；
- 预处理仅为 `ToTensor()`；
- 未使用通道均值方差归一化，也未使用随机翻转、平移等数据增强；
- `medmnist` 首次运行时会自动下载数据，缓存于 `~/.medmnist`，数据集本身不提交到仓库。

## 模型与训练配置

```text
模型：SimpleCNN
结构：Conv(1→16, 3×3) + ReLU + MaxPool2
      Conv(16→32, 3×3) + ReLU + MaxPool2
      Flatten(32×7×7=1568) → Linear(1568→64) → ReLU → Linear(64→2)
参数量：105,346
优化器：AdamW
学习率：0.001
批大小：32
最大 epoch：10
早停：基于 val Accuracy，耐心值 5
混合精度：未使用
```

BSCE-GRA 当前配置：

```yaml
loss:
  type: "bsce-gra"
  alpha: 1.0
  beta: 2.0
```

该 α/β 是当前运行配置；与论文/官方实现的标准 Brier 参数口径是否一致仍需确认，不能直接写成“按论文设置”。

`bsce-ablate` 的实现是把逐样本不确定性权重固定为 1，损失退化为标准交叉熵 CE，不是“只移除 stop-gradient”。

## 最终 12 组 run

最终 12 组有效 run 位于 `outputs/runs/`，对应的 seed、commit 与温度 T 记录在 `results/tables/run_manifest.csv`。

| 方法 | seed | run 目录 |
|---|---:|---|
| CE | 42 | `20261226-212936_ce` |
| CE | 123 | `20261227-113733_ce` |
| CE | 2025 | `20261227-113122_ce` |
| Focal | 42 | `20261226-215004_focal` |
| Focal | 123 | `20261227-002315_focal` |
| Focal | 2025 | `20261227-003554_focal` |
| BSCE-GRA | 42 | `20261227-003952_bsce-gra` |
| BSCE-GRA | 123 | `20261227-005006_bsce-gra` |
| BSCE-GRA | 2025 | `20261227-005242_bsce-gra` |
| BSCE-Ablate | 42 | `20261227-031116_bsce-ablate` |
| BSCE-Ablate | 123 | `20261227-030855_bsce-ablate` |
| BSCE-Ablate | 2025 | `20261227-030558_bsce-ablate` |

本地如果存在 `20261226-115114_ce_seed0_unused`，它是早期多做的无效 run，不属于最终 12 组；评估脚本使用显式清单，不会读取它。最终提交包中只应保留上面的 12 个目录。

## 复现实验

4 个配置文件中保留的是对应方法最后一版运行时的 seed；复现某一具体 seed 时，需要把对应 `configs/*.yaml` 中的 `seed` 改为 42、123 或 2025。由于不同 seed 的最终训练来自不同 commit，精确对应关系以 `run_manifest.csv` 为准。

训练命令：

```bash
python -m src.training.train --config configs/ce.yaml
python -m src.training.train --config configs/focal.yaml
python -m src.training.train --config configs/bsce_gra.yaml
python -m src.training.train --config configs/bsce_ablate.yaml
```

训练输出位于：

```text
outputs/runs/<timestamp>_<loss_type>/
```

每个 run 目录包含：

```text
config.json
run.log
epoch_metrics.csv
best_model.pt
val_pred.csv
calib_pred.csv
test_pred.csv
test_metrics.json
```

其中 `test_pred.csv` 和 `calib_pred.csv` 保存逐样本 logits，供后续评估使用。`outputs/` 不进入 Git 历史，但最终提交包中会包含 12 组有效 run。

## 评估与绘图

评估脚本需要 `outputs/runs` 中已经存在 12 组最终 run。执行顺序：

```bash
python scripts/evaluate_runs.py
python scripts/plot_results.py
python scripts/error_analysis.py
python scripts/efficiency.py
```

脚本说明：

- `scripts/evaluate_runs.py`：在 calibration 上拟合温度 T，计算 pre-T/post-T 分类与校准指标、AURC/AUGRC/Risk，并生成表 5-1～5-5 所需数据；
- `scripts/plot_results.py`：生成可靠性图、Risk-Coverage 图、ECE-epoch 图；
- `scripts/error_analysis.py`：生成表 5-5 和失败样本网格；
- `scripts/efficiency.py`：从 `run.log` 计算训练耗时，统计参数量，并测量本地 CPU 推理延迟。

主要输出：

```text
results/tables/
results/figures/
outputs/runs/
```

`results/tables/metrics_consistency.csv` 记录了脚本计算值与训练阶段 `test_metrics.json` 的差异，最大绝对差约为 `2.98e-08`，用于确认读取 logits 和指标计算一致。

## 项目结构

```text
.
├─ configs/               # 四组实验配置
├─ docs/                  # 文档与实验记录
├─ results/               # 汇总表、统计量与图片
├─ scripts/               # 批量评估、绘图、误差与效率脚本
├─ src/
│  ├─ data/               # 数据下载与划分
│  ├─ models/             # SimpleCNN
│  ├─ losses/             # CE / Focal / BSCE-GRA / A-1
│  ├─ training/           # 训练入口
│  └─ evaluation/         # 指标、温度缩放、绘图
├─ tests/                 # 单元测试
├─ pyproject.toml
└─ README.md
```

## 测试与代码规范

```bash
ruff format --check .
ruff check .
pytest -q
```

当前本地检查结果：

```text
ruff check .：通过
ruff format --check .：通过
pytest -q：48 passed
```

仓库目前没有配置 GitHub Actions CI；本地的 Ruff 和 pytest 检查均已通过。

## 已知限制

- 实际输入为 28×28，低于指导书项目 4 的 64/128 最低要求；没有在 64/128 设置下重跑；
- 温度缩放仅在 calibration 上拟合，但 calibration 与 test 难度存在明显差异，post-T 的 test NLL/ECE 变差；H2 未得到支持；
- 训练日志没有记录 GPU 峰值显存，显存字段为“未采集”；
- 表 5-4 中的推理延迟是本地 CPU、28×28、batch=1 的测量值，不是 RTX3090 数值；
- BSCE-GRA 的 α/β 当前为 1.0/2.0，论文口径仍需确认；
- 实验只覆盖 PneumoniaMNIST 二分类，DermaMNIST 多分类留作未来工作；
- 训练轮数、模型容量和数据规模均小于论文原设置，只能比较相对趋势，不做统计显著性检验。

## 团队分工

- 陈丽优：模型与训练，损失函数、训练脚本、GPU 训练、消融与效率统计；
- 陈熙彤：数据与评测，数据划分、指标实现、温度缩放、绘图、误差分析。

## 参考

- BSCE-GRA 官方代码：https://github.com/Jinxu-Lin/BSCE-GRA
- MedMNIST v2：https://medmnist.com/
- 课程项目指导书：`深度学习课程期末项目指导书_2026.pdf`
