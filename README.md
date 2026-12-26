# medmnist-image-classification

MedMNIST 医学图像分类 深度学习期末小组项目

## 项目目标

在 PneumoniaMNIST（二分类）上比较 CE、Focal Loss 与 BSCE-GRA，完成分类性能、概率校准、风险-覆盖率与温度缩放评估。DermaMNIST 多分类留作未来工作，不在本项目当前范围。

当前项目处于脚手架搭建阶段，具体模型、配置和入口命令以代码实现为准。

## 目录

- `src/data`：数据下载与划分
- `src/models`：网络主干
- `src/losses`：损失函数
- `src/training`：训练流程
- `src/evaluation`：指标与绘图
- `configs`：实验配置
- `tests`：测试
- `scripts`：运行脚本
- `docs`：文档

## 环境安装

建议使用项目虚拟环境：

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

当前 `pyproject.toml` 暂以 `requires-python = ">=3.11"` 作为下限。后续根据 GPU 服务器的实际环境统一 Python 版本、依赖锁定文件和 Ruff 的 `target-version`。

## 数据准备

- 主数据集：PneumoniaMNIST（二分类）。DermaMNIST 多分类留作未来工作，不在本项目当前范围。
- 使用 MedMNIST 官方划分：
  - 官方 train 全部作为训练集；
  - 官方 val 按标签分层 50%/50% 划分为 val 与 calibration；
  - 官方 test 仅用于最终评估。
- `val` 用于早停与选择 epoch；`calibration` 仅用于拟合温度缩放 T；`test` 不参与调参、阈值选择或早停。
- 划分固定随机种子 42；3 个训练 seed 共用同一划分。
- 数据由 `medmnist` 自动下载，缓存于 `~/.medmnist`；数据集不提交到仓库。

## 训练

```bash
# 待训练入口实现后补充
```

后续说明 CE、Focal 和 BSCE-GRA 的启动命令，以及配置文件或命令行参数的含义。

## 评估

```bash
# 待评估入口实现后补充
```

后续说明如何读取固定检查点，以及输出的准确率、F1、混淆矩阵、校准误差等指标。

## 实验规范

- 每种方法至少使用 3 个随机种子，报告全部结果的均值和标准差，不能只挑选最好结果。
- 测试集不得用于早停、超参数选择、阈值选择或温度缩放参数拟合。
- 温度缩放参数只能在校准子集上拟合。
- 模型权重、大结果文件、日志、密钥和本地绝对路径不提交到仓库。

## 本地检查

```bash
ruff format .
ruff check .
pytest -q
```

## 协作规则

- `main` 保持稳定、可提交给老师，禁止直接 push。
- 新功能使用 `feature/...` 分支，修复使用 `fix/...` 分支。
- 开发完成后创建 PR，互相 review，确认通过后使用 Squash and merge。
- GPU 训练相关代码和结果文件不随意提交，数据集不上传仓库。

## 预期输出

待补充：指标结果表、混淆矩阵、预测结果、训练日志或曲线图、实验配置文件。具体文件名和保存位置以最终实现为准。

## GPU 分工

待与队友确认后补充 GPU 使用方式、排队规则、运行环境、负责成员和预计时间。

## 已知问题

- [ ] 训练和评估入口尚未完成
- [ ] GPU 服务器环境及依赖锁定方式尚未确认
- [ ] 数据准备流程尚未文档化
- [ ] CI 内容仍需检查
