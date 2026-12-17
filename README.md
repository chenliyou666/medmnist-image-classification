# medmnist-image-classification

MedMNIST 医学图像分类 深度学习期末小组项目

## 协作规则

* main：主分支，稳定、可提交给老师，禁止直接 push
* 每个人自己开发：新建分支，名字建议 feature/xxx
* 开发完成后提 PR，互相 review，确认没问题再合并进 main
* GPU 训练相关代码、结果文件，不随意提交大文件，数据集不上传仓库



\## 项目目标

在 MedMNIST 子集上比较 CE、Focal Loss 与 BSCE-GRA，完成分类性能、概率校准、风险-覆盖率与温度缩放评估。



\## 目录

\- `src/data`：数据下载与划分

\- `src/models`：网络主干

\- `src/losses`：损失函数

\- `src/training`：训练流程

\- `src/evaluation`：指标与绘图

\- `configs`：实验配置

\- `tests`：测试

\- `scripts`：运行脚本

\- `docs`：文档



\## 本地检查

```bash

ruff format .

ruff check .

pytest -q

