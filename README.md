# 4D-ROLLS · Radar OCC

模型输入为 Radar 点云。训练分为两个可独立配置的阶段。

| 阶段 | 监督信号 | 训练入口 |
| --- | --- | --- |
| Stage 1 | LiDAR 表面前后的二分类占用、XY 平面卷积前后的高度 | `configs/stage1.json` |
| Stage 2 | 公司离线 OCC GT，沿用 Conditional 占用 BCE 和语义 CE | `configs/stage2.json` |

Stage 2 用 `--init-backbone` 仅加载 Stage 1 的三平面 CNN（`backbone.*`），随后全网微调。省略该参数可从零训练。推理只需要 Radar。

先阅读[配置、数据契约和训练步骤](docs/conditional-training.md)。网格、时间容差、采样和训练预算由使用方填写，清单逐帧指定路径与划分。Stage 1 的 `max_pairs: null` 默认使用每帧全部有效射线对，其他 `null` 需补齐。

在仓库根目录运行 `python -m tools.package_training --out dist`，从当前 Git 提交生成独立训练包及 SHA-256 校验文件。训练包不包含私有配置、数据、权重或集群脚本。
