# 4D-ROLLS 单阶段 Radar OCC 训练骨架

模型只读对齐后的雷达点。Point MLP 与 XY、XZ、YZ 三平面卷积提取特征，Query Decoder 输出一个占用 logit 和三个条件语义 logits。离线 LiDAR OCC GT 仅在输出端参与监督。所有有效格计算占用 BCE，已占用格再计算三类 CE，两项等权相加。推理时输出四类联合概率的 argmax。包内不含原始数据、模型权重、集群配置或自动提交脚本。

## 1. 环境和自检

在解压后的根目录执行。推荐 Python 3.11 或 3.12，选择与目标机器驱动兼容的 PyTorch 构建。下列命令使用 Linux shell，均不会启动训练。

```bash
sha256sum -c SHA256SUMS
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest tests.test_pipeline
```

压缩包中的 `REVISION` 记录 Git 提交，`SHA256SUMS` 可在修改配置前验证。直接使用 Git 检出时跳过压缩包校验。没有产线数据时，可以在新的临时目录跑通合成数据读取与一次前向检查。

```bash
python -m tools.synthetic --root local/sim
python -m tools.prepare --manifest local/sim/frames.jsonl --config configs/debug.json --out runs/check
python -m tools.check_training_data runs/check --device cpu
```

## 2. 产线数据接口

以 `manifests/example.jsonl` 为模板。每行一个 JSON 对象，文件路径相对于清单所在目录。样例中的时间戳和单位矩阵是占位值。每个数据集至少提供 train 和 val，推荐留出独立 dev 选模。同一连续片段不得跨划分。

| 字段 | 约定 |
|---|---|
| `id`、`clip`、`split` | 唯一帧 ID、片段 ID、train / dev / val / test。可附 scene |
| `ref_ns`、`radar_ns` | 参考时刻与采集时刻，单位 ns |
| `radar` | XYZ 点云。支持 N×3 NPY、ASCII 或 binary PCD、JSON。空帧可读 |
| `radar_to_ego` | 4×4 传感器到采集时刻车体的刚体变换。已对齐数据使用单位矩阵和相同时间戳 |
| `world_from_ref`、`world_from_radar` | 异步帧需同时提供两时刻自车到世界的变换。默认时差上限 50 ms |
| `gt` | 参考车体系、XYZ 轴顺序、整数型三维 NPY，必须与配置网格一致 |
| `fov` | 可选同形 0/1 NPY。0 表示整格忽略，包括被遮挡的占用 |

坐标单位为米，X 向前、Y 向左、Z 向上。标签为 **0 空闲、1 地面、2 障碍物、3 前景、255 忽略**。冲突在离线制标时按 3 > 1 > 2 处理。未观测空域必须在 GT 中标 255 或通过有效掩码排除。无掩码时清单模式使用所有非 255 标签。旧版类别编号不能直接混用。

| 配置 | 体素大小 | XYZ 形状 | XYZ 下界 | XYZ 上界（不含） |
|---|---|---|---|---|
| `configs/base.json` 产线模板 | 0.4 m | 256×128×14 | (0, −25.6, −2.6) | (102.4, 25.6, 3.0) |
| `configs/nuscenes.json` | 0.4 m | 128×128×14 | (0, −25.6, −1.8) | (51.2, 25.6, 3.8) |
| nuCraft `--resolution 0.2` | 0.2 m | 256×256×28 | (0, −25.6, −1.8) | (51.2, 25.6, 3.8) |

使用前先核实产线的原点、类别和标定。更换网格请同时修改 lower、shape、size。输入点在网格外会被裁掉。清单模式可复制 base.json 调整 mapping、channels、batch、accumulate、queries、lr、epochs。默认每帧采样 4096 个有效查询，一半均匀、一半按有效类别分层。

```bash
python -m tools.prepare --manifest data/frames.jsonl --config configs/base.json --out runs/line
python -m tools.check_training_data runs/line --device cpu
```

`tools.prepare` 将配置写入 prepared.json。更改数据、标签映射或配置后使用新的输出目录。可选 `python -m tools.pack runs/line` 构建内存映射缓存。检查程序逐帧核对数据和校验值，报告各划分的类别计数、空帧数，并对每个划分的一帧做随机权重前向和损失检查。它不能判断外参或类别映射是否符合实际场景。

## 3. 可选的 nuCraft 数据入口

如需使用项目生成的 nuCraft 数据，解压含 manifest.json 和 `scene-*/<token>.npz` 的完整 GT 包，另备对应 nuScenes 元数据、五路 Radar 文件和官方 splits.py。用下面的入口替代上面的产线清单准备步骤。

```bash
python -m tools.prepare --root data/mini --version v1.0-mini --splits data/splits.py \
  --gt-root data/gt-mini --resolution 0.4 --visibility completion --out runs/mini
python -m tools.check_training_data runs/mini --device cpu
```

completion 保留所有已知占用，空闲仅取有 LOS 证据的格子。any、radar、lidar 分别限定为全部传感器可见并集、雷达可见并集、LiDAR 可见。无效原点不会贡献可见性。LOS 是几何估计，不能作为真实雷达探测率。此入口不读取原始 LiDAR 点云。旧的 B.npz 和旧版 prepared.json 与此格式不兼容。

## 4. 人工启动训练和评估

只有下面的 fit 命令会启动训练。使用单设备，默认 AdamW、7 个 epoch、学习率 0.0004、batch 4。CUDA 混合精度默认开启。首次运行使用第一条命令。中断后仅在同一数据和配置下用第二条恢复。不要同时运行两条。

```bash
python -m tools.fit runs/line --device cuda
# 仅续训时使用
python -m tools.fit runs/line --device cuda --resume
```

输出在 runs/line/conditional。last.pt 用于按 epoch 恢复，best.pt 用于评估和部署。有 dev 时按三种占用类的平均 IoU 选模，无 dev 时按训练损失选模。建议保持 val 独立。

```bash
python -m rolls.eval.validate runs/line --split val --device cuda
python -m tools.verify_export runs/line --device cuda
python -m tools.bundle runs/line
python -m rolls.infer runs/line/conditional/best.pt data/radar/001.pcd --device cuda --out predictions
```

评估结果写入 metrics-val.json，按有效体素累加混淆矩阵。部署包 radar.zip 只包含模型和推理代码。直接传入的 PCD 或 NPY 必须已对齐到参考车体系。需要额外应用外参时传入单帧 JSON。输出 XYZ 顺序的 uint8 NPY，类别为 0–3，255 只用于监督和评价。
