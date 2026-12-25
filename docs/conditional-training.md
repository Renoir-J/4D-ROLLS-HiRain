# Radar 几何预训练与 Conditional OCC 微调

两个阶段均只将 Radar 点云输入特征网络。Stage 1 用配对的 LiDAR PCD 自动生成几何监督。Stage 2 直接读取离线语义 OCC GT，支持只迁移三平面 CNN 或从头训练。部署只需 Stage 2 权重和已对齐的 Radar 输入。

## 1. 安装与自检

在仓库根目录或解压后的训练包目录中执行。建议 Python 3.11 或 3.12，按机器环境安装对应的 PyTorch。训练包可先执行 `sha256sum -c SHA256SUMS` 核对文件。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m unittest discover -s tests
mkdir -p local/configs
cp configs/base.json configs/stage1.json configs/stage2.json local/configs/
```

测试只在临时目录创建小型点云和 GT，包含 CPU 参数更新、迁移范围和续训检查。训练数据量、划分比例、数据根目录和传感器型号均由使用方决定。

## 2. 填写本地配置

修改 `local/configs/` 下的副本，补齐除 `max_pairs` 以外的 `null`。两阶段分别读取各自的 JSON，`extends` 相对于配置文件解析，子配置按顶层字段覆盖基础配置。若两阶段网格不同，请在子配置填写完整的 `grid` 对象。

| 字段 | 含义 |
| --- | --- |
| `grid.lower`、`grid.shape`、`grid.size` | XYZ 下界（米）、三个方向的体素数、立方体边长（米）。上界不包含在内 |
| `max_dt_ms` | 各传感器时间戳相对参考时刻的最大绝对偏差，单位毫秒 |
| `features` | XYZ 之外的 Radar 字段，按输入顺序。空列表表示仅 XYZ |
| `channels` | 三平面特征通道数，须为 4 的倍数。迁移时两阶段保持一致 |
| `batch`、`accumulate`、`epochs`、`lr` | 微批大小、梯度累积次数、训练轮数和学习率，各阶段可独立设置 |
| `seed`、`amp`、`weight_decay` | 随机种子、CUDA 混合精度开关和 AdamW 权重衰减 |
| Stage 1 的 `max_pairs` | 每帧有效射线对上限。默认 `null` 或省略表示全用。设为正整数时仅对超出上限的帧无放回随机抽样 |
| Stage 1 的 `ray_offset` | 沿射线的单侧偏移量（米）。每对产生两个查询 |
| Stage 1 的 `height_pre`、`height_post` | XY 平面卷积前后两项高度 MSE 的权重，可设为 0 |
| Stage 2 的 `mapping`、`queries`、`chunk` | 源标签 ID 到类别的映射、每帧训练采样数、预测分块大小 |
| 可选 `regions` | 评估默认用全网格。可另设区域名到三个轴的半开索引区间的映射，格式为 `[[x0,x1],[y0,y1],[z0,z1]]` |

## 3. 提供两份 JSONL 清单

参考 `manifests/stage1.example.jsonl` 和 `manifests/example.jsonl`。每行表示同一参考时刻，文件路径相对于该清单。模板里的单位矩阵与时间戳仅示意格式。所有坐标用米，所有时间戳用纳秒。

- 两阶段都需要唯一的 `id`、连续片段 `clip`、`split`、`ref_ns`、`radar`、`radar_ns` 和 `radar_to_ego`。可加 `scene`。帧 ID 使用英文字母、数字、下划线和短横线。至少提供 train，另可指定 dev、val、test。同一片段或场景不得跨划分。跨阶段自行隔离最终评测片段，避免在预训练中见到它们。
- Stage 1 另需 `lidar`、`lidar_ns` 和 `lidar_to_ego`，无需类别或 GT。两路点云支持含 x、y、z 的 ASCII、binary 或 binary_compressed PCD，也可用 N×3 NPY。压缩格式依赖 python-lzf。可用 `radar_fields`、`lidar_fields` 映射实际字段名。
- 各传感器的 `*_to_ego` 是采集时刻传感器到车体的 4×4 刚体变换。异步时提供 `world_from_ref`、`world_from_radar`，Stage 1 同时提供 `world_from_lidar`。点和射线原点一起变换到参考车体系。若点已经对齐到参考系，使用单位矩阵、统一参考时间，且用 `lidar_origin_ref` 指定真实 LiDAR 原点的 XYZ。省略时由外参和位姿求原点。
- Stage 2 另需 `gt`，为参考系下与网格同形的 XYZ 整数 NPY。只加载 Radar 和 GT 及可选掩码。通过 `mapping` 映射为 0 空闲、1 地面、2 障碍物、3 前景、255 忽略。未知空间标 255。两阶段均支持同形的 0/1 NPY `fov`，0 表示排除。
- 准备过程会记录配置和文件校验值。数据、配置或划分变更后请使用新目录。可选运行 `python -m tools.pack PREPARED_DIR` 生成内存映射缓存。

MSC-RAD4R 的单帧自车运动补偿见 `docs/msc-stage0.md`。该路径通过 `msc_poses` 提供逐列射线原点，不能再指定 `lidar_origin_ref`。其他数据的原点和位姿规则保持不变。

## 4. Stage 1 几何预训练

对 LiDAR 回波 p 和单位射线方向 u，取 p − r·u 为空闲、p + r·u 为占用。偏移 r 由 `ray_offset` 设置。过滤越界、视野外、同体素及相互冲突的查询对。高度取每个 XY 格内 LiDAR 的最大 z 减网格 z 下界，仅在同时有 Radar 和 LiDAR 的格子上监督。训练跳过没有有效 Radar 或没有可用查询对的帧。

同一批内按最长帧补齐查询，补齐位置标 255，不计入表面 BCE。每帧不会重复采样来凑数。`max_pairs` 不影响高度监督。旧配置请将 `pairs` 改为 `max_pairs`，再用新目录执行 `tools.prepare`。准备文件中每帧的 `pairs` 仍表示过滤后的实际对数。

损失为表面 BCE 加上两个加权高度 MSE。模型没有语义头，训练不需要 LiDAR Teacher。训练时会更新点特征、三平面 CNN、查询网络和几何辅助头。

```bash
python -m tools.prepare --manifest local/pretrain.jsonl --config local/configs/stage1.json --out runs/pre
python -m tools.check_training_data runs/pre --device cpu
python -m tools.fit runs/pre --device cuda
```

`check_training_data` 核对文件和数组并执行随机权重前向检查。它无法判断标定或传感器时间戳的物理正确性。`fit` 读取准备目录中的阶段信息，保存 `runs/pre/stage1/best.pt` 和 `last.pt`。提供 dev 时按固定采样的几何损失选优。

## 5. Stage 2 GT 微调

```bash
python -m tools.prepare --manifest local/finetune.jsonl --config local/configs/stage2.json --out runs/gt
python -m tools.check_training_data runs/gt --device cpu
python -m tools.fit runs/gt --device cuda --init-backbone runs/pre/stage1/best.pt
```

只加载 `backbone.*` 的 XY、XZ、YZ 三个 PlaneNet。Point MLP、Query Decoder、占用和语义头重新初始化，网格取 Stage 2 配置。参数键和维度必须匹配。两阶段可用不同清单和不同网格，建议核对坐标系与分辨率变化对迁移的影响。全网更新，优化器重新创建。来源权重的 SHA-256 保存在 `settings.json` 与检查点中。

训练对有效查询计算占用 BCE，对已占用格计算三类条件 CE，两项等权相加。沿用原有均匀和类别分层采样。预测输出为 Free 的概率以及占用概率乘以三个条件类别概率。默认输出目录为 `runs/gt/conditional`，有 dev 时按语义 mIoU 选优。两个阶段未提供 dev 时按各自平均训练损失选优。

如需从零训练的对照组，省略迁移参数并指定独立输出目录。中断恢复使用原准备目录和原输出目录，`--resume` 恢复完整训练状态，与 `--init-backbone` 互斥。

```bash
python -m tools.fit runs/gt --device cuda --output runs/scratch
# 仅在对应阶段需要续训时执行
python -m tools.fit runs/pre --device cuda --resume
python -m tools.fit runs/gt --device cuda --resume
```

## 6. 评估与部署

前两条命令需要独立 val 划分。评估可用 `--weights` 指定其他 Stage 2 权重。导出命令读取默认微调目录，打包为 `runs/gt/conditional/radar.zip`。部署环境需安装相同依赖。

```bash
python -m rolls.eval.validate runs/gt --device cuda --split val
python -m tools.verify_export runs/gt --device cuda
python -m tools.bundle runs/gt
python -m rolls.infer runs/gt/conditional/best.pt local/aligned.pcd --device cuda --out runs/pred
```

裸 PCD 和 NPY 须已对齐到参考车体系，或传含外参和位姿的 Radar JSON。预测文件为 XYZ 顺序的类别 ID，网格和类别信息见输出目录的 `protocol.json`。
