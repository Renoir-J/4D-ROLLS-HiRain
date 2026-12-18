# nuScenes 多帧 LiDAR GT 实验

保留仓库原有的单帧训练和评分入口。新增工具在相同样本、相同目标时刻和同一 0.4 m 网格上对照五个阶段。默认离线使用未来帧，只用于 GT 构建。训练或部署的雷达输入不包含未来帧。

## 复现

从仓库根目录运行。建议单独使用 Python 3.11 或 3.12 环境，官方 Devkit 1.2.0 会约束 NumPy 版本。以下命令使用 POSIX shell，Windows 可将变量替换为对应路径。

```sh
python -m pip install -r requirements-multiframe.txt
python -m unittest discover -s tests -v
F=local/multiframe-fixture
python -m tools.multiframe_fixture "$F"
python -m tools.multiframe --root "$F" --splits "$F/splits.py" --scene scene-0001 \
  --segroot "$F" --radius -1 --reference "$F/truth" --out runs/multiframe
```

夹具生成命令要求目录为空，重复实验复用已生成的目录。最后一行打印本次 `comparison.json` 的路径。若只安装了基础依赖，依赖 Devkit 的集成测试会跳过。测试外部模型数据接口时运行以下命令。夹具的检测框与运动分数由已知场景构造，不能用来评估真实检测器。

```sh
python -m tools.multiframe --root "$F" --splits "$F/splits.py" --scene scene-0001 \
  --segroot "$F" --radius -1 --reference "$F/truth" --out runs/multiframe \
  --auto external --detections "$F/detections.json" --motion external --mos "$F/scores"
```

### 真实数据

使用按 nuScenes 条款取得的原始归档。若已有完整数据，可跳过解包。仅包含关键帧的旧缓存缺少 `sweeps/LIDAR_TOP`。mini 归档放在 `local/downloads/v1.0-mini.tgz`，官方 splits 文件沿用仓库 README。用已安装 Devkit 时也可直接取该包的 `utils/splits.py`。

```sh
python -m tools.download --mini --lidar-sweeps --root local/mini
SPLITS=$(python -c 'from pathlib import Path; import nuscenes; print(Path(nuscenes.__file__).parent/"utils/splits.py")')
python -m tools.multiframe_boxes --meta local/mini/v1.0-mini --edge-seconds .25 --out runs/mini-boxes.json
python -m tools.multiframe --root local/mini --splits "$SPLITS" --scene scene-0061 \
  --radius 2 --edge-seconds .25 --out runs/multiframe
```

有 lidarseg 时加 `--segroot local/seg`。无 lidarseg 的回波只保留可确定的几何证据，框内新放置点可携带框类别。trainval 需指定 `--version v1.0-trainval`，按实际数据路径调整 root、splits 和场景。下载器新增 `--lidar-sweeps`，可与 `--parts` 配合。trainval sweeps 归档很大，需预留空间。默认下载逻辑仍只处理 keyframes。

`--scene` 与 `--target` 可重复。后者使用 sample token。默认前后各两次扫描，窗口到场景边界截断。`--radius -1` 使用整场景，计算和存储成本较高。整场景生成前推荐先选一个目标。只有元数据时可以单独运行 `tools.multiframe_boxes`。这一路不需要点云或权重。若还保留了原始 maps 目录，可以给该命令加 `--verify-stride 35`，用完整的官方 NuScenes 加载器每隔 35 帧核对一次实例、框和传感器变换。

## 各阶段与开关

| 目录 | 处理 | 与上一阶段的区别 |
|---|---|---|
| single | 原 `tools.prepare.process` 及 `observed_gt` | 始终输出，保留回波前采样、命中优先和 255 |
| baseline | 官方 Devkit 框、背景世界系拼接、按实例局部坐标聚合 | 不启用轨迹修复或多帧 Free |
| auto | 短缺口修复、可选端点外推、可选外部检测 | 改变框和点的归属 |
| motion | 仅清理剩余静态池 | 不删除原始射线，保留原始目标命中 |
| rays | 每次采集独立追踪射线、统计证据和冲突 | 可增加 Free，拒绝缺少支持的历史静态占用 |

`--stages baseline rays` 只控制写出哪些结果，single 始终保留。用 `--auto off --motion off --stages baseline rays` 可以只比较射线。用 `--motion off` 可以隔离框修正。分别运行 `--max-gap 0`、`--edge-seconds 0` 可禁用缺口修复与边界外推。

**官方基准。** [SurroundOcc](https://github.com/weiyithu/SurroundOcc/blob/main/tools/generate_occupancy_nuscenes/generate_occupancy_nuscenes.py) 通过 get_sample_data 调用 [Devkit get_boxes](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/nuscenes.py)。这里用筛选后的原始表直接调用官方 get_boxes 和 get_box。插值按 sample 时间和原始 sample_data 时间执行，超出区间时截断。两端同实例时线性插中心、SLERP 插朝向，尺寸取后帧。仅有后帧则沿用，只有前帧不返回。首帧及关键帧直接用当前框。

每个点按采集时刻外参和 ego pose 转入世界系。框外点进入静态池。框内点减框中心、逆旋转到实例局部坐标，再按目标时刻的同一实例框放回，目标时刻无对应框则不回放。最后转入目标 ego。沿用 SurroundOcc 的 1.1 倍框和底面下移 0.1 m，使用 nuScenes 长宽高轴、完整旋转及框中心作为局部原点。与参考代码的 LiDAR yaw 和底面坐标实现存在区别。使用本仓库的自车过滤、网格和掩码，不复现 Poisson 网格重建。每个目标的直接命中优先。全程按 scene 分组，禁止跨场景拼接。

**AutoLabel 和动点过滤。** [nuCraft 论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00730.pdf) 使用 CMT 估计非关键帧物体属性，并用 MapMOS 清理背景。当前提供以下替代算法和离线预测输入接口，不包含这两套网络的前向推理、权重或身份关联器。

- `--auto bridge` 默认仅补同一 ID 两侧已有标注的短缺口，默认最多缺一个关键帧。不同 ID 不自动合并。可选 `--edge-seconds .25` 对轨迹真正的起止边界用相邻两个连续关键帧速度做短时中心外推，保留端点朝向与尺寸。默认 0，最大 0.5 s。外推可能生成不存在的对象。
- `--auto external` 在上述修复之后，读取 `--detections` 的 JSON 对象。每个非关键帧 sample_data token 对应数组，空检测用空数组。每条记录含 `instance_token, translation, rotation, size, category_name, score`，要求已按 scene 关联到原 ID，世界系米、四元数 wxyz、尺寸 wlh。按 `--min-score`（默认 0.5）替换或补充非关键帧框。未关联到目标框的点不回放。
- `--motion geometry` 只对估计速度达到 `--min-speed`（默认 0.5 m/s）的框扩大 `--margin`（默认每侧 0.4 m），剔除原框外但落在扩展范围的背景候选。可能误删近旁路面或静物。`--motion external --mos DIR` 改用各帧 `DIR/<sample_data_token>.npy` 的 [0,1] 动态分数，按 `--mos-threshold`（默认 0.5）过滤。必须与未过滤的原始点逐行对应。

**射线规则为实验假设。** 每个 sweep 用自己的世界系原点和实测点，在目标 ego 系对有限线段求网格平面交点，按相邻交点中点归属体素。从 0.5 m 起，终点预留半格。终点在网格外仍截取网格内穿越段。同方向只让最近回波贡献 Free，所有实测终点都禁止本帧给出 Free。框内、后续删除或重定位的点仍作为实测遮挡终点，不从拼接后的点发射新射线。按帧去重，没有逐点扫描时间去畸变，也未对运动物体进行体积遮挡补全。

每格记录静态命中帧数 H、穿越帧数 F。保留当前帧有实际射线支持的 Free。默认至少 2 帧穿越才允许补充 Free。只有历史静态占用满足 F ≥ 2 且 F ≥ 2H 时才被拒绝，改成 255，绝不因删除直接变 Free。当前命中和已回放的实例受保护。`--min-free`、`--reject-ratio` 控制这两个阈值。未确认产线“交集”规则，结果只适用于这一实验定义。

## 审计与缓存

生成路径为 `<out>/<指纹>/<stage>`。指纹覆盖配置、源文件内容、窗口、开关、Devkit 版本、外部检测与运动数组、参考数据和相关代码。每阶段写独立的 prepared.json、radar、labels 与 records。可用 `python -m tools.pack <stage目录>` 打包。单帧 LiDAR、雷达、射线对与高度沿用原始数据。仅替换体素监督不改变 Stage 1 的连续射线目标。原先的单帧检查点有不同的训练数据指纹，不应绕过校验。

- `manifest.json` 列出源文件哈希和目标窗口。`sources` 按采集帧保存原始行号、世界系点、原点、时间戳、外参位姿组合、两套框和静态/剔除掩码。`<stage>/evidence` 保存逐体素静态命中、穿越、实例、冲突和拒绝掩码。
- `comparison.json` 含逐帧指标、总计和去重后的静态池计数。真实数据若缺参考，不生成虚构准确率。前景残留仅作代理，含停车等非运动目标。关键帧留一代理用连续三个关键帧首尾估算中间框，时间跨度通常大于非关键帧插值区间。按相邻中心速度是否达到 0.5 m/s 分组。边界计数按实例和 sweep 组合累计。
- `--reference DIR` 只用于评价。可选 `boxes.json` 与检测格式相同，可省 score，仅指定有真值的非关键帧。按 ID 匹配报告中心距离、旋转角、尺寸向量距离、漏框与多框。仅匹配成功的框进入误差均值。可选 `motion/<sample_data_token>.npy` 提供每个源帧的逐原始点 0/1 真值。可选 `grids/<sample_token>.npy` 提供每个目标 XYZ 网格的 0/1/255 真值。用固定参考区统计 TP、FP、漏占、误判 Free、拒绝的真/假占用与覆盖率。预测 Unknown 在参考为占用时计漏占，参考为 Free 时不计为正确分类。建议同时看 IoU 和 coverage。
- 运行 `python -m unittest discover -s tests -v`。若有外部模型输出，务必将用于修正的预测和独立评价标注分开。合成接口示例仅验证字段、行号与开关逻辑。

## 按场景批量导出和渲染

`tools.scene_gt` 提供轻量对照导出。使用关键帧 lidarseg、全场景 LiDAR、Devkit 插值、同 ID 补框、0.25 s 端点外推、几何运动过滤和上述射线规则。输出沿用 0.4 m 前向网格。此模式没有运行 CMT、MapMOS、姿态重估、语义传播或网格重建。若要查看原版 0.1 m 标签，可直接读取 [V2AI 发布的数据](https://huggingface.co/datasets/V2AI/nuCraft)。非关键帧推理和各阶段消融仍需用前文的接口和单独的模型预测。

在仓库根目录运行，先确保有完整 mini 和 `local/seg/lidarseg/v1.0-mini/<lidar_token>_lidarseg.bin`。可选的本地 C++17 库加速有限射线遍历。省略编译与环境变量时使用 NumPy。

```bash
mkdir -p local
c++ -O3 -std=c++17 -shared -fPIC rolls/multiframe/traverse.cpp -o local/traverse.so
export ROLLS_RAY_LIB="$PWD/local/traverse.so"
python -m unittest discover -s tests
python -m tools.scene_gt --root local/mini --segroot local/seg --out local/mini-geometry
python -m tools.render_scene_gt local/mini-geometry local/mini-render
```

- 默认每个目标使用所在 scene 全部扫描，包含未来帧。仅限离线监督。用 `--radius 10` 限定目标前后各 10 帧。用 `--scene scene-0061 --frame 20` 做单目标检查，序号从 0 开始。变更设置请使用新的输出目录。并行时给每个进程相同的 `--shards N` 并分配不同的 `--shard 0` 至 `--shard N-1`，等待全部完成后再渲染。
- 每个目录的 `summary.json` 给出源输入指纹、协议、压缩包 SHA-256 与逐帧计数。重新运行会校验完整性，跳过相同且完整的场景。每个分片只运行一个写进程。该模式不保留中间点云或各阶段训练缓存。
- NPZ 中 `gt` 和 `single` 均按 [T,X,Y,Z] 保存。掩码恢复示例为 `np.unpackbits(data["rejected"], axis=1, count=np.prod(data["gt"].shape[1:])).reshape(data["gt"].shape)`，`placed` 同理。样本 ID 按 `samples` 对齐。源帧位姿和微秒时间戳按 `source_tokens` 对齐。
- PNG 左、中图选每列最高占用体素。无命中且至少一格有空闲证据时显示 Free。右图按列汇总变化，拒绝、与单帧空闲冲突、填补未知依次优先。图例数字统计三维体素。冲突可能来自原单帧射线、动态回放、跨时刻遮挡或误配。覆盖率和冲突量均不能直接解释为准确率。
