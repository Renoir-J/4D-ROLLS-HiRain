# CMT-L 与人工框锚定的多帧对照

## 输入与推理

使用 [CMT-L 配置](https://github.com/junjie18/CMT/blob/d3b1d782ba791f28ae72cedcd069ff4ab2cbcb06/projects/configs/lidar/cmt_lidar_voxel0075_cbgs.py) 和作者的 [lidar_voxel0075_epoch20.pth](https://drive.google.com/file/d/1Rj-GNKND3x-7AA5SrFLHbE1ZCt8yW5bt/view)。权重大小 201587067 字节，SHA-256 为 `e2a82a8b8d8bad911e315db94e19642bf2141e5eb15da5d9ac8041febb1ce74f`。权重与原始数据不进 Git。安装 requirements-multiframe.txt，使用支持 weights_only 的 PyTorch。

`rolls/cmt` 是仅支持这份 checkpoint、batch 1 的推理移植。保留 0.075 × 0.075 × 0.2 m 体素、10 点上限、16 万体素上限、稀疏残差块、SECOND、FPN、900 个 query、6 层解码、分组任务头和 top 300。NumPy 执行稀疏 gather、矩阵乘和 scatter，PyTorch 执行稠密层与 scaled dot product attention。使用 FP32 和确定的体素截断次序。未与作者 CUDA / spconv / FlashAttention 的输出逐项校验。参考 [模型代码](https://github.com/junjie18/CMT/tree/d3b1d782ba791f28ae72cedcd069ff4ab2cbcb06/projects/mmdet3d_plugin)，特别注意其归一化框的第三维是 log(dx)，第五维为中心 z。

输入为本帧加场景内最近至多 10 帧历史 LiDAR，使用各自标定和位姿转入当前 LiDAR。第五列为距当前时刻的秒数。场景开头不重复补帧。检测缓存 raw 每行按 x、y、z、dx、dy、dz、yaw、vx、vy、score、class_index 保存，中心为几何中心。用世界系位姿变换中心、旋转和速度，尺寸转为 nuScenes wlh。

## 复现

在仓库根目录运行。mini 数据含完整 LiDAR 和关键帧 lidarseg。可按 [多帧说明](multiframe.md) 编译可选 ray 库。Mac 可使用 mps，其他设备可改 cpu 或 cuda。窗口索引从 0 开始，结束帧包含在内。省略 begin 和 end 可跑完整 scene。每次推理第一行打印检测目录。下例使用新目录，避免混用不同版本。

```bash
set -e
for scene in scene-0103 scene-0916 scene-0553; do
  python -m tools.cmt_infer --root local/mini --weights local/lidar_voxel0075_epoch20.pth \
    --device mps --out local/cmt-run --scene "$scene" --begin 17 --end 23
  python -m tools.cmt_compare --root local/mini --segroot local/seg --scene "$scene" \
    --out local/cmt-ab --begin 17 --end 23 --detections local/cmt-run/"$scene"/*
done
python -m tools.cmt_report --root local/mini --out local/cmt-report local/cmt-ab/scene-*/*
python -m unittest discover -s tests
```

## 对照定义

- A 直接调用 Devkit get_boxes。B 用 A 作先验，按类别、中心距离、长宽高、朝向和速度做一对一 Hungarian 匹配。双向均须选择同一检测。分数低于 0.35、邻近备选代价差小于 0.12、两方向不一致或失配，均保留 A。短失配后至多沿检测速度预测 0.16 s，再回到先验。根据两端人工框速度，低于 0.5 m/s 的实例保持原框。
- 两端可见时扣除匹配到的端点检测偏差，残差按 0.55 × score × 4t(1−t) 加权，t 为区间内的相对时间。平移最大 0.35 m，偏航最大 0.12 rad，行人不改偏航。保持 z 和尺寸。单端只允许 0.25 s 内有证据的更新。仅同 ID 且缺一个关键帧才生成桥接先验。单端和桥接都要求分数至少 0.55。不跨 ID 合并，不给孤立检测创建人工 ID，人工关键帧不变。阈值是实验设定。
- 两组只用同一窗口的扫描生成 GT，采用相同的 0.4 m 前向网格、框扩展、点过滤、实测遮挡和射线投票。逐体素核对两组 free 证据一致。关闭额外运动过滤，以隔离框的影响。没有运行 MapMOS。A.npz 和 B.npz 中 gt 为 [T,X,Y,Z]，samples 为相同顺序的 sample token。不可与全场景、其他运动过滤配置直接混算。
- 留一时逐个隐藏内部关键帧，在只含前后两个 sample 及其标注的 Devkit 视图中重新插值、双向关联。两组均不使用原来的中间人工框、轨迹速度、缺口表或 lidarseg。仍使用真实点云做检测。预测后才读取隐藏框，按两端同 ID 统计中心距离、偏航及漏框。该代理区间约 1 秒，常规插值区间约 0.5 秒。每个实例在不同帧分别计数，样本并非独立。
- 静态残留代理分母为落入被隐藏的原始人工框且两端速度达到阈值的点数，分子为其中仍分到静态池的点数。框内含路面等静物，框外也可能有漏标。另记人工框外被删除的点。均无独立逐点运动真值。实际中间帧只报告修正量和体素变化，无法由差异量判定优劣。
- scene-0103 和 scene-0916 属于 mini_val，scene-0553 属于 mini_train，可能与检测器训练集重叠。具体训练样本未独立核实。summary.json 分列所有场景和 mini_val。轨迹图展示各窗口两端可见实例的最大位置改动，体素图展示变化最多的目标帧，均为示例。

## mini 实测结果

2026-12-18 在 Mac 上以 MPS 执行稠密层，使用上述 17–23 窗口。共 184 次推理，其中 163 帧非关键扫描，21 帧关键扫描。检测历史另计。21 个目标使用所在窗口的全部 61 或 62 帧。用 15 个内部关键帧分别做留一。单独复测 scene-0553 第 20 帧，CPU 与 MPS 在 0.35 阈值以上均有 28 个检测，按置信度排名配对的最大中心坐标分量差小于 0.1 mm。

| 场景 | 双端运动框数 | 平均平面误差 A → B（cm） | 框内残留点 A → B | 占用或标签发生变化的体素 |
|---|---:|---:|---:|---:|
| 0103 | 124 | 4.73 → 5.66 | 59 → 22 | 264 |
| 0553 | 108 | 12.44 → 12.67 | 6 → 3 | 435 |
| 0916 | 19 | 4.86 → 6.02 | 0 → 0 | 7 |
| 总计 | 251 | 8.06 → 8.71 | 65 → 25 | 706 |

- 9710 个非关键帧基准框中，1908 个被修正，7802 个保持原值。另补入 17 个实例与扫描的组合。74 个基准框因前后向分配不一致而回退。没有独立中间帧 ID 真值，不能据此计算 ID switch 率。
- 运动框中 64 个平面误差下降、102 个上升、85 个不变。平均偏航绝对误差由 0.592° 变为 0.645°。只看两个 mini_val 场景，143 个运动框的平均平面误差为 4.75 → 5.71 cm，框内残留为 59 → 22 / 3033 点。
- 汇总 4698 个运动框内点，残留率 1.38% → 0.53%。减少的 40 个点中有 37 个来自 0103。人工框外被划走的点数从 7409 增到 7429。不能直接解释为全场景动点过滤效果。
- 两组共同的 21 个目标帧里，B 比 A 增加 263 个占用、失去 217 个占用。两组空闲射线证据逐格相同，人工关键帧 BBox 和直接命中均保留。结果支持继续保留 A 作为默认对照，不能证明 B 普遍更准确。

## B 全量交付检查

`tools.render_b_gt` 仅读取 B.npz 中的 gt、samples，默认画场景中间的关键帧，可传零起始序号。左侧 BEV 取最高命中，右侧绘制占用体素的可见表面。文件名上的 B 表示采用 CMT-L 锚定流程。0、255 分别为空闲和未知。

```bash
python -m tools.render_b_gt results/scene-0001/B.npz preview.png --frame 12
python -m tools.package_b_gt results local/nuscenes/v1.0-trainval delivery
```

打包命令针对 a63a752 的 B 全量生产协议。输入包括验证作业产生的 verified.json、各场景 B.npz 与 summary.json，以及用于复核场景和样本时间顺序的 scene.json、sample.json。验证 850 个场景、34149 个唯一关键帧、网格结构、标签值、扫描序列、参数及 SHA-256。按场景封装 B.npz、summary.json 和代表帧 preview.png，独立压缩包可分别解压。每个场景可通过第一条命令渲染任意帧。manifest.json 给出分包校验值、标签直方图、渲染所用的关键帧及其 sample token。交付不含原始点云、模型权重或单帧 GT。

## 双 GPU 推理与 CPU 后处理

本次 trainval 流程由 `tools/h2` 的 Slurm 脚本驱动，限制一张 GPU 一个任务、数组最多两路。检测阶段用 torch CUDA 体素化，spconv-cu124 的 Native 算法执行 21 次稀疏卷积，稠密主干和检测头均在同张 GPU 上。点云读取和历史姿态变换在主机上。无 CUDA 或 spconv 时直接失败，绝不回退到纯 CPU 推理。

- 集群工作目录与上一版输出隔离，父目录提供权重、lidarseg、traverse.so，上两级提供 data/nuscenes 和 env/cpu。setup.sh 建独立 Python 3.12、PyTorch 2.6.0、CUDA 12.4、spconv 2.3.8 环境。meta.sh 在 meta-code 下用 cmt_shards 分出 85 份元数据。每份包含 10 个完整场景。
- probe.sh 在 probe-code 下运行真实三帧预检。比较 CPU 和 GPU 的 BEV 相对 L2 以及同类匹配框的中心、尺寸、朝向、速度和分数。阈值在 tools/cmt_probe.py。额外预热后重复三轮，记录纯推理每秒帧数、显存峰值与执行的 CUDA 卷积数。仅成功后写 gate.json。该比较的 CPU 参考是本仓库的移植，未与上游 CUDA 实现做直接对照。
- 生产源码放在 release，revision.txt 记录其 Git 提交。预检、元数据、数据任务编号分别保存在 probe.id、meta.id、data.id。运行 bash release/tools/h2/submit.sh 提交带依赖的检测、后处理与验证。已存在的编号会复用。CPU 用 aftercorr 等待同编号检测分片，校验等待整个后处理数组成功。只有 gate.json、数据和分片标记齐全，且模型指纹一致时，才允许全量推理。
- 每 40 次扫描写一个检测缓存，包含 token、原始检测数和 11 列预测矩阵。按输入点云内容、元数据、模型和版本隔离，写完回读并原子替换。每个场景完成后写带 SHA-256 的 complete.json，后处理独立校验。作业重启会复用已有的完整分块。只重试确认失败的分片，不同时启动第二个检测数组。对已损坏分块，在重算前仅隔离对应文件和失效标记。
- CPU 执行双向关联、实例回放、静态拼接和多帧射线，语义与阈值保持不变。只输出 B。场景 summary 记录 backend 为 cuda-spconv，post_backend 为 cpu。verified.json 要求场景、目标及全部源扫描数量一致。打包会拒绝混用不同版本、不同预检或不同推理后端的结果。交付仅含 B、校验信息与渲染，检测缓存留在集群。
