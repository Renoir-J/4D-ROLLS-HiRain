# nuScenes trainval · B 组 LiDAR GT 与 CMT-L 缓存

先按 `delivery-index.json` 逐文件核对字节数与 SHA-256。分卷各自是完整 ZIP，分别解压至 results 和 cache。索引只在所有文件通过本地检查后生成，云端完整性还需对照实际文件检查。

## B 组

`manifest.json` 将 850 个场景映射到 B 分卷。每个场景包含 B.npz、summary.json 和一张包含 BEV 与 3D 的代表帧 preview.png。代表帧序号从零开始，sample 字段给出对应 sample_token。另有三张独立 PNG 供预览。

B.npz 包含 gt、samples、lidar 和 source_tokens。gt 的维度依次为关键帧、x、y、z，坐标系为该关键帧自车坐标系，体素边长 0.4 米。samples 为 34,149 个关键帧在各场景的 sample_token，lidar 为对应的 sample_data token。source_tokens 还包括非关键帧，按时间顺序排列。类别、网格、参数、生产与打包版本见 run-config.json。标签 255 代表未知或忽略。

B 使用 CMT-L 检测和人工关键帧锚定的双向关联。使用全场景射线证据融合，保留直接命中，未启用 MapMOS。此版本的射线融合规则是实验设定。verified.json 记录各场景校验，execution.jsonl 汇总检测与后处理运行记录。耗时字段为最后一次执行记录，包括可能的缓存复用。gpu-preflight.json 为小样本 GPU 数值与吞吐测试。

## 复用检测

`cache-manifest.json` 给出 CMT-L 分卷、场景列表、类别和块顺序。每个场景有 complete.json 和按场景内起始扫描序号命名的 NPZ。先校验 complete.json，再按其中 chunks 的顺序校验各块 SHA-256。各块最多 40 帧，包含当前帧和非关键帧的检测结果，共 331,886 次扫描。输入历史最多为当前扫描之前的十次场景内扫描。

用 numpy.load(path, allow_pickle=False) 读取块。key 应等于 complete.json 的 key 与 summary.json 的 detection_key。用 numpy.split(raw, numpy.cumsum(lengths)[:-1]) 切分帧，每帧对应 tokens 中同下标的 sample_data token。各块 tokens 依次拼接应与 B.npz 的 source_tokens 完全相同。token_sha256 对以换行连接的 UTF-8 token 序列计算，不含末尾换行。

raw 每行依次是 x、y、z、dx、dy、dz、yaw、vx、vy、score、class_idx。位置与尺寸用米，偏航角用弧度，速度用米每秒。坐标系为该帧 LiDAR，类别下标从零开始。转全局坐标时用对应扫描的 calibrated_sensor 与 ego_pose，可参考生产版本 rolls.cmt.tracking.decode。缓存不包含原始点云、模型权重或人工真值框。
