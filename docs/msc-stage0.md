# MSC-RAD4R 单帧自车运动补偿

Stage 0 为每次扫描生成一个紧凑的逐列变换块。Stage 1 读取原始点云时应用它，保持 Radar 为网络的唯一输入。这个过程不合并相邻帧，也不估计动态物体自身的运动。

## 生成配对与变换

从仓库根目录运行。Stage 0 只需 NumPy、SciPy 和 python-lzf。构建 python-lzf 可能需要 C 编译器及 Python 头文件。Stage 1 使用完整的 requirements.txt。

```bash
python -m rolls.msc.match "$TIMESTAMPS" "$CATALOG" "$PAIRS"
python -m rolls.msc.stage0 --pairs "$PAIRS/pairs.tsv" --inputs "$INPUTS" \
  --raw "$RAW" --out "$OUT"
```

- `TIMESTAMPS` 下每个序列含 `2_LIDAR/timestamp_lidar.txt` 和 `3_RADAR/timestamp_radar.txt`。使用完整原始时间戳，每行依次为帧号、秒和纳秒。
- `CATALOG` 为无表头 TSV，每行依次为相对路径、Drive ID、字节数。相对路径例如 `URBAN_D0/2_LIDAR/PCD/000193.pcd`。同名同内容的源文件预先去重。
- `PAIRS/pcds.tsv` 给出下载子集。下载完成后原始文件须位于 `RAW` 下对应路径。`PAIRS/pairs.tsv` 记录两路文件、扫描起点、Radar 时刻和相对中点的有符号时差，单位均为 ns。
- `INPUTS` 按序列存放 `4_NAVIGATION/{IMU,WHEEL_LEFT,WHEEL_RIGHT}.txt` 和 `5_CALIBRATION_类别/CALIBRATION_CAMERA_{IMU,LIDAR,RADAR}.txt`。
- `OUT` 使用新路径。只有全部序列处理完成才发布 `stage1.jsonl`。保留原始 PCD 和 `OUT` 的相对位置。每个序列有一个 bin，常规帧占 53,248 字节。每条记录保存块的偏移和 SHA-256。另有 `report.json` 及 `excluded.tsv` 记录计数和排除原因。

## 时间和坐标

每帧搜索同序列、距扫描起点加 50 ms 最近的 Radar，等距取较早一帧，绝对时差上限 30 ms。所有时间戳比较均使用整数纳秒。原始扫描起点存入 `scan_start_ns`。补偿参考时刻为实际 Radar 时间。清单中 `lidar_ns` 表示补偿后参考时间，和 `ref_ns`、`radar_ns` 相同。

使用 IMU 的 xyzw 四元数做同半球归一化线性插值。将左右轮速插值到 IMU 时刻，沿 IMU 的前向轴对平均速度做梯形积分，位置做线性插值。保留 LiDAR 与 IMU 间的杆臂。导航覆盖不足、间隔超过 50 ms 或任一轮速绝对值超过 40 m/s 时，剔除涉及无效区间的扫描，避免外推。这两项异常阈值是工程选择。

对于点的时间偏移 t，取 T = inverse(T_WL(t_R)) × T_WL(t_start + t)。T_WL 把 LiDAR 坐标映入世界系。T 的旋转为 R，平移为 d。Stage 1 使用 Rx+d 作为回波，使用 d 作为同一条射线的起点。128×1024 的正常帧按列查表，列内时刻不一致时按真实 t 分组。无回波和非有限点通过同一掩码过滤点和原点。高度监督也使用变换后的点。

原始 Radar PCD 的前向轴为 +Z，参考系为 Radar 时刻的 LiDAR 系。使用每个序列的 Camera 外参组合。实测 RURAL、LOOP、SMOKE 的原始 Radar 标定会将前方目标变到车后。对符合负深度特征的标定，采用平面投影的另一个解，将相机系外参旋转的第 1、3 列及平移取反，保留第 2 列和旋转行列式。报告中的 `radar_branch_corrected` 标识该选择。此修正由点云几何支持，未经独立标定真值确认。URBAN 使用原始标定。

## Stage 1

使用 `--manifest "$OUT/stage1.jsonl"` 运行 `python -m tools.prepare`，设置 `max_dt_ms` 为 30。网格、特征和训练参数仍由本地配置决定。所有记录默认归入 train，尚未分配验证集。需要留出集时按整个序列改 split。Stage 0 不创建模型或优化器，不消耗 GPU。准备完整射线监督缓存前另行检查磁盘空间。

## 实测范围

- 完整时间戳共生成 54,464 对，无重复 Radar。是否保留仍取决于导航覆盖。
- 41 个序列共 48 对在 Waterloo 通过 Stage 0，均为 1,024 列共用列内时间戳。
- URBAN_D0 的 193、339、351、581、617、669、781、795 帧依次匹配 289、508、526、871、925、1003、1171、1192。共验证 700,885 个有效回波。与相同标定和导航输入、SLERP 插值及完整齐次矩阵求逆的参考实现比较，最大点坐标差 0.024 mm，最大原点差 0.000030 mm。这衡量数值实现差异，不能衡量真实标定误差。
- 临时验证网格下界为 (0, −25, −4) m，形状为 (250, 250, 40)，边长 0.2 m，单侧射线偏移 0.1 m。8 帧产生 141,199 对射线和 4,665 个有效高度格，已通过 CPU 随机权重前向检查。该网格仅用于验证。
