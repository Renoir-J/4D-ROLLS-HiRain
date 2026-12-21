# nuCraft mini 几何可见性

本实验从 [V2AI/nuCraft 的 occupancy_0.2.tar.gz](https://huggingface.co/datasets/V2AI/nuCraft/tree/ecbfb7cf3442e0f6e58493086ad39e7e37eb5985) 读取原生 0.2 m 语义体素。使用 nuScenes v1.0-mini 的 LIDAR_TOP sample_data token 关联，独立于早期 B 组 CMT-L 与多帧射线否决。仅包含部分帧的包以 partial.json 标记。完整包要求 manifest.json 有 404 个唯一关键帧。HTML 只展示示例。

## 几何与语义

- 原始文件是小端 int16 四列 [iz, iy, ix, lidarseg_id]。按 LiDAR 轴处理，边界下限为 (−51.2, −51.2, −5.0) m，中心为下限加 0.2 × (索引 + 0.5)。依据实测回波与语义投票对照交换轴、改用 Ego、上下平移一格和半格偏移，计数见 alignment。该对照检查配准，不能用于声称模型精度。
- 将所有占用中心用原始外参变换到 LIDAR_TOP 时刻的 Ego。X 向前、Y 向左、Z 向上。目标半开区间 X [0,51.2)，Y [−25.6,25.6)，Z [−1.8,3.8)。按中心落格，旋转离散化可能形成小孔或多个点落入同一格。保留已落入的占用，空格只有八个角都在数据范围内才可作为候选空闲。
- 导出使用 0 空闲、1 地面、2 障碍物、3 前景、255 未知，优先级 3 > 1 > 2。按 nuScenes lidarseg 编码将 1–8 的动物和行人、14–23 的车辆映射为 3，24–27 的平坦地物映射为 1，9–13 和 28–30 映射为 2。0 噪声和 31 自车只在没有确定类别时为 255。动物、路缘人行道、地形、可移动路障的归类是项目映射假设。该导出与仓库旧版内部类别编号不同，训练前需显式映射。
- 单帧虚拟射线从六路传感器各自时间戳对应的实际位置出发，转换到统一 Ego。前方裁剪区外的 4 m 后向缓冲保留原点和遮挡。按 0.2 m 格中心发射 DDA 射线，记录所经空格和最近命中，遇到未知即停止。不同射线可从其他方向命中同一体素。LiDAR 水平 360°，雷达沿各自朝向假设水平 120°，不限制俯仰，不建模反射、穿透、多径或真实传感器探测率。
- 0.4 m 从 2×2×2 子格合并。占用按优先级取胜，只继承同类获胜子格的可见性。八格全空且同一传感器全可见才可作为对应传感器的可见空闲。无占用且含未知的格子保留未知。完整占用与 LOS 分离，未观测空格不应直接当作可见 Free 训练。

## 文件

每个 scene 目录中的 NPZ 文件以 LiDAR token 命名。gt02 和 gt04 分别为 [256,256,28] 与 [128,128,14]，轴序 XYZ。semantic_bits02 和 semantic_bits04 为 uint32，位 k 表示该格包含原始类别 k。los02 和 los04 为 uint8，位 0 为 LiDAR，位 1–5 依次为前、左前、右前、左后、右后雷达。origin_valid 是按同序排列的六个布尔值。若传感器原点恰好落在重建占用或未知格内，该传感器本帧标为无效，所有可见位为零。该处理不改变完整占用。to_ego 保存六组变换矩阵，sensor_ts_us 为原始时间戳。

```python
import numpy as np
with np.load(path, allow_pickle=False) as a:
    full = a["gt02"]
    lidar = (a["los02"] & 1) != 0
    radar = (a["los02"] & 62) != 0
    radar_target = np.where(radar, full, 255).astype("uint8")
```

BEV 列投影优先显示前景和障碍物，地面在其下。蓝色表示柱内存在空格且没有可显示的占用，在可见性视图中还需该空格可见。下排三维只画占用。表面比例的分母为当前分辨率完整 GT 的非空且非未知体素数。

## 复现

将 mini 对应的 404 个原生 bin 放入单独目录。也支持由原生数据按 ZYX 填入 [40,512,512] 的 uint8 数组后 XZ 无损压缩的传输格式，数组 0 表示无记录，其余值为原始类别加一。该格式要求配套的归档与逐帧校验记录。

```bash
c++ -O3 -std=c++17 -shared -fPIC rolls/multiframe/los.cpp -o /tmp/nucraft-los.so
python -m tools.nucraft_los "$MINI" "$SEG" "$SPLITS_PY" "$BINS" /tmp/nucraft-los.so "$OUT"
python -m tools.nucraft_gallery "$OUT" "$EXPORT"
python -m unittest tests.test_nucraft_los
```

抽样运行需在生成和渲染命令末尾分别加 --partial。为避免混用缓存，修改 FOV、标定或输入版本后使用新输出目录。

## 同帧 Radar 比较

用 `python -m tools.nucraft_radar_view "$OUT" "$PCD" paired-404.html` 从完整导出和两份 PCD 对照目录构建离线查看器。PCD 目录的 frames.csv 应包含 scene、index、token、lidar、before_102.4m、after_51.2m 和对应的 _points 计数列。程序逐帧核验短量程点正好等于长量程中 X < 51.2 的点。右半区无 GT，训练时应忽略。
