# 本地数据适配

主实验无需公司数据。使用自有标定和原始标签时，从 configs/base.json 派生不跟踪的本地 JSON。路径相对于 JSONL 文件。标签为 XYZ 顺序、与配置形状完全相同的整数 .npy。示例清单仅描述结构，不含真实数据。

- 每行声明唯一 id、clip、split 和可选 scene。至少区分 train 与 val。用 dev 冻结阈值。缺少 dev 时仅使用固定 0.5 并标明。
- radar 和可选 lidar 指向 ASCII 或 binary PCD、具名 .npy、N×3 .npy，或含 fields 和 points 的 JSON。压缩 PCD 需先转标准二进制。可使用 radar_fields 把 x、y、z、valid 或 range、azimuth、elevation 映射到实际字段。RAE 需显式指定 radar_unit 为 deg 或 rad。方位以 +X 朝 +Y 为正，仰角向上为正。额外特征按 features 依次取值，功率、FFT bin、径向速度和绝对速度需独立定义，未做多帧融合。
- 所有时间单位为 ns，外参为 4×4 刚体变换。非同一时刻需给 world_from_ref、world_from_radar 和对应的 world_from_lidar。所有时刻需符合 max_dt_ms。已对齐的输入应保存原始配准记录。
- mapping 以原始编号字符串为键，值可取 free、obstacle、foreground、ground、bg_only、occupied、ignore。255 始终忽略。原始 3 没有默认语义。旧评估器保留地面时使用 legacy_ground=include，若有排除规则则设 mask 并逐帧传原始 legacy_mask。fov 是独立的布尔有效域。
- votes 指向逐 LiDAR 点的 [地面标志, 置信度, 前景标志] 数组。只有独立核验过的 Patchwork++ 结果才能设 votes_verified=true。仅细化合并背景，冲突和低置信度保留粗标签。保留伪标签、冲突与置信度字段，不能充当独立人工地面验证。

~~~powershell
python -m tools.prepare --config configs/local.json --manifest local/company/frames.jsonl --out runs/company
python -m rolls.engine.train runs/company binary
~~~

公司原始分布、地面定义、姿态、拼接、旧评估器和公司容器均需依据实物进一步核验。输出兼容是编号和形状层面的约定，尚未接入原评估器。
