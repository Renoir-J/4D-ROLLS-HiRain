"""Render G4–G6 from measured evidence only. Missing or mixed records must fail."""
import argparse
import json
from pathlib import Path

from rolls.common import file_hash, read_json
from rolls.data.prepared import Prepared
from rolls.eval.paired import scene_comparison
from rolls.report import fmt, report, table
from tools.dashboard import dashboard


def pct(v):
    return "NA" if v is None else f"{v:.2%}"


def record(ds, stage):
    folder = ds.root/stage
    result = read_json(folder/"evaluation.json")
    if (result["frames"] != len(ds.splits["val"]) or result["val_hash"] != ds.hashes["val"]
            or result["data_hash"] != ds.hash or file_hash(folder/"best.pt") != result["checkpoint"]):
        raise ValueError(f"Stale validation results for {stage}")
    return result


def protocol(ds):
    file = ds.root/"protocol.json"
    if file.exists():
        version = read_json(file)["version"]
        source = f"nuScenes {version}"
        if version.endswith("mini"):
            source += "，仅用于小样本诊断"
    else:
        source = "合成样本" if ds.cfg.get("synthetic") else "本地清单"
    return f"{source}。训练、开发、验证分别为 {len(ds.splits['train'])}、{len(ds.splits['dev'])}、{len(ds.splits['val'])} 帧。验证样本哈希 `{ds.hashes['val']}`。"


def training(ds, stages):
    lines = []
    retries = 0
    for stage in stages:
        settings = read_json(ds.root/stage/"settings.json")
        summary = read_json(ds.root/stage/"summary.json")
        if summary["planned"] != summary["completed"] or settings["split_hash"] != ds.hash:
            raise ValueError(f"Incomplete or mismatched {stage}")
        logs = [json.loads(s) for s in (ds.root/stage/"steps.jsonl").read_text().splitlines()]
        if len(logs) != summary["completed"]:
            raise ValueError(f"Missing updates for {stage}")
        repeated = sum(r.get("overflow_retries", 0) for r in logs)
        retries += repeated
        lines.append([stage, len(logs), settings["batch"], settings["accumulation"], settings["lr"],
                      fmt(logs[0]["loss"]), fmt(logs[-1]["loss"]),
                      fmt(max(r["peak_mib"] or 0. for r in logs), 1), repeated])
    result = table(["模型", "更新", "批量", "累积", "学习率", "首步损失", "末步损失", "显存 MiB", "AMP 重试"], lines)
    if retries:
        result += (f"\n\n混合精度梯度溢出共触发 {retries} 次重试。训练器降低缩放系数并恢复采样器状态，"
                   "使用同一组样本重新计算。更新数只包含成功执行优化器的步骤。")
    return result


def geometry(ds):
    data = {s: record(ds, s) for s in ("stage1", "stage2")}
    info = read_json(ds.root/"stage2"/"summary.json")
    if not info["teacher_frozen"]:
        raise ValueError("No frozen teacher evidence")
    teacher = read_json(ds.root/"teacher"/"settings.json")
    if teacher["split"] != "train" or teacher["frames"] != len(ds.splits["train"]):
        raise ValueError("Teacher split mismatch")
    rows, depth = [], []
    for stage, r in data.items():
        for window in ("full", "near", "far"):
            if window not in r["metrics"]:
                continue
            m = r["metrics"][window]["threshold"]
            rows.append([stage, window, r["selection"]["threshold"], pct(m["iou"][1]), pct(m["precision"][1]),
                         pct(m["recall"][1]), m["matrix"][1][0], m["matrix"][0][1]])
        g = r["geometry"]
        depth.append([stage, fmt(g["cd"]), fmt(g["mae"]), fmt(g["rmse"]), fmt(g["absrel"]), pct(g["miss"]),
                      g["hits"], g["rays"], g["frames_cd"]])
    s1, s2 = (d["metrics"]["full"]["threshold"]["iou"][1] for d in data.values())
    paired = scene_comparison(data["stage1"], data["stage2"])
    replay = None
    audit = ""
    path = ds.root/"reports/geometry_replay.json"
    if path.exists():
        replay = read_json(path)
        if (replay["val_hash"] != ds.hashes["val"] or replay["frames"] != len(ds.splits["val"])
                or replay["scenes"] != paired["scenes"] or replay["mismatched_scenes"] or replay["hard_changes"]):
            raise ValueError("Invalid geometry replay")
        for stage in data:
            if (replay["weights"][stage] != file_hash(ds.root/stage/"radar.pt")
                    or replay["evaluations"][stage] != file_hash(ds.root/stage/"evaluation.json")
                    or not 0 <= replay["max_difference"][stage] <= 1e-5):
                raise ValueError(f"Geometry replay mismatch for {stage}")
        audit = (f"**原始雷达复算**　用两个独立推理权重，从原始 PCD 重新对齐 {replay['frames']:,} 帧。"
                 f"整图与分块的最大概率差为 {max(replay['max_difference'].values()):.3g}，硬标签差异为 0。"
                 f"预测后用独立评分代码读取稀疏标签，{paired['scenes']} 个场景的两阶段混淆矩阵全部一致。"
                 "[校验记录](geometry_replay.json)")
    raw1, raw2 = (pct(d["metrics"]["full"]["sc"]["iou"][1]) for d in data.values())
    spread = ""
    if paired["interval95"] and paired["scenes"] >= 10:
        lo, hi = paired["interval95"]
        spread = (f"将整个场景配对、有放回抽样 {paired['draws']:,} 次，每次先累加混淆矩阵再求 IoU 差。"
                  f"有效抽样 {paired['valid_draws']:,} 次，增量的 95% 分位区间为 {100*lo:+.2f} 至 "
                  f"{100*hi:+.2f} 个百分点。仅描述当前权重下的场景抽样差异，未估计不同训练种子的影响。")
    far = [r["metrics"].get("far", {}).get("threshold") for r in data.values()]
    distance = ""
    if all(far):
        distance = (f"远场召回从 {pct(far[0]['recall'][1])} 变为 {pct(far[1]['recall'][1])}，"
                    f"误占从 {far[0]['matrix'][0][1]:,} 变为 {far[1]['matrix'][0][1]:,}。")
    limit = data["stage1"]["beam_limit"]
    notes = f"每帧最多等间隔取 {limit} 束" if limit else "逐帧使用全部范围内回波"
    head = "单帧五雷达" if ds.cfg.get("dataset") == "nuscenes" else "单帧雷达"
    text = f"""{protocol(ds)}

{head}几何网络的占用 IoU 从 **{pct(s1)}** 到 **{pct(s2)}**，变化 {(s2-s1)*100:+.2f} 个百分点。阈值在开发集按非空 IoU 冻结。近场为前向 0–25.6 m，远场为其余前向区域，侧向覆盖不变。

{table(["模型", "窗口", "阈值", "IoU", "精确率", "召回率", "漏检", "误占"], rows)}

{distance}

**分场景复核**　{paired['scenes']} 个场景中，Stage 2 相对 Stage 1 的非空 IoU 上升 {paired['improved']} 个，持平 {paired['tied']} 个，下降 {paired['declined']} 个，无法计算 {paired['undefined']} 个。{spread}

两阶段都直接取二类概率最大值时，IoU 从 {raw1} 变为 {raw2}。该诊断不使用开发集阈值。Stage 2 同时增加训练步数和教师监督，差值不能单独归因于蒸馏。

{audit}

{table(["模型", "CD m", "MAE m", "RMSE m", "AbsRel", "未命中", "命中", "射线", "有效 CD 帧"], depth)}

{notes}。从 LiDAR 原点沿实测方向自 0.5 m 起，每 0.2 m 取首个超过阈值的体素，直到离开网格。深度误差只计命中射线，未命中单列。CD 为双向欧氏最近邻均值的半和，再按有效帧等权平均。召回变化会改变参与误差统计的样本，需同时观察未命中率。

{training(ds, ["stage1", "teacher", "stage2"])}

Stage 1 以偏移 {ds.cfg['ray_offset']} m 的连续查询对和两级最高高度监督，每帧采样 {ds.cfg['pairs']} 对，数量不足时有放回采样。LiDAR 教师只见训练场景，利用回波对和可见体素学习几何。Stage 2 在原几何损失外，对成对查询及已观测体素做软 BCE。冻结前后参数指纹相同。原文未固定的实现选择见配置、训练日志与 README。

[Stage 1 逐帧数据](../stage1/frames.json) · [Stage 2 逐帧数据](../stage2/frames.json) · [推理权重](../stage2/radar.pt)"""
    report(ds.root, "G4", "两阶段几何复现", "训练与验证完成", text,
           dict(results=data, teacher_frozen=True, paired=paired, replay=replay))


def semantic_row(name, r):
    m = r["metrics"]["full"]
    native, old = m.get("native"), m.get("legacy")
    return [name, r["step"], pct(m["sc"]["iou"][1]), pct(m["threshold"]["iou"][1]),
            *([pct(old["iou"][2]), pct(old["iou"][1]), pct(old["miou"])] if old else ["NA"]*3),
            *([pct(i) for i in native["iou"]]+[pct(native["miou"])] if native else ["NA"]*5)]


def semantics(ds):
    stages = ["probe", "joint", "joint_dev", "binary", "direct", "conditional", "direct_dev", "conditional_dev"]
    results = {k: record(ds, k) for k in stages}
    model = results["joint_dev"]
    check = read_json(ds.root/"joint_dev"/"deployment.json")
    if (check["files"] != len(ds.splits["val"])*4 or check["mismatches"] or check["hard_changes"]
            or check["max_difference"] > 1e-5 or file_hash(ds.root/"joint_dev"/"radar.pt") != check["model_sha256"]):
        raise ValueError("Export verification failed")
    choice = read_json(ds.root/"joint_dev"/"selection.json")
    sampled = [[json.loads(s)["samples"] for s in (ds.root/k/"steps.jsonl").read_text().splitlines()]
               for k in ("binary", "direct", "conditional")]
    if not sampled[0] == sampled[1] == sampled[2]:
        raise ValueError("Per-update supervision counts differ across matched-budget controls")
    m = model["metrics"]["full"]
    selection = table(["候选", "步数", "开发集占用类 mIoU", "Obstacle IoU", "Foreground IoU", "Ground IoU"],
                      [[c["weights"], c["step"], pct(c["miou"]), *map(pct, c["iou"][1:])] for c in choice["candidates"]])
    identical = [s for s in ("joint", "direct", "conditional")
                 if results[s]["checkpoint"] == results[s+"_dev"]["checkpoint"]]
    for s in identical:
        if results[s]["metrics"] != results[s+"_dev"]["metrics"]:
            raise ValueError(f"Non-reproducible predictions for {s}")
    dedup = ("、".join(identical) + " 的两种选择规则给出了相同权重。复跑的混淆矩阵一致，表中只保留 dev 行。"
             if identical else "")
    summary = table(["模型", "权重步数", "硬标签 SC", "阈值 SC", "兼容 FG", "兼容 BG", "兼容均值", "Free", "Obstacle",
                     "Foreground", "Ground", "占用类均值"], [semantic_row(k, r) for k, r in results.items()
                                                         if k not in identical])
    desc = ("mini 初次按整体损失选权重后出现障碍物召回为零，补充了按开发集占用类均值选择的探索结果。"
            if (ds.root/"protocol.json").exists() and read_json(ds.root/"protocol.json")["version"].endswith("mini")
            else "按预先记录的开发集占用类均值选择语义模型。")
    text = f"""{protocol(ds)}

{desc} 带 dev 后缀的行按开发集占用类均值选择。probe 固定几何网络，只更新条件语义头。joint 加载 probe 后联合微调。binary、direct、conditional 是从头训练的同预算对照，只有这三项适合直接比较架构。

{dedup}

{summary}

**联合模型选择**　{choice['selected']}，只用开发集打分。所有指标先累计混淆矩阵。硬标签 SC 来自四类概率最大类映射，阈值 SC 独立使用占用概率。二值模型的硬标签 SC 使用二类 argmax。

兼容 FG 与原生 Foreground 的数值可能略有不同。兼容口径还纳入只有合并背景标注的体素，在这些位置预测前景会计入误报。原生四类仅在有细标注的体素上评估。

{selection}

{training(ds, ["probe", "joint", "binary", "direct", "conditional"])}

三项从头训练的对照共核对 {len(sampled[0]):,} 步。各步六类监督的采样计数逐项一致。

有效体素 {m['coverage']['total']}，细标注占 {pct(m['coverage']['fine_fraction'])}，四类有效数 {m['native']['support']}。前景召回 {pct(m['native']['recall'][2])}，地面误判为障碍物 {pct(m['ground_as_obstacle'])}，障碍物误判为地面 {pct(m['obstacle_as_ground'])}。合并背景与纯几何标签不进入四类指标。

**部署检查**　仅用对齐雷达和独立权重，复跑 {check['frames']} 帧。整图与分块最大概率差 {check['max_difference']:.3g}，硬标签差异 {check['hard_changes']}。逐项复查 {check['files']} 个导出文件，差异 {len(check['mismatches'])} 个。另有 {check['verified_raw']} 帧重新从原始雷达 PCD 对齐后比对输入。

[雷达权重](../joint_dev/radar.pt) · [四类](../joint_dev/predictions/native) · [三类](../joint_dev/predictions/legacy) · [二值](../joint_dev/predictions/binary) · [几何阈值](../joint_dev/predictions/geometry)"""
    report(ds.root, "G5", "语义、同预算对照与导出", "工程验证通过，语义精度见表", text,
           dict(results=results, choice=choice, verification=check))


def final(ds):
    available = {k: read_json(ds.root/"reports"/(k+".json")) for k in ("G0", "G1", "G2", "G3", "G4", "G5")}
    if any("未通过" in a["status"] for a in available.values()):
        raise ValueError("Prior gate failed")
    if available["G1"]["results"]["hash"] != ds.hash or available["G3"]["results"]["split"] != ds.hash:
        raise ValueError("Earlier gate used a different dataset")
    s1, s2, joint = [record(ds, s) for s in ("stage1", "stage2", "joint_dev")]
    geo = available["G4"]["results"]
    sem = available["G5"]["results"]
    if any(prior["results"][r["name"]] != r for prior, r in [(geo, s1), (geo, s2), (sem, joint)]):
        raise ValueError("Rerun G4 and G5 after changing the evaluations")
    direct, conditional = [sem["results"][s]["metrics"]["full"]["native"] for s in ("direct_dev", "conditional_dev")]
    paired = geo["paired"]
    bundle, download = None, ""
    if (ds.root/"bundle.json").exists():
        bundle = read_json(ds.root/"bundle.json")
        if file_hash(ds.root/bundle["archive"]) != bundle["sha256"]:
            raise ValueError("Archive checksum mismatch")
        for name, stage in [("geometry.pt", "stage2"), ("four_classes.pt", "joint_dev")]:
            entry = bundle["weights"][name]
            if (entry["split"] != ds.hash or entry["stage"] != stage or
                    entry["sha256"] != file_hash(ds.root/stage/"radar.pt")):
                raise ValueError(f"Deployment weights mismatch for {stage}")
        download = (f"[纯雷达推理包](../{bundle['archive']}) · [校验清单](../bundle.json) · "
                    "[分帧输出](../joint_dev/predictions) · [离线交互页](index.html)")
    val = s2["metrics"]["full"]["threshold"]
    m = joint["metrics"]["full"]
    timing = []
    for r in (s2, joint):
        for key in ("network", "end_to_end"):
            row = r["profile"][key]
            timing.append([r["name"], key, fmt(row["p50_ms"], 2), fmt(row["p95_ms"], 2),
                           fmt(row["fps"], 2), fmt(row["peak_mib"], 1)])
    scores = [[k, pct(a["sc"]["iou"][1]), pct(a["legacy"]["iou"][2]), pct(a["legacy"]["iou"][1]),
               pct(a["legacy"]["miou"]), pct(a["native"]["iou"][3]), pct(a["native"]["iou"][1]),
               pct(a["native"]["miou"])] for k, a in joint["metrics"].items() if k not in ("near", "far")]
    errors = []
    for scene, worst in sorted(joint["worst"].items()):
        cm = joint["scene_sc"][scene]
        errors.append([scene, worst["description"], pct(cm["iou"][1]), pct(worst["sc_iou"]),
                       worst["false_positive"], worst["false_negative"], f"[叠图](../joint_dev/errors/{scene}.png)"])
    raw = read_json(ds.root/"protocol.json") if (ds.root/"protocol.json").exists() else {}
    title = raw.get("version", "本地数据")
    radar_path = ds.root/"reports/radar.json"
    radar_note = read_json(radar_path)["note"] if radar_path.exists() else "原始雷达高度字段尚未单独复核。"
    coverage_file = ds.root/"reports/coverage.json"
    if coverage_file.exists():
        coverage = read_json(coverage_file)
        if coverage["missing"] or coverage["leakage"]:
            raise ValueError("Incomplete or overlapping sensor inputs")
        radar_note += " " + coverage["note"]
    initial = "mini 的场景属于 trainval 子集，已用于工程联调和模型选择规则开发。完整集评估时，保留其官方归属。"
    sensitivity = ""
    if title == "v1.0-trainval":
        alt = [r["outside_mini"] for r in (s1, s2, joint)]
        if len({r["hash"] for r in alt}) != 1 or alt[0]["scenes"] != 146:
            raise ValueError("Inconsistent pilot-exclusion analysis")
        compare = []
        for records, scope in (([s1, s2, joint], "官方验证集"), (alt, "剔除 mini 场景")):
            a, b, c = [r["metrics"]["full"] for r in records]
            compare.append([scope, records[0]["frames"], pct(a["threshold"]["iou"][1]),
                            pct(b["threshold"]["iou"][1]), pct(c["sc"]["iou"][1]), pct(c["native"]["miou"])])
        sensitivity = f"""**联调场景敏感性分析**　完整集模型均独立初始化，未加载 mini 权重。mini 训练中的 scene-0553、scene-0796 和 mini 验证中的 scene-0103、scene-0916 出现在官方验证集。下表固定检查点和阈值，额外排除这四个场景，直接对剩余 146 个场景的混淆矩阵重新归约。

{table(["范围", "帧数", "Stage 1 IoU", "Stage 2 IoU", "联合 SC", "联合占用类均值"], compare)}
"""
    geometry_delta = val["iou"][1] - s1["metrics"]["full"]["threshold"]["iou"][1]
    far_note = ""
    if all("far" in r["metrics"] for r in (s1, s2)):
        far1, far2 = [pct(r["metrics"]["far"]["threshold"]["recall"][1]) for r in (s1, s2)]
        far_note = f"前向 25.6 m 以外的召回率从 {far1} 变为 {far2}。"
    metadata = s2["environment"]
    text = f"""{protocol(ds)}

{download}

**两阶段重建**　Stage 1 的占用 IoU 为 {pct(s1['metrics']['full']['threshold']['iou'][1])}，Stage 2 为 **{pct(val['iou'][1])}**，变化 {100*geometry_delta:+.2f} 个百分点。{paired['scenes']} 个验证场景中有 {paired['improved']} 个上升。Stage 2 精确率 {pct(val['precision'][1])}、召回率 {pct(val['recall'][1])}，CD {fmt(s2['geometry']['cd'])} m，未命中率 {pct(s2['geometry']['miss'])}。{far_note}误差和近远场见 [G4](G4.md)。

**四类扩展**　联合模型以四类 argmax 映射后的 SC IoU 为 **{pct(m['sc']['iou'][1])}**，占用类平均 IoU 为 **{pct(m['native']['miou'])}**。前景召回率 {pct(m['native']['recall'][2])}。按占用概率独立阈值化所得 SC IoU 为 {pct(m['threshold']['iou'][1])}，不替代硬标签主结果。[G5](G5.md) 同时列出未使用预训练的同预算模型。

**同预算对照**　从头训练的直接四类与条件语义模型，三种占用类 mIoU 分别为 {pct(direct['miou'])} 和 {pct(conditional['miou'])}，前景 IoU 分别为 {pct(direct['iou'][2])} 和 {pct(conditional['iou'][2])}。联合模型的前景 IoU 为 {pct(m['native']['iou'][2])}，包含额外预训练。三种模型均按开发集规则选权重，未根据验证集得分更换交付模型。

{table(["窗口 m", "SC", "兼容 FG", "兼容 BG", "兼容均值", "Ground", "Obstacle", "占用类均值"], scores)}

**评测边界**　车辆坐标，五雷达各一个关键帧，XYZ 输入，未累积历史扫描。推理仅依赖雷达、标定与位姿。单帧 LiDAR 回波配合 lidarseg 去除噪声和自车，将射线穿过的可观测体素当作空闲，终点当作占用，忽略其他区域。原始 1–8 与 14–23 归前景，9–13 与 28–30 归障碍物，24–27 归地面。冲突保留较粗监督。{initial}

**高度信息**　{radar_note}

{sensitivity}

**本地测速**　{metadata['gpu']}，{joint['profile']['precision']}，batch 1，XYZ {ds.grid.shape}，分块 {ds.cfg['chunk']}。预热 20 次，逐次同步 100 次。network 含网络编码、整图查询与概率。end_to_end 另含 {joint['profile']['input']}、ROI、拷贝、硬解码与回传，不含写盘。显存为框架峰值分配量。

{table(["模型", "范围", "P50 ms", "P95 ms", "FPS", "显存 MiB"], timing)}

**分场景错误**　按主输出的 SC IoU 选择每个场景最差的帧。橙色误占，粉色漏检，绿色命中。图为俯视投影，数值按三维体素统计。

{table(["场景", "场景描述", "场景 SC", "最差帧 SC", "误占", "漏检", "样例"], errors)}

**公开报告值**　仅用于背景说明。MSC 射线协议、nuScenes-Occupancy 稠密 16 类标注与此处单帧可见体素不可直接比较。下表数字来自复现计划第 5 节及附录 A，均未在本机重训。

{table(["数据集", "模型", "公开指标", "速度"], [
    ["MSC", "4D-ROLLS Stage 1", "CD 1.6924，AR 0.1670，L2 3.6246", "未分阶段披露"],
    ["MSC", "4D-ROLLS Stage 2", "CD 1.5920，AR 0.1660，L2 3.5586", "几何估计 33.08 ms"],
    ["nuScenes-Occupancy", "R-SSC-RS", "IoU 20.8%，mIoU 7.5%", "未披露"],
    ["nuScenes-Occupancy", "PointOcc-R", "IoU 21.9%，mIoU 7.4%", "7.5 FPS"],
    ["nuScenes-Occupancy", "R-LiCROcc", "IoU 21.3%，mIoU 8.5%", "9.3 FPS"],
    ["K-Radar 良好天气", "L-CONet", "IoU 25.0%，mIoU 14.4%", "未披露"],
    ["K-Radar 良好天气", "RadarOcc", "IoU 30.4%，mIoU 22.6%", "3.30 FPS"],
    ["K-Radar 良好天气", "RadarOcc 优化", "IoU 29.3%，mIoU 20.9%", "7.46 FPS"]])}

[4D-ROLLS 原文](https://arxiv.org/pdf/2505.13905v1) · [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) · [LiCROcc](https://april.zju.edu.cn/wp-content/papercite-data/pdf/ma2025locro.pdf) · [RadarOcc](https://proceedings.neurips.cc/paper_files/paper/2024/file/b81d83165e3145a2e7d33bb5e33ea913-Paper-Conference.pdf)

公司实测、旧评估器、K1 和 OpenOccupancy 稠密评测均未开展。公司数据与映射未提供，不使用 nuScenes 成绩填充。内部 119 帧单 clip 不作基线。

[环境](G0.md) · [对齐](G1.md) · [回归](G2.md) · [单卡](G3.md) · [几何](G4.md) · [语义](G5.md)"""
    report(ds.root, "G6", title+" 复现与评测", "当前划分实测完成", text,
           dict(gates={k: v["status"] for k, v in available.items()}, data=ds.hash,
                geometry=s2["geometry"], results=scores, timing=timing, errors=errors, bundle=bundle))
    dashboard(ds.root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--gate", choices=["G4", "G5", "G6", "all"], default="all")
    a = p.parse_args()
    ds = Prepared(a.root)
    for key, func in [("G4", geometry), ("G5", semantics), ("G6", final)]:
        if a.gate in ("all", key):
            func(ds)
