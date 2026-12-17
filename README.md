# 4D-ROLLS 单卡复现

主实验在 **nuScenes** 上从头训练两阶段几何网络。独立的四类扩展输出 Free、Obstacle、Foreground、Ground。公司输入适配留在单独的加载器，主实验无需公司数据。推理只需雷达 XYZ 和坐标转换所需的标定与位姿。

这是基于[论文 v1](https://arxiv.org/pdf/2505.13905v1)的独立实现。主评测使用单帧 LiDAR 可观测空间，分开记录体素占用与射线几何误差。MSC 表 I 和 OpenOccupancy 的稠密 16 类基准各有独立协议，不能直接横向比较。

## 快速检查

使用 Python 3.11 和带 CUDA 的 PyTorch。开发环境为 Windows、d2l、PyTorch 2.14.0+cu130 和 RTX 4080 Laptop 12 GB。全部命令在仓库根目录运行。已有依赖可直接复用，缺包时先按本机驱动安装兼容的 PyTorch，再安装 requirements.txt。

~~~powershell
conda activate d2l
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
python -m unittest discover -s tests -v
python -m tools.synthetic
python -m tools.prepare --manifest local/sim/frames.jsonl --out runs/sim
python -m tools.connectivity runs/sim
~~~

测试在临时目录训练微型模型，检查断点恢复、教师冻结、标签映射、掩码、软监督、连续插值和部署导出。合成样本只用于软件检查。

## nuScenes 全量流程

使用已获准使用的 [nuScenes 数据](https://www.nuscenes.org/nuscenes)和 [lidarseg](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html)。只需要单帧关键帧和元数据。下载脚本从官方 S3 读取元数据与十个 keyframes 包，按字节段续传并检查 ETag。解包保留 metadata、RADAR 和 LIDAR_TOP。所有本地目录都在 Git 跟踪范围外。

~~~powershell
New-Item -ItemType Directory -Force local/downloads
curl.exe -fSL https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/utils/splits.py -o local/downloads/splits.py
curl.exe -fSL -C - https://motional-nuscenes.s3.amazonaws.com/public/nuscenes-lidarseg-v1.0/nuScenes-lidarseg-all-v1.0.tar.bz2 -o local/downloads/lidarseg-all.tar.bz2
python -m tools.download
python -m tools.protocol
python -m tools.prepare --out local/seg --seg-archive local/downloads/lidarseg-all.tar.bz2
python -m tools.ingest
python -m tools.reproduce
~~~

已按官方目录准备数据时，可用 `python -m tools.prepare --out runs/trainval --segroot local/seg --workers 4` 替代 ingest。无需调用下载脚本。按需给 protocol、prepare 与 reproduce 传相同的 --root。缺少点级语义时省略 --segroot，使用下方几何命令。split 文件仅通过 AST 读取字面量，执行时保存 SHA-256。

元数据完成后即可运行 protocol。下载分包期间可以分别启动 `python -m tools.ingest --wait` 和 `python -m tools.reproduce --wait`。前者按已验证分包处理，后者只在完整 G1 成功后开始。进度见 ingest.json、progress.json 和 logs。中断后用同样的参数重跑，复用已完成的下载段、已检查的缓存和训练断点。在新目录开展改变配置或划分的实验。

## mini 开发流程

~~~powershell
curl.exe -fSL -C - https://www.nuscenes.org/data/v1.0-mini.tgz -o local/downloads/v1.0-mini.tgz
curl.exe -fSL -C - https://motional-nuscenes.s3.amazonaws.com/public/nuscenes-lidarseg-v1.0/nuScenes-lidarseg-mini-v1.0.tar.bz2 -o local/downloads/lidarseg-mini.tar.bz2
python -m tools.download --mini --root local/mini
python -m tools.protocol --root local/mini --version v1.0-mini --out runs/mini
python -m tools.prepare --out local/seg --seg-archive local/downloads/lidarseg-mini.tar.bz2 --version v1.0-mini
python -m tools.prepare --protocol runs/mini --root local/mini --segroot local/seg --out runs/mini
python -m tools.reproduce --out runs/mini --root local/mini --supervised-batch 4
~~~

mini 的 8 个官方训练场景中，按场景名排序的最后一个作开发集，保留全部 2 个验证场景。trainval 的 700 个官方训练场景按同样规则留 10 个开发场景，保留全部 150 个验证场景。mini 只提供小样本诊断，不能当作全量评测。两套实验分别初始化并训练。

## 分阶段操作

~~~powershell
python -m tools.regress runs/trainval
python -m tools.radar_audit
python -m tools.connectivity runs/trainval
python -m tools.fit runs/trainval --stages stage1 teacher stage2
python -m rolls.eval.validate runs/trainval stage1 stage2 --raw-root local/nuscenes --bench
python -m tools.verify_geometry runs/trainval --raw-root local/nuscenes
python -m tools.accept runs/trainval --gate G4
python -m tools.fit runs/trainval --stages probe joint binary direct conditional --supervised-batch 16
python -m tools.semantics runs/trainval joint direct conditional
python -m rolls.eval.validate runs/trainval probe joint binary direct conditional direct_dev conditional_dev --raw-root local/nuscenes
python -m rolls.eval.validate runs/trainval joint_dev --raw-root local/nuscenes --exports --bench
python -m tools.verify_export runs/trainval joint_dev --raw-root local/nuscenes
python -m tools.bundle runs/trainval
python -m tools.accept runs/trainval
~~~

- Stage 1 用前后成对连续查询和两级高度学习几何。教师独立使用训练集 LiDAR。Stage 2 从 Stage 1 开始，加入冻结教师的软标签。
- probe 仅更新条件语义头，joint 再联合微调。binary、direct、conditional 从头训练，三者的预算、输入、采样与划分相同。
- best.pt 保存开发集最小负对数似然对应权重，教师仅按训练损失保存。last.pt 同时保存优化器、AMP、采样状态和随机数。对四类模型另外比较开发集占用三类 mIoU，保留原模型和带 _dev 后缀的选择结果。冻结阈值后才在验证集统计。
- 没有教师时可单跑 stage1。只有现成二值标签时使用 `python -m rolls.engine.train RUN binary`。只有合并背景监督时不可将两种背景子类作为独立识别结论。

## 独立部署

`python -m tools.bundle runs/trainval` 将两个推理权重、纯推理模块和校验清单打包到实验目录。可在不含训练代码和教师网络的独立目录中使用。

~~~powershell
python -m rolls.infer runs/trainval/stage2/radar.pt local/example.npy --out local/geometry
python -m rolls.infer runs/trainval/joint_dev/radar.pt local/example.npy --out local/semantic
~~~

example.npy 为对齐到参考车辆坐标的 N×3 浮点 XYZ。也可传包含雷达路径、时间戳与外参的单帧 JSON 记录。导出 XYZ 顺序的 uint8 数组。native 为四类 argmax，legacy 将地面并入背景，binary 合并所有占用类，geometry 独立对几何概率阈值化。推理包不含优化器、教师、LiDAR 或 GT。

## 验收与边界

本机每个实验的 reports 目录包含 G0–G6 的 Markdown 与机器可读 JSON、20 组叠图和逐场景错误样例链接。打开 reports/index.html 可离线切换距离窗口和场景，页面引用相邻模型目录的错误图。逐步损失、采样数与资源写到每个模型的 steps.jsonl。逐帧指标与各窗口混淆矩阵见 frames.json 和 evaluation.json。权重、数据、原始计划、定制路径与本机验收材料均不上传。

[评测定义与实现差异](docs/protocol.md) · [自定义输入](docs/adapter.md) · [清单示例](manifests/example.jsonl)

可选容器使用已有 CUDA PyTorch 基础镜像，通过 `docker build --build-arg BASE_IMAGE=your-pytorch-image -t rolls .` 构建。将本地数据与输出挂载为 /work/local 和 /work/runs，使用 --gpus all。G0 通过环境变量 ROLLS_IMAGE_DIGEST 记录部署镜像摘要。当前开发与训练在本地 d2l 进行。
