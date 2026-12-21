# 4D-ROLLS · Radar-only Conditional

本开发分支采用单阶段端到端训练，模型仅输入 Radar，使用离线 LiDAR OCC GT 监督。请按 [训练骨架说明](docs/conditional-training.md) 准备数据、检查输入、训练与部署。

在仓库根目录执行 `python -m tools.package_training --out dist` 可从当前 HEAD 生成独立训练压缩包。命令仅读取已提交的文件。

<details>
<summary>历史 nuScenes 实验报告与旧版命令（仅供复查，旧训练入口已移除）</summary>

# 4D-ROLLS on nuScenes

[Performance report (PDF)](output/pdf/4D-ROLLS-nuScenes.pdf) · [Interactive 3D viewer (HTML)](output/4D-ROLLS-nuScenes.html)

Download the HTML and open it locally. Compare synchronized 3D views and errors across eight scenes, each with nine consecutive keyframes. Both reports are in Chinese.

An independent PyTorch implementation of [4D-ROLLS](https://arxiv.org/pdf/2505.13905v1) for single-frame radar occupancy. Stage 1 learns from LiDAR rays and two height losses. Stage 2 adds a frozen LiDAR teacher trained on the training split. An optional semantic head predicts free space, obstacles, foreground objects and ground.

Inference uses aligned XYZ points from five radar keyframes. LiDAR and lidarseg provide supervision and evaluation targets. Cameras are used only for visual reference in the analysis report.

![Camera references and height-colored voxel predictions for three nuScenes validation scenes](output/voxel-comparison.png)

## Validation results

The full run uses 690 training scenes, 10 development scenes and all 150 official validation scenes (6,019 frames). Thresholds and checkpoints are selected on the development split.

| Model | Occupied IoU | Occupied-class mIoU | Chamfer distance |
| --- | ---: | ---: | ---: |
| Stage 1 | 14.61% | — | 0.9092 m |
| Stage 2 | 20.12% | — | 0.8048 m |
| Joint fine-tuning | 27.46% | 17.85% | — |
| Direct four-class baseline | 27.62% | 18.35% | — |
| Conditional baseline | 27.74% | 17.87% | — |

Geometry uses a calibrated occupancy threshold. Semantic models use the four-class argmax and merge the three occupied classes for binary IoU. Only observed voxels count. The grid covers 51.2 × 51.2 × 6 m at 0.4 m resolution. Raw nuScenes radar points have zero elevation coordinates. The [evaluation protocol](docs/protocol.md) differs from MSC and dense OpenOccupancy.

## Setup

Run from the repository root. The reference system used Python 3.11, PyTorch 2.14 with CUDA 13.0 and an RTX 4080 Laptop GPU (12 GB). Install a CUDA build of PyTorch compatible with your driver first.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
python -m unittest discover -s tests -v
```

For a data-free smoke test, run `python -m tools.synthetic`, then `python -m tools.prepare --manifest local/sim/frames.jsonl --out runs/sim` and `python -m tools.connectivity runs/sim`.

## Optional multi-sweep ground truth

[Generate and audit multi-sweep LiDAR targets](docs/multiframe.md) with official nuScenes box interpolation, object-local aggregation, optional motion filtering and per-scan ray evidence. The published results use the original single-scan protocol.

## Reproduce the full run

Use [nuScenes](https://www.nuscenes.org/nuscenes) and [lidarseg](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html) under their dataset terms. The downloader verifies the metadata and ten keyframe archives. Keep the archives for the optional camera views.

```powershell
New-Item -ItemType Directory -Force local/downloads
curl.exe -fSL https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/utils/splits.py -o local/downloads/splits.py
curl.exe -fSL -C - https://motional-nuscenes.s3.amazonaws.com/public/nuscenes-lidarseg-v1.0/nuScenes-lidarseg-all-v1.0.tar.bz2 -o local/downloads/lidarseg-all.tar.bz2
python -m tools.download
python -m tools.protocol
python -m tools.prepare --out local/seg --seg-archive local/downloads/lidarseg-all.tar.bz2
python -m tools.ingest
python -m tools.reproduce
```

- **Existing data.** Place metadata and samples in `local/nuscenes`. Skip the downloader and replace ingestion with `python -m tools.prepare --out runs/trainval --segroot local/seg --workers 4`.
- **Resume.** Repeat the interrupted command with the same settings. Use a fresh output directory when changing the split or configuration. Check `progress.json` and `logs/` inside the run directory.
- **Geometry only.** Without lidarseg, omit `--segroot` during preparation. Skip `tools.connectivity`, which tests all four classes, and stop after G4.

<details>
<summary>Run the mini split</summary>

Use the same split definition file as above. Mini reserves one of eight training scenes for development and keeps both validation scenes. It is a separate diagnostic run.

```powershell
curl.exe -fSL -C - https://www.nuscenes.org/data/v1.0-mini.tgz -o local/downloads/v1.0-mini.tgz
curl.exe -fSL -C - https://motional-nuscenes.s3.amazonaws.com/public/nuscenes-lidarseg-v1.0/nuScenes-lidarseg-mini-v1.0.tar.bz2 -o local/downloads/lidarseg-mini.tar.bz2
python -m tools.download --mini --root local/mini
python -m tools.protocol --root local/mini --version v1.0-mini --out runs/mini
python -m tools.prepare --out local/seg --seg-archive local/downloads/lidarseg-mini.tar.bz2 --version v1.0-mini
python -m tools.prepare --protocol runs/mini --root local/mini --segroot local/seg --out runs/mini
python -m tools.reproduce --out runs/mini --root local/mini --supervised-batch 4
```

</details>

<details>
<summary>Run individual stages</summary>

Run the geometry stages after data preparation.

```powershell
python -m tools.regress runs/trainval
python -m tools.radar_audit
python -m tools.pack runs/trainval
python -m tools.connectivity runs/trainval
python -m tools.fit runs/trainval --stages stage1 teacher stage2
python -m rolls.eval.validate runs/trainval stage1 stage2 --raw-root local/nuscenes --bench
python -m tools.verify_geometry runs/trainval --raw-root local/nuscenes
python -m tools.accept runs/trainval --gate G4
```

The probe freezes the backbone. Joint training then updates the full model. The binary, direct and conditional controls start from scratch with matched training budgets.

```powershell
python -m tools.fit runs/trainval --stages probe joint binary direct conditional --supervised-batch 16
python -m tools.semantics runs/trainval joint direct conditional
python -m rolls.eval.validate runs/trainval probe joint binary direct conditional direct_dev conditional_dev --raw-root local/nuscenes
python -m rolls.eval.validate runs/trainval joint_dev --raw-root local/nuscenes --exports --bench
python -m tools.verify_export runs/trainval joint_dev --raw-root local/nuscenes
python -m tools.bundle runs/trainval
python -m tools.accept runs/trainval
```

</details>

## Radar-only inference

Provide an `N × 3` NumPy array in meters in the reference vehicle frame. X points forward, Y left and Z up. Alternatively, save one calibrated [example record](manifests/example.jsonl) as a `.json` file and update its sensor paths.

```powershell
python -m rolls.infer runs/trainval/stage2/radar.pt local/example.npy --out local/geometry
python -m rolls.infer runs/trainval/joint_dev/radar.pt local/example.npy --out local/semantic
```

Outputs are `uint8` arrays in XYZ order. `native` stores four classes, `legacy` merges ground with obstacles, `binary` marks all occupied classes and `geometry` thresholds occupancy independently. The deployment ZIP contains the inference code, two checkpoints and a checksum manifest.

## Outputs

Under `runs/trainval/`, open `reports/index.html` for the dashboard and `reports/G0.md` through `reports/G6.md` for stage checks. Checkpoints, raw data directories and training logs stay local. Only the standalone reports and their preview are tracked under `output/`.

<details>
<summary>Rebuild the published analysis</summary>

Run the following after the full validation pipeline. The HTML includes selected camera references, radar points and voxel grids. The PDF and preview use Playwright with an installed Edge browser and Chinese fonts.

```powershell
python -m tools.occupancy_audit
python -m tools.voxel_report
python -m pip install playwright
python -m tools.print_report --check
```

The narrative describes this run. Recheck the case notes and numerical conclusions before publishing results from different checkpoints.

</details>

For custom data, see the [adapter guide](docs/adapter.md). For Docker, build with `docker build --build-arg BASE_IMAGE=your-pytorch-image -t rolls .` and mount data and outputs at `/work/local` and `/work/runs` with `--gpus all`.

</details>
