# BDD YOLO11 Uncertainty

本项目基于已安装的 `ultralytics==8.4.42`，面向 BDD detection 数据集，为 YOLO11 bounding box 预测加入：

- Aleatoric uncertainty：来自 YOLO11 DFL/`reg_max=16` 离散分布的离散程度。
- Epistemic uncertainty：测试/推理阶段的 head-only Monte Carlo dropout。
- Baseline 对照：保留原始 YOLO11 训练/验证脚本与同一份 BDD 配置。

代码不修改全局 `site-packages`，而是在项目入口动态 patch Ultralytics。

## 核心设计

YOLO11 detection head 对每个 box side 预测一个长度为 `reg_max=16` 的离散分布。对每个 side：

```text
p(k) = softmax(logits_k)
mu = sum_k p(k) * k
var = sum_k p(k) * (k - mu)^2
u_side = var / (((reg_max - 1)^2) / 4)    # 归一化到 [0, 1]
```

推理时，模型输出 4 个 per-side aleatoric 通道（left / top / right / bottom），而非单个均值。
整体 `u_box = mean(u_left, u_top, u_right, u_bottom)` 仍用于 NMS quality 加权和 assigner。

其中 `u_box` 被限制在 `[0, 1]`。Task-Aligned Assigner 原始评分是：

```text
align = cls_score^alpha * IoU^beta
```

默认 uncertainty 版本把 aleatoric uncertainty 转成定位可靠性：

```text
q = exp(-lambda * u_box)
align = cls_score^alpha * IoU^beta * q^gamma
```

也可以用 `--aleatoric-mode localization` 将 `q` 放入定位项：

```text
align = cls_score^alpha * (IoU * q)^beta
```

主要可改位置：

- DFL 方差计算：[uncertainty_yolov8/metrics.py](/home/gaoyiyang/Downloads/Latest_codex/uncertainty_yolov8/metrics.py)
- Assigner 加权公式：[uncertainty_yolov8/assigner.py](/home/gaoyiyang/Downloads/Latest_codex/uncertainty_yolov8/assigner.py)
- Loss 接入点：[uncertainty_yolov8/loss.py](/home/gaoyiyang/Downloads/Latest_codex/uncertainty_yolov8/loss.py)
- MC dropout 和推理额外通道：[uncertainty_yolov8/patches.py](/home/gaoyiyang/Downloads/Latest_codex/uncertainty_yolov8/patches.py)
- 验证阶段 uncertainty 日志：[uncertainty_yolov8/validator.py](/home/gaoyiyang/Downloads/Latest_codex/uncertainty_yolov8/validator.py)

## 配置文件

BDD 数据：

- [configs/data/bdd100k.yaml](/home/gaoyiyang/Downloads/Latest_codex/configs/data/bdd100k.yaml)

Uncertainty YOLO11:

- `configs/models/yolo11n-bdd-uncertainty.yaml`
- `configs/models/yolo11s-bdd-uncertainty.yaml`
- `configs/models/yolo11m-bdd-uncertainty.yaml`
- `configs/models/yolo11l-bdd-uncertainty.yaml`
- `configs/models/yolo11x-bdd-uncertainty.yaml`

Baseline YOLO11:

- `configs/models/yolo11n-bdd-baseline.yaml`
- `configs/models/yolo11s-bdd-baseline.yaml`
- `configs/models/yolo11m-bdd-baseline.yaml`
- `configs/models/yolo11l-bdd-baseline.yaml`
- `configs/models/yolo11x-bdd-baseline.yaml`

旧的 `yolov8*-bdd-*.yaml` 配置仍保留，显式指定时可以继续用于对照或回滚实验。

## Smoke Test

```bash
python tests/smoke_uncertainty.py
```

该测试会检查模型构建、DFL aleatoric 通道、MC dropout epistemic 通道、custom loss/assigner 和 NMS extra 通道。

我也跑过一次极小 CPU 训练入口烟测，训练和 validation uncertainty 日志链路可运行。注意：Ultralytics 在最后一个 epoch 即使 `val=False` 也会执行 final validation，因此真实 smoke 建议优先用上面的单元 smoke。

## 训练

先用 nano 版本：

```bash
python3 scripts/train_uncertainty.py \
  --model configs/models/yolo11n-bdd-uncertainty.yaml \
  --data configs/data/bdd100k.yaml \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0 \
  --name yolo11n_bdd_uncertainty \
  --pretrained yolo11n.pt \
  --nms-mode uncertainty
```

可调 aleatoric 参数：

```bash
python3 scripts/train_uncertainty.py \
  --aleatoric-lambda 1.0 \
  --aleatoric-gamma 1.0 \
  --aleatoric-mode quality
```

如需从官方 YOLO11 权重迁移：

```bash
python3 scripts/train_uncertainty.py \
  --model configs/models/yolo11n-bdd-uncertainty.yaml \
  --pretrained yolo11n.pt
```

额外 Ultralytics 参数可以继续用 `key=value` 形式追加，例如：

```bash
python scripts/train_uncertainty.py --epochs 50 cos_lr=True close_mosaic=10
```

## 验证与测试

`T=1` 表示关闭 MC dropout，只输出 aleatoric：

```bash
python3 scripts/val_uncertainty.py \
  --model runs/yolo11n_bdd_uncertainty/weights/best.pt \
  --data configs/data/bdd100k.yaml \
  --split val \
  --mc-samples 1
```

开启 epistemic：

```bash
python3 scripts/val_uncertainty.py \
  --model runs/yolo11n_bdd_uncertainty/weights/best.pt \
  --data configs/data/bdd100k.yaml \
  --split val \
  --mc-samples 8 \
  --mc-dropout-p 0.10
```

验证输出会额外包含以下指标：

**整体 aleatoric（4 side 均值）：**

- `uncertainty/aleatoric_mean` / `aleatoric_max` / `aleatoric_conf_weighted`

**Per-coordinate aleatoric（4 个 DFL side 分别统计）：**

- `uncertainty/aleatoric_left_mean` / `aleatoric_left_max`
- `uncertainty/aleatoric_top_mean` / `aleatoric_top_max`
- `uncertainty/aleatoric_right_mean` / `aleatoric_right_max`
- `uncertainty/aleatoric_bottom_mean` / `aleatoric_bottom_max`

**Per-direction aleatoric（水平 = left+right → cx/width；垂直 = top+bottom → cy/height）：**

- `uncertainty/aleatoric_horiz_mean` / `aleatoric_horiz_max`
- `uncertainty/aleatoric_vert_mean` / `aleatoric_vert_max`

**Epistemic（MC dropout，T>1 时有效）：**

- `uncertainty/epistemic_mean` / `epistemic_max` / `epistemic_conf_weighted`

**其他：**

- `uncertainty/detections`

日志示例：

```text
Uncertainty: aleatoric_mean=0.26389 aleatoric_max=0.79455 aleatoric_conf_weighted=0.25734 epistemic_mean=0.00000 epistemic_max=-inf epistemic_conf_weighted=0.00000 detections=1102
  Per-coordinate aleatoric:  left(mean=0.24666, max=0.85105)  top(mean=0.27731, max=0.85556)  right(mean=0.25113, max=0.81627)  bottom(mean=0.28046, max=0.82969)
  Per-direction aleatoric:  horizontal/cx+w(mean=0.24889, max=0.82103)  vertical/cy+h(mean=0.27888, max=0.84263)
```

## 推理

```bash
python3 scripts/predict_uncertainty.py \
  --model runs/yolo11n_bdd_uncertainty/weights/best.pt \
  --source BDD/bdd100k_yolo/images/val \
  --mc-samples 8 \
  --mc-dropout-p 0.10 \
  --save
```

脚本会打印 uncertainty summary，并保存 `uncertainty_predictions.json`，其中包含每个 detection 的 `aleatoric` 和 `epistemic`。

## Baseline 对照

训练原始 YOLO11：

```bash
python3 scripts/train_baseline.py \
  --model configs/models/yolo11n-bdd-baseline.yaml \
  --data configs/data/bdd100k.yaml \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0 \
  --name yolo11n_bdd_baseline \
  --pretrained yolo11n.pt
```

验证原始 YOLO11：

```bash
python3 scripts/val_baseline.py \
  --model runs/yolo11n_bdd_baseline/weights/best.pt \
  --data configs/data/bdd100k.yaml \
  --split val
```

建议比较同一训练设置下的 `mAP50-95(B)`、`mAP50(B)`、P/R，以及 uncertainty 版本额外输出的定位不确定性指标。
