# YOLO11 目标检测：PASCAL VOC 2007 按类均衡子集微调

深度学习课程实验八：在 2GB 显存的笔记本上，用 Ultralytics YOLO11n 在 PASCAL VOC 2007 的按类均衡抽样子集上完成训练、测试与逐类精度评估。

> 作者：郭德孝 · 河南工业大学信息科学与工程学院

## 结果摘要

| 项 | 数值 |
|---|---|
| 数据划分 | 训练 2,000 张／验证 300 张／测试 500 张，VOC2007 全部 20 类，每类训练图片不少于 76 张 |
| 模型 | YOLO11n（2,624,080 参数），`yolo11n.pt` COCO 预训练权重微调，20 类检测头重新初始化 |
| 训练配置 | 输入 320×320，batch 2，20 轮，AdamW（lr0=1e-3，cos_lr），关闭 AMP，MX450 2GB 显存约 37 分钟 |
| 验证集（选最优权重） | mAP50 = 0.346，mAP50-95 = 0.210（第 20 轮为最优；曲线未出现平台期） |
| 测试集（500 张，独立） | Precision 0.389，Recall 0.502，mAP50 = **0.391**，mAP50-95 = **0.237** |
| 逐类 AP50 | person 0.679 最高，car 0.600 次之；boat 0.175、chair 0.239、dog 0.245 最低 |
| 主要错误 | 小目标漏检、相似类混淆（dog→cat、cow→sheep）、低阈值误检 |

## 目录结构

```
.
├── README.md                       本文件
├── requirements.txt                依赖（Ultralytics 8.4.51 / PyTorch 2.7+ / python-docx）
└── exp8_yolo/
    ├── train_voc.py                正式训练入口（YOLO11n 预训练微调 + AdamW + 余弦退火）
    ├── build_voc_b.py              VOC2007 按类均衡抽样（B 档）与 XML→YOLO 标签转换
    ├── eval_voc_test.py            测试集总体 mAP 与 20 类 AP 评估，导出 eval_test.json
    ├── predict_voc_test.py         8 张测试图的检测可视化
    ├── train_cpu.py                CPU 冒烟脚本（coco8，早期链路验证）
    ├── 实验报告_源.md              报告唯一内容源
    ├── 实验八_YOLO目标识别_实验报告.docx   报告成品（15 页，6 表 6 图 5 公式）
    ├── 实验计划书.md               实验规模、配置与时间空间预算
    ├── 操作步骤.md                 从数据下载到结果解读的流程
    ├── _构建/                      报告配图、公式与 Word 构建脚本
    ├── report_figs/                报告配图 fig1–fig6
    └── results/
        ├── best.pt                 第 20 轮最优权重（5.4 MB）
        ├── results.csv             20 轮训练/验证损失与 mAP
        ├── args.yaml               训练超参存档
        ├── results.png             训练过程曲线（Ultralytics 自动生成）
        ├── BoxPR_curve.png         测试集查准率—查全率曲线
        ├── eval_test.json          测试集总体指标与 20 类 AP
        ├── confusion_matrix.json   测试集混淆矩阵（20 类＋背景）
        └── sample_stats.json       抽样统计（各类图片数、框数、保底完成情况）
```

## 复现说明

数据与原始训练日志未随仓库分发，按以下步骤重建：

1. 从 PASCAL VOC 官方渠道（`host.robots.ox.ac.uk/pascal/VOC/voc2007/`）下载 `VOCtrainval_06-Nov-2007.tar` 与 `VOCtest_06-Nov-2007.tar`，解压到 `datasets/VOC2007/raw/VOCdevkit/VOC2007`。
2. 运行 `build_voc_b.py`：固定随机种子 42，训练/验证从 trainval 抽取且互不重叠，测试从 test 抽取；生成 `voc_b.yaml` 与 `sample_stats.json`。
3. 下载 `yolo11n.pt` 预训练权重（Ultralytics assets v8.4.0），运行 `train_voc.py --epochs 20 --no-amp --name voc_b_adamw`。
4. 运行 `eval_voc_test.py` 与 `predict_voc_test.py` 生成测试集指标与检测图。

说明：

- 三者脚本（`train_voc.py`、`eval_voc_test.py`、`predict_voc_test.py`）开头的 `REPO` 与 `D:/yolo_exp8` 路径指向本机的教师 Ultralytics 仓库与工作目录，复现时需改为本地路径；也可直接 `pip install ultralytics==8.4.51` 后删除 `sys.path.insert` 一行。
- 关闭 AMP（`--no-amp`）的原因：本机 FP16 验证路径下验证损失出现 `nan`，关闭后恢复有限值且单轮更快（112.8 秒对 123 秒）。
- 报告与配图由 `_构建/` 脚本从 `实验报告_源.md` 生成，脚本内输出目录为本地绝对路径。

## 与实验指导手册的口径差异

手册按 YOLOv3 时代描述（Darknet-53 骨干、416×416、S×S×[B×(5+C)] 检测头、SGD/Adam＋余弦退火）；本实验运行的是 Ultralytics 8.4.51 的 YOLO11n，采用无锚框检测头与分布焦点损失（DFL），损失项为 `box_loss`、`cls_loss`、`dfl_loss`，优化器为显式 AdamW＋余弦退火。报告原理部分只保留共通概念（单阶段检测、骨干—颈部—检测头、NMS、IoU、mAP），实现细节以实际运行的 YOLO11 为准。
