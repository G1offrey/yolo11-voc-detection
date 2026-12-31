# -*- coding: utf-8 -*-
"""
实验八 训练脚本（本机适配版）

与教师脚本的区别：
  教师 train.py  : yolov11.yaml + imgsz=640 + batch=16 + device='0'，需大显卡
  本脚本          : yolo11n.yaml + imgsz=320 + batch=2 + 可选CPU，2GB显存可跑

不修改教师任何文件。用 --smoke 做一步冒烟，确认链路通；去掉 --smoke 才正式训练。

用法：
  python train_cpu.py --smoke              # 冒烟：coco8跑2轮，验证可跑通
  python train_cpu.py --epochs 20          # 正式训练（CPU）
  python train_cpu.py --epochs 20 --device 0   # 等实验七跑完，改用GPU
"""

import argparse
import os
import sys

# 教师仓库位置：与"实验八_YOLO目标识别"同级，在"实验程序"下
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPO = os.path.join(BASE, "实验程序", "实验八 基于YOLO网络的目标识别实验")

if not os.path.isdir(REPO):
    print("【错误】找不到教师仓库：%s" % REPO)
    sys.exit(1)

# 让脚本从任意目录启动都能找到 ultralytics 包
sys.path.insert(0, REPO)
os.chdir(REPO)

from ultralytics import YOLO  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="冒烟模式：2轮，验证链路")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--imgsz", type=int, default=320)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--device", default="cpu", help="cpu 或 0（GPU编号）")
ap.add_argument("--data", default="coco8.yaml")
ap.add_argument("--model", default="yolo11n.yaml", help="从配置训，或从权重微调")
ap.add_argument("--out", default="D:/yolo_exp8/runs",
                help="结果输出目录，必须用纯ASCII路径（ultralytics对中文路径解析有bug）")
args = ap.parse_args()

epochs = 2 if args.smoke else args.epochs

print("=" * 60)
print("实验八 YOLO 训练（本机适配版）")
print("=" * 60)
print("  仓库     :", REPO)
print("  模型     :", args.model)
print("  数据     :", args.data)
print("  图像尺寸 :", args.imgsz)
print("  批量     :", args.batch)
print("  轮数     :", epochs, "(冒烟)" if args.smoke else "")
print("  设备     :", args.device)
print("  输出目录 :", args.out)
print("=" * 60)

model = YOLO(args.model)
model.train(
    data=args.data,
    epochs=epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    device=args.device,
    workers=0,          # 本机CPU上多worker反而抢资源，设0最稳
    project=args.out,
    name="detect_smoke" if args.smoke else "detect",
    exist_ok=True,
    verbose=True,
)
print("训练结束。结果目录：", os.path.join(args.out, "detect_smoke" if args.smoke else "detect"))
