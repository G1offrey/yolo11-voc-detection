# -*- coding: utf-8 -*-
"""实验八 YOLO11n 在 VOC2007 B档子集上的 GPU 训练入口。

用法示例：
  # 冒烟（2轮）
  python train_voc.py --epochs 2 --name voc_smoke
  # 测速（1轮）
  python train_voc.py --epochs 1 --name voc_speedtest
  # 正式（20轮）
  python train_voc.py --epochs 20 --name voc_b_adamw
  # 断点续训
  python train_voc.py --resume D:/yolo_exp8/runs/voc_b_adamw/weights/last.pt

关键决策（2026-12-31 用户拍板）：
- 权重初始化：D:/yolo_exp8/weights/yolo11n.pt（COCO预训练微调；VOC 20类与COCO 80类不同，
  ultralytics 的 intersect_dicts 只加载形状匹配的骨干/颈部权重，20类分类头自动重新初始化）。
- 优化器：显式 AdamW（不用 auto；auto 在迭代>1万步时会选 MuSGD，且会忽略 lr0）。
  注意 ultralytics 中 AdamW 的 lr 直接取 lr0，default.yaml 的 0.01 是 SGD 口径，
  AdamW 按官方注释用 1e-3；betas=(momentum,0.999)，因此 momentum 显式给 0.9。
- 余弦退火：cos_lr=True，lrf=0.01（末轮学习率 = lr0*0.01 = 1e-5）。
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# 教师仓库位置：让脚本从任意目录启动都能 import 本地 ultralytics 8.4.51
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), "实验程序", "实验八 基于YOLO网络的目标识别实验")
if not os.path.isdir(REPO):
    sys.exit("【错误】找不到教师仓库：%s" % REPO)
sys.path.insert(0, REPO)
# 工作目录设为纯ASCII的权重目录：ultralytics 的 AMP 自检会在 cwd 找/下 yolo26n.pt，
# 提前放好即可跳过慢速下载；同时不往教师仓库里写任何缓存文件。
WORKDIR = r"D:/yolo_exp8/weights"
os.chdir(WORKDIR)

from ultralytics import YOLO  # noqa: E402

WEIGHTS = r"D:/yolo_exp8/weights/yolo11n.pt"
DATA = r"D:/yolo_exp8/datasets/voc_b.yaml"
PROJECT = r"D:/yolo_exp8/runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="voc_b_adamw")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--cos-lr", action="store_true", default=True)
    ap.add_argument("--no-amp", action="store_true", help="关闭AMP混合精度（诊断用）")
    args = ap.parse_args()

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        return

    model = YOLO(WEIGHTS)
    model.train(
        data=DATA,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        cos_lr=args.cos_lr,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        seed=args.seed,
        deterministic=True,
        plots=True,
        project=PROJECT,
        name=args.name,
        exist_ok=True,
        amp=not args.no_amp,
        pretrained=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
