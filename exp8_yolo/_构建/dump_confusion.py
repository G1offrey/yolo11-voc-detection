# -*- coding: utf-8 -*-
"""在测试集上重跑一次 val，把混淆矩阵落成 json 供报告错误分析引用（不重新训练、不覆盖既有图）。"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
REPO = os.path.join(os.path.dirname(BASE), "实验程序", "实验八 基于YOLO网络的目标识别实验")
sys.path.insert(0, REPO)
os.chdir(r"D:/yolo_exp8/weights")
from ultralytics import YOLO
m = YOLO(r"D:/yolo_exp8/runs/voc_b_adamw/weights/best.pt").val(
    data=r"D:/yolo_exp8/datasets/voc_b.yaml", split="test", imgsz=320, batch=4,
    conf=0.001, iou=0.6, device="0", workers=0, plots=True, project=r"D:/yolo_exp8/runs", name="voc_b_test", exist_ok=True, verbose=False)
names = [m.names[i] for i in range(len(m.names))] + ["background"]
mat = m.confusion_matrix.matrix
out = {"names": names, "matrix": mat.tolist()}
p = r"D:/yolo_exp8/runs/voc_b_test/confusion_matrix.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", p, mat.shape)
# 打印每一类被误判到别的类的前三名（行=真值，列=预测）
for i, n in enumerate(names[:-1]):
    row = mat[i]
    fp_bg = row[-1]
    others = sorted([(mat[i][j], names[j]) for j in range(len(names)-1) if j != i], reverse=True)[:2]
    print(f"{n:12s} 真值实例={row.sum():6.0f} 漏检(判背景)={fp_bg:5.0f} 误判: " + ", ".join(f"{nm}:{v:.0f}" for v, nm in others if v > 0))
