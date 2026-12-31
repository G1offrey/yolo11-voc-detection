# -*- coding: utf-8 -*-
"""实验八 报告配图：损失曲线、mAP 曲线、20 类 AP 条形图、检测结果四宫格。

输入全部来自本次实测产物（不重训、不改教师仓库）：
  D:/yolo_exp8/runs/voc_b_adamw/results.csv
  D:/yolo_exp8/runs/voc_b_test/eval_test.json
  D:/yolo_exp8/runs/voc_b_test/BoxPR_curve.png
  D:/yolo_exp8/runs/voc_b_predict/image*.jpg
输出：实验八_YOLO目标识别/report_figs/
"""
import csv
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report_figs")
os.makedirs(OUT, exist_ok=True)

RUN = r"D:/yolo_exp8/runs/voc_b_adamw"
EVAL = r"D:/yolo_exp8/runs/voc_b_test"
PRED = r"D:/yolo_exp8/runs/voc_b_predict"

rows = list(csv.DictReader(open(os.path.join(RUN, "results.csv"), encoding="utf-8")))
ep = [int(r["epoch"]) for r in rows]
tr_box = [float(r["train/box_loss"]) for r in rows]
tr_cls = [float(r["train/cls_loss"]) for r in rows]
tr_dfl = [float(r["train/dfl_loss"]) for r in rows]
va_box = [float(r["val/box_loss"]) for r in rows]
va_cls = [float(r["val/cls_loss"]) for r in rows]
va_dfl = [float(r["val/dfl_loss"]) for r in rows]
m50 = [float(r["metrics/mAP50(B)"]) for r in rows]
m95 = [float(r["metrics/mAP50-95(B)"]) for r in rows]

# 图1 训练与验证损失（左右两栏）
fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), dpi=170, sharex=True)
spec = [("框回归损失", "#1f77b4", "o"), ("分类损失", "#d62728", "s"), ("分布焦点损失", "#2ca02c", "^")]
for ax, series, title in ((axes[0], (tr_box, tr_cls, tr_dfl), "(a) 训练损失"),
                          (axes[1], (va_box, va_cls, va_dfl), "(b) 验证损失")):
    for (name, color, mk), y in zip(spec, series):
        ax.plot(ep, y, marker=mk, ms=3.5, lw=1.5, color=color, label=name)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("训练轮次")
    ax.grid(alpha=0.3)
    ax.set_xticks([1, 5, 10, 15, 20])
axes[0].set_ylabel("加权损失值")
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_loss.png"), bbox_inches="tight")
plt.close(fig)

# 图2 验证集 mAP 随轮次变化
fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=170)
ax.plot(ep, m50, "o-", color="#1f77b4", ms=4.5, lw=1.8, label="mAP50")
ax.plot(ep, m95, "s-", color="#d62728", ms=4.2, lw=1.8, label="mAP50-95")
ax.annotate("0.346", (ep[-1], m50[-1]), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=9.5)
ax.annotate("0.210", (ep[-1], m95[-1]), textcoords="offset points", xytext=(-6, -14), ha="right", fontsize=9.5)
ax.set_xlabel("训练轮次")
ax.set_ylabel("验证集 mAP")
ax.set_ylim(0, 0.40)
ax.set_xticks([1, 5, 10, 15, 20])
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_map.png"), bbox_inches="tight")
plt.close(fig)

# 图3 测试集 20 类 AP 条形图（按 AP50 升序排列，最高在上）
pc = json.load(open(os.path.join(EVAL, "eval_test.json"), encoding="utf-8"))["per_class"]
pc = sorted(pc, key=lambda x: x["AP50"])
names = [x["name"] for x in pc]
ap50 = [x["AP50"] for x in pc]
ap5095 = [x["AP50-95"] for x in pc]
fig, ax = plt.subplots(figsize=(8.4, 6.6), dpi=170)
y = range(len(names))
h = 0.38
b1 = ax.barh([i + h / 2 for i in y], ap50, height=h, color="#2b6cb0", label="AP50")
b2 = ax.barh([i - h / 2 for i in y], ap5095, height=h, color="#9fb8d6", label="AP50-95")
for b, v in zip(b1, ap50):
    ax.text(v + 0.008, b.get_y() + b.get_height() / 2, "%.3f" % v, va="center", fontsize=8)
ax.set_yticks(list(y))
ax.set_yticklabels(names, fontsize=9.5)
ax.set_xlim(0, 0.80)
ax.set_xlabel("平均精度 AP")
ax.axvline(sum(ap50) / len(ap50), color="#666666", ls="--", lw=1.0)
ax.text(sum(ap50) / len(ap50) + 0.01, -1.0, "mAP50=%.3f" % (sum(ap50) / len(ap50)), fontsize=9, color="#444444")
ax.legend(frameon=False, loc="lower right", fontsize=9.5)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_class_ap.png"), bbox_inches="tight")
plt.close(fig)

# 图4 测试集 PR 曲线（ultralytics 验证器直接产出，原样引用）
shutil.copyfile(os.path.join(EVAL, "BoxPR_curve.png"), os.path.join(OUT, "fig4_pr.png"))

# 图5/图6 检测结果四宫格由 make_det_figs.py 单独生成（放大标签字号），此处不重复绘制

print("done ->", OUT)
for f in sorted(os.listdir(OUT)):
    print(" ", f, os.path.getsize(os.path.join(OUT, f)))
