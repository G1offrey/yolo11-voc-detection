# -*- coding: utf-8 -*-
"""生成实验八报告的 5 张公式图片（matplotlib mathtext 渲染，不依赖 LaTeX）。

统一 fontsize 与 dpi：Word 中按图片原生物理尺寸插入，使全文公式字号一致。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eq_png")
os.makedirs(OUT, exist_ok=True)

DPI = 300
FONTSIZE = 14

EQS = [
    r"$t = s^{\alpha} \cdot u^{\beta}$",
    r"$\mathrm{DFL}(S_i, S_{i+1}) = -\left((y_{i+1} - y)\log S_i + (y - y_i)\log S_{i+1}\right)$",
    r"$\mathrm{IoU} = \frac{|B_{p} \cap B_{g}|}{|B_{p} \cup B_{g}|}$",
    r"$AP = \int_{0}^{1} p(r)\,\mathrm{d}r$",
    r"$mAP = \frac{1}{NT}\sum_{i=1}^{N}\sum_{t=1}^{T} AP_i^{(t)}$",
]

for i, eq in enumerate(EQS, start=1):
    fig = plt.figure(figsize=(10, 1.2), dpi=DPI)
    fig.patch.set_alpha(0)
    fig.text(0.5, 0.5, eq, ha="center", va="center", fontsize=FONTSIZE, color="black")
    path = os.path.join(OUT, "eq%d.png" % i)
    fig.savefig(path, bbox_inches="tight", transparent=True, pad_inches=0.06)
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(path).size
    print("写出", path, "px=%dx%d" % (w, h), "原生宽=%.2fcm 高=%.2fcm" % (w / DPI * 2.54, h / DPI * 2.54))
