# -*- coding: utf-8 -*-
"""重绘 8 张测试图的检测结果四宫格：调大框内标签字号与线宽，便于打印阅读。

与 predict_voc_test.py 使用同一权重、同一图片名单、同一解码参数（imgsz=320, conf=0.25, iou=0.7），
仅把 Annotator 的 font_size 与 line_width 调大，输出覆盖 report_figs 下的 fig5_det1.png 与 fig6_det2.png。
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUT = os.path.join(BASE, "report_figs")
REPO = os.path.join(os.path.dirname(BASE), "实验程序", "实验八 基于YOLO网络的目标识别实验")
sys.path.insert(0, REPO)
os.chdir(r"D:/yolo_exp8/weights")

from ultralytics import YOLO  # noqa: E402

IMG_DIR = r"D:/yolo_exp8/datasets/VOC2007/voc_b/images/test"
IDS = ["008792", "009430", "004640", "009704", "006051", "005017", "001070", "009630"]
DESC = {
    "004640": "室内餐桌场景", "009430": "小目标行人", "009704": "街景行人", "008792": "两犬大目标",
    "006051": "小目标飞机", "005017": "牛与行人", "001070": "同类密集盆栽", "009630": "室内小目标",
}
FONT_SIZE = 23
LINE_WIDTH = 2


def main():
    model = YOLO(r"D:/yolo_exp8/runs/voc_b_adamw/weights/best.pt")
    srcs = [os.path.join(IMG_DIR, i + ".jpg") for i in IDS]
    res = model.predict(source=srcs, imgsz=320, conf=0.25, iou=0.7, device="0", verbose=False)
    painted = {}
    for i, r in zip(IDS, res):
        painted[i] = np.array(r.plot(font_size=FONT_SIZE, line_width=LINE_WIDTH, pil=True))

    def grid(ids, fname, tags):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=190)
        for ax, i, tag in zip(axes.ravel(), ids, tags):
            ax.imshow(painted[i])
            ax.axis("off")
            ax.set_title("(%s) %s %s" % (tag, i, DESC[i]), fontsize=11, pad=4)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("写出", os.path.join(OUT, fname))

    grid(["004640", "009430", "009704", "008792"], "fig5_det1.png", "abcd")
    grid(["006051", "005017", "001070", "009630"], "fig6_det2.png", "abcd")


if __name__ == "__main__":
    main()
