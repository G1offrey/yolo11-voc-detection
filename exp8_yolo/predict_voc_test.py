# -*- coding: utf-8 -*-
"""实验八 阶段5（可视化部分）：用 best.pt 对选定的8张测试图做预测，保存带框、类别与置信度的检测图。

选定逻辑（固定名单，可复现）：
  008792 两犬，大目标
  009430 15个框，person+car，多目标且小框多
  004640 室内 diningtable/chair/bottle/person
  009704 街景 bus/car/person
  006051 小目标 aeroplane
  005017 cow+person，小目标
  001070 14个 pottedplant，同类密集
  009630 小目标 bottle/cat/pottedplant
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), "实验程序", "实验八 基于YOLO网络的目标识别实验")
if not os.path.isdir(REPO):
    sys.exit("【错误】找不到教师仓库：%s" % REPO)
sys.path.insert(0, REPO)
os.chdir(r"D:/yolo_exp8/weights")

from ultralytics import YOLO  # noqa: E402

IMG_DIR = r"D:/yolo_exp8/datasets/VOC2007/voc_b/images/test"
IDS = ["008792", "009430", "004640", "009704", "006051", "005017", "001070", "009630"]
PROJECT = r"D:/yolo_exp8/runs"


def main():
    weights = r"D:/yolo_exp8/runs/voc_b_adamw/weights/best.pt"
    model = YOLO(weights)
    srcs = [os.path.join(IMG_DIR, i + ".jpg") for i in IDS]
    res = model.predict(source=srcs, imgsz=320, conf=0.25, iou=0.7, device="0",
                        save=True, project=PROJECT, name="voc_b_predict", exist_ok=True, verbose=False)
    for i, r in zip(IDS, res):
        boxes = r.boxes
        desc = []
        if boxes is not None and len(boxes):
            for c, cf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                desc.append(f"{r.names[int(c)]}:{cf:.2f}")
        print(f"{i}.jpg 检出{len(desc)}个: {', '.join(desc)}")


if __name__ == "__main__":
    main()
