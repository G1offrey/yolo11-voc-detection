# -*- coding: utf-8 -*-
"""实验八 阶段5：用 best.pt 在 VOC2007 B档测试子集上评估，导出总体/每类AP，并生成检测可视化图。

用法：
  python eval_voc_test.py                    # 默认 batch=4
  python eval_voc_test.py --batch 2 --name voc_b_test

输出（D:/yolo_exp8/runs/<name>/）：
  eval_test.json   总体mAP与20类AP表
  *_batch*.jpg / val_batch*.jpg 预测可视化（由 validator plots 生成）
  predict_images/  选定测试图的 predict 检测框图（含类别与置信度）
"""
import argparse
import json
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

DATA = r"D:/yolo_exp8/datasets/voc_b.yaml"
TEST_IMG_DIR = r"D:/yolo_exp8/datasets/VOC2007/voc_b/images/test"
PROJECT = r"D:/yolo_exp8/runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=r"D:/yolo_exp8/runs/voc_b_adamw/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="voc_b_test")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names

    # 1) 测试集评估
    m = model.val(
        data=DATA,
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        conf=0.001,          # 与ultralytics验证默认一致，AP按全置信度曲线计算
        iou=0.6,
        device=args.device,
        workers=0,
        project=PROJECT,
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    idx = [int(x) for x in m.box.ap_class_index] if hasattr(m.box, "ap_class_index") else []
    ap50 = [float(x) for x in m.box.ap50] if hasattr(m.box, "ap50") else []
    ap50_95 = [float(x) for x in m.box.maps] if hasattr(m.box, "maps") else []
    ap_all = [float(x) for x in m.box.ap] if hasattr(m.box, "ap") else []
    per_class = []
    for k, c in enumerate(idx):
        per_class.append({
            "id": c,
            "name": names.get(c, str(c)),
            "AP50": round(ap50[k], 4) if k < len(ap50) else None,
            "AP50-95": round(ap50_95[k], 4) if k < len(ap50_95) else None,
            "AP": round(ap_all[k], 4) if k < len(ap_all) else None,
        })

    out = {
        "weights": args.weights,
        "split": "test",
        "imgsz": args.imgsz,
        "overall": {
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "mAP50": round(float(m.box.map50), 4),
            "mAP50-95": round(float(m.box.map), 4),
        },
        "per_class": per_class,
    }
    out_path = os.path.join(PROJECT, args.name, "eval_test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n=== 测试集总体 ===")
    print(json.dumps(out["overall"], ensure_ascii=False))
    print("\n=== 20类AP（按AP50降序） ===")
    for pc in sorted(per_class, key=lambda x: -(x["AP50"] or 0)):
        print(f"  {pc['name']:12s} AP50={pc['AP50']:.3f} AP50-95={pc['AP50-95']:.3f} AP_avg={pc['AP']:.3f}")
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
