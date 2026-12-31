# -*- coding: utf-8 -*-
"""把测试集混淆矩阵按正确口径（行=预测类别，列=真值类别）整理成可引用统计。"""
import json
import numpy as np

d = json.load(open(r"D:/yolo_exp8/runs/voc_b_test/confusion_matrix.json", encoding="utf-8"))
m = np.array(d["matrix"], dtype=float)
names = d["names"]
nc = len(names) - 1
print("总GT=%.0f 总预测=%.0f TP=%.0f" % (m[:, :nc].sum(), m[:nc, :].sum(), np.diag(m[:nc, :nc]).sum()))
print("%-12s %4s %4s %4s %4s %4s  主要误判(真值->预测)" % ("class", "GT", "pred", "TP", "FN", "FP"))
for c in range(nc):
    gt = m[:, c].sum()
    pred = m[c, :].sum()
    tp = m[c, c]
    fn = m[nc, c]
    fp = m[c, nc]
    mis = sorted([(m[r, c], names[r]) for r in range(nc) if r != c and m[r, c] > 0], reverse=True)[:2]
    print("%-12s %4.0f %4.0f %4.0f %4.0f %4.0f  %s" % (
        names[c], gt, pred, tp, fn, fp, ", ".join("%.0f->%s" % (v, nm) for v, nm in mis)))
print("--- 成对混淆（真值->预测，>=4）")
pairs = sorted([(m[r, c], names[c], names[r]) for c in range(nc) for r in range(nc) if r != c and m[r, c] >= 4], reverse=True)
for v, t, p in pairs[:15]:
    print("%s->%s: %.0f" % (t, p, v))
print("--- 误检最多的预测类（FP列）")
for c in sorted(range(nc), key=lambda k: -m[k, nc])[:6]:
    print("%s FP=%.0f" % (names[c], m[c, nc]))
