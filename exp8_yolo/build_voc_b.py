# -*- coding: utf-8 -*-
"""实验八 VOC2007 按类均衡抽样（B档：train 2000 / val 300 / test 500）。

输入：D:/yolo_exp8/datasets/VOC2007/raw/VOCdevkit/VOC2007 （VOC2007 原始解压目录）
输出：D:/yolo_exp8/datasets/VOC2007/voc_b/{images,labels}/{train,val,test}
      D:/yolo_exp8/datasets/voc_b.yaml
      D:/yolo_exp8/datasets/VOC2007/sample_stats.json

规则：
- XML 转 YOLO 格式；difficult=1 的目标跳过；坐标裁剪到图像范围；宽高不足 1 像素的框丢弃。
- 一图多类整图保留；保底按“含该类别的图片张数”计。
- 先抽 train 再抽 val（互不重叠）；test 独立。
- 每类保底不足时自动降到该类的可用上限，并记入 sample_stats.json 的 shortfall 字段。
- 训练集预留 20 个背景图（过滤 difficult 后无目标）名额，不足则用带目标图补足。
"""
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

RAW = Path(r"D:/yolo_exp8/datasets/VOC2007/raw/VOCdevkit/VOC2007")
OUT = Path(r"D:/yolo_exp8/datasets/VOC2007/voc_b")
YAML_PATH = Path(r"D:/yolo_exp8/datasets/voc_b.yaml")
STATS_PATH = Path(r"D:/yolo_exp8/datasets/VOC2007/sample_stats.json")

SEED = 42
NAMES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]

SPEC = {
    "train": {"pool": "trainval", "target": 2000, "min_per_class": 70, "bg_slots": 20},
    "val": {"pool": "trainval", "target": 300, "min_per_class": 10, "bg_slots": 0},
    "test": {"pool": "test", "target": 500, "min_per_class": 18, "bg_slots": 0},
}


def read_ids(split_file):
    with open(RAW / "ImageSets" / "Main" / f"{split_file}.txt", encoding="utf-8") as f:
        return [line.strip().split()[0] for line in f if line.strip()]


def convert_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w, h = float(size.find("width").text), float(size.find("height").text)
    objs = []
    for obj in root.iter("object"):
        name = obj.find("name").text.strip()
        if name not in NAMES:
            continue
        diff = obj.find("difficult")
        if diff is not None and int(diff.text.strip()) == 1:
            continue
        bb = obj.find("bndbox")
        xmin, xmax, ymin, ymax = [float(bb.find(k).text) for k in ("xmin", "xmax", "ymin", "ymax")]
        xmin, xmax = max(0.0, min(w, xmin)), max(0.0, min(w, xmax))
        ymin, ymax = max(0.0, min(h, ymin)), max(0.0, min(h, ymax))
        if xmax - xmin < 1.0 or ymax - ymin < 1.0:
            continue
        xc = (xmin + xmax) / 2.0 / w
        yc = (ymin + ymax) / 2.0 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        objs.append((NAMES.index(name), round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)))
    return objs


def sample(pool_ids, img_cls, target, min_per_class, rng, bg_slots=0, exclude=frozenset()):
    cand = [i for i in sorted(pool_ids) if i not in exclude]
    cls_imgs = {c: [i for i in cand if c in img_cls[i]] for c in range(len(NAMES))}
    for c in cls_imgs:
        rng.shuffle(cls_imgs[c])
    chosen, chosen_set, counts = [], set(), Counter()

    def add(i):
        chosen.append(i)
        chosen_set.add(i)
        for c in img_cls[i]:
            counts[c] += 1

    # 1) 每类保底：按可用图数从少到多
    order = sorted(range(len(NAMES)), key=lambda c: len(cls_imgs[c]))
    shortfall = {}
    for c in order:
        got = 0
        for i in cls_imgs[c]:
            if counts[c] >= min_per_class:
                break
            if i not in chosen_set:
                add(i)
                got += 1
        if counts[c] < min_per_class:
            shortfall[NAMES[c]] = {"required": min_per_class, "available": len(cls_imgs[c]), "got": counts[c]}
    # 2) 带目标图补到 label_cap
    label_cap = target - bg_slots
    labeled = [i for i in cand if img_cls[i] and i not in chosen_set]
    rng.shuffle(labeled)
    for i in labeled:
        if len(chosen) >= label_cap:
            break
        add(i)
    if len(chosen) < target and bg_slots:
        bg = [i for i in cand if not img_cls[i] and i not in chosen_set]
        rng.shuffle(bg)
        for i in bg:
            if len(chosen) >= target:
                break
            add(i)
    # 3) 仍不足则任意补
    if len(chosen) < target:
        rest = [i for i in cand if i not in chosen_set]
        rng.shuffle(rest)
        for i in rest:
            if len(chosen) >= target:
                break
            add(i)
    return sorted(chosen), shortfall


def summarize(ids, img_cls, objs):
    per_cls_img = Counter()
    per_cls_box = Counter()
    bg = 0
    total_boxes = 0
    for i in ids:
        if not img_cls[i]:
            bg += 1
        for c in img_cls[i]:
            per_cls_img[NAMES[c]] += 1
        for o in objs[i]:
            per_cls_box[NAMES[o[0]]] += 1
        total_boxes += len(objs[i])
    return {
        "images": len(ids),
        "boxes": total_boxes,
        "background_images": bg,
        "per_class_images": {n: per_cls_img.get(n, 0) for n in NAMES},
        "per_class_boxes": {n: per_cls_box.get(n, 0) for n in NAMES},
    }


def main():
    rng = random.Random(SEED)
    # 全量转换到内存
    objs, img_cls = {}, {}
    for split_file in ("trainval", "test"):
        for i in read_ids(split_file):
            if i in objs:
                continue
            o = convert_xml(RAW / "Annotations" / f"{i}.xml")
            objs[i] = o
            img_cls[i] = sorted({x[0] for x in o})
    pool = {"trainval": read_ids("trainval"), "test": read_ids("test")}

    # 先抽 train（保底70更紧、且池中稀有类像 sheep 仅96张），再抽 val 从剩余池里取；不重叠
    train_ids, train_short = sample(pool["trainval"], img_cls, SPEC["train"]["target"], SPEC["train"]["min_per_class"],
                                    rng, bg_slots=SPEC["train"]["bg_slots"])
    val_ids, val_short = sample(pool["trainval"], img_cls, SPEC["val"]["target"], SPEC["val"]["min_per_class"],
                                rng, exclude=set(train_ids))
    train_set = set(train_ids)
    val_ids = [i for i in val_ids if i not in train_set]
    test_ids, test_short = sample(pool["test"], img_cls, SPEC["test"]["target"], SPEC["test"]["min_per_class"], rng)

    # 写子集
    for split, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for i in ids:
            shutil.copy2(RAW / "JPEGImages" / f"{i}.jpg", img_dir / f"{i}.jpg")
            lines = [f"{c} {xc} {yc} {bw} {bh}" for c, xc, yc, bw, bh in objs[i]]
            (lbl_dir / f"{i}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # 数据集 yaml
    names_block = "\n".join(f"  {k}: {n}" for k, n in enumerate(NAMES))
    yaml_text = (
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"{names_block}\n"
    )
    YAML_PATH.write_text(yaml_text, encoding="utf-8")

    stats = {
        "seed": SEED,
        "voc_root": RAW.as_posix(),
        "subset_root": OUT.as_posix(),
        "yaml": YAML_PATH.as_posix(),
        "spec": SPEC,
        "splits": {
            "train": {**summarize(train_ids, img_cls, objs), "shortfall": train_short, "ids": train_ids},
            "val": {**summarize(val_ids, img_cls, objs), "shortfall": val_short, "ids": val_ids},
            "test": {**summarize(test_ids, img_cls, objs), "shortfall": test_short, "ids": test_ids},
        },
        "overlap_train_val": len(set(train_ids) & set(val_ids)),
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    for split in ("train", "val", "test"):
        s = stats["splits"][split]
        pci = s["per_class_images"]
        print(f"[{split}] 图片 {s['images']}  框 {s['boxes']}  背景图 {s['background_images']}  "
              f"每类图片数 min={min(pci.values())}({min(pci, key=pci.get)}) max={max(pci.values())}({max(pci, key=pci.get)})  "
              f"shortfall={s['shortfall'] or '无'}")
    print("overlap_train_val =", stats["overlap_train_val"])
    print("yaml ->", YAML_PATH)


if __name__ == "__main__":
    main()
