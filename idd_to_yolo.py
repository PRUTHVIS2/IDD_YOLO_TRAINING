#!/usr/bin/env python3
"""
Convert IDD Detection (Pascal-VOC style XML) to a YOLO dataset, keeping only
images that contain an autorickshaw plus a sample of negative images.

Step 1 - see which class names actually exist in YOUR copy of the data:
    python idd_to_yolo.py --idd /path/to/IDD_Detection --scan

Step 2 - build the dataset:
    python idd_to_yolo.py --idd /path/to/IDD_Detection --out /path/to/idd_yolo

Expected layout (standard IDD Detection):
    IDD_Detection/Annotations/<sequence_folder>/<frame>.xml
    IDD_Detection/JPEGImages/<sequence_folder>/<frame>.jpg

Notes
- The <filename> tag inside the XML does NOT always match the real image name
  (your sample says 0000060.jpg but the file is 000006_r.xml), so the image is
  located from the XML's own path instead.
- Train/val split is done per sequence folder (not per frame) so near-identical
  neighbouring frames never land in both splits.
- IDD licence: non-commercial research use, cite the IDD paper, do not
  redistribute the data. Do not use it for plate/face/vehicle identification.
"""
import argparse
import hashlib
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# ---- EDIT THIS: IDD class name -> your class name. Unlisted classes are dropped.
# Run with --scan first and adjust to the names that really appear.
CLASS_MAP = {
    "person": "person",
    "rider": "person",            # person on a two-wheeler; COCO also labels these 'person'
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "autorickshaw": "auto_rickshaw",
    "car": "car",
    "bus": "bus",
    "truck": "truck",             # split into light_commercial / heavy_truck later
    # "rickshaw": "cycle_rickshaw",  # uncomment if you want to keep cycle rickshaws separate
}
TARGET_CLASS = "auto_rickshaw"    # images must contain this to count as positive
NAMES = ["person", "bicycle", "motorcycle", "auto_rickshaw", "car", "bus", "truck"]
IMG_EXTS = (".jpg", ".jpeg", ".png")


def parse_xml(path):
    root = ET.parse(path).getroot()
    w = int(float(root.findtext("size/width")))
    h = int(float(root.findtext("size/height")))
    objs = []
    for o in root.findall("object"):
        name = (o.findtext("name") or "").strip().lower()
        bb = o.find("bndbox")
        if bb is None:
            continue
        xmin, xmax = float(bb.findtext("xmin")), float(bb.findtext("xmax"))
        ymin, ymax = float(bb.findtext("ymin")), float(bb.findtext("ymax"))
        objs.append((name, xmin, ymin, xmax, ymax))
    return w, h, objs


def find_image(xml_path, ann_root, img_root):
    rel = xml_path.relative_to(ann_root).with_suffix("")
    for ext in IMG_EXTS:
        cand = img_root / (str(rel) + ext)
        if cand.exists():
            return cand
    return None


def to_yolo(w, h, xmin, ymin, xmax, ymax):
    xmin, xmax = max(0.0, xmin), min(float(w), xmax)
    ymin, ymax = max(0.0, ymin), min(float(h), ymax)
    if xmax - xmin < 2 or ymax - ymin < 2:
        return None
    return ((xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h, (xmax - xmin) / w, (ymax - ymin) / h)


def split_of(seq_name, val_frac):
    # deterministic per-sequence split
    v = int(hashlib.md5(seq_name.encode()).hexdigest(), 16) % 1000 / 1000
    return "val" if v < val_frac else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idd", required=True, help="IDD_Detection root (contains Annotations/ and JPEGImages/)")
    ap.add_argument("--out", help="output YOLO dataset folder")
    ap.add_argument("--scan", action="store_true", help="only print class-name counts and exit")
    ap.add_argument("--neg-ratio", type=float, default=0.5,
                    help="negatives (no auto) to keep per positive image (default 0.5)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.idd)
    ann_root, img_root = root / "Annotations", root / "JPEGImages"
    if not ann_root.is_dir() or not img_root.is_dir():
        sys.exit(f"Expected {ann_root} and {img_root} to exist.")

    xmls = sorted(ann_root.rglob("*.xml"))
    print(f"Found {len(xmls)} annotation files")

    if a.scan:
        counts, img_with_auto = Counter(), 0
        for x in xmls:
            try:
                _, _, objs = parse_xml(x)
            except Exception as e:
                print("skip", x, e)
                continue
            names = {o[0] for o in objs}
            counts.update(o[0] for o in objs)
            img_with_auto += "autorickshaw" in names
        print("\nClass name -> box count")
        for k, v in counts.most_common():
            print(f"  {k:25s} {v:8d}   {'(mapped)' if k in CLASS_MAP else '(DROPPED)'}")
        print(f"\nImages containing autorickshaw: {img_with_auto}")
        return

    if not a.out:
        sys.exit("--out is required unless --scan is used")
    out = Path(a.out)
    rng = random.Random(a.seed)
    cls_id = {n: i for i, n in enumerate(NAMES)}
    inv_map = {k: v for k, v in CLASS_MAP.items() if v in cls_id}

    pos, neg, no_img = [], [], 0
    for x in xmls:
        try:
            w, h, objs = parse_xml(x)
        except Exception as e:
            print("skip bad xml", x, e)
            continue
        lines = []
        for name, x0, y0, x1, y1 in objs:
            tgt = inv_map.get(name)
            if tgt is None:
                continue
            b = to_yolo(w, h, x0, y0, x1, y1)
            if b:
                lines.append(f"{cls_id[tgt]} " + " ".join(f"{v:.6f}" for v in b))
        if not lines:
            continue
        img = find_image(x, ann_root, img_root)
        if img is None:
            no_img += 1
            continue
        has_auto = any(l.startswith(f"{cls_id[TARGET_CLASS]} ") for l in lines)
        (pos if has_auto else neg).append((x, img, lines))

    rng.shuffle(neg)
    neg = neg[: int(len(pos) * a.neg_ratio)]
    keep = pos + neg
    print(f"positives (with auto): {len(pos)} | negatives kept: {len(neg)} | xml without image: {no_img}")

    stats = Counter()
    for x, img, lines in keep:
        seq = x.parent.relative_to(ann_root).as_posix().replace("/", "_") or "root"
        sp = split_of(seq, a.val_frac)
        stem = f"{seq}__{x.stem}"
        di, dl = out / "images" / sp, out / "labels" / sp
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        dst = di / (stem + img.suffix.lower())
        if a.symlink:
            if not dst.exists():
                dst.symlink_to(img.resolve())
        else:
            shutil.copy2(img, dst)
        (dl / (stem + ".txt")).write_text("\n".join(lines) + "\n")
        stats[sp] += 1
        for l in lines:
            stats[NAMES[int(l.split()[0])]] += 1

    yaml = f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
    yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    (out / "data.yaml").write_text(yaml)

    print(f"train images: {stats['train']} | val images: {stats['val']}")
    print("boxes per class:", {n: stats[n] for n in NAMES})
    print(f"Wrote {out / 'data.yaml'}")
    print("Train with: yolo detect train data=%s model=yolo11s.pt imgsz=640 epochs=80" % (out / "data.yaml"))


if __name__ == "__main__":
    main()
