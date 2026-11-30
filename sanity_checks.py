import os
import glob
from collections import defaultdict
import random
import cv2

dataset_dir = r"g:\downloads\idd-detection\idd_yolo"
labels_dir = os.path.join(dataset_dir, "labels")
images_dir = os.path.join(dataset_dir, "images")

# 2. No leakage
train_labels = glob.glob(os.path.join(labels_dir, "train", "*.txt"))
val_labels = glob.glob(os.path.join(labels_dir, "val", "*.txt"))

def get_seq(path):
    name = os.path.basename(path)
    return name.split("__")[0]

train_seqs = set(get_seq(p) for p in train_labels)
val_seqs = set(get_seq(p) for p in val_labels)
leakage = train_seqs.intersection(val_seqs)

print(f"Leakage sequences: {len(leakage)}")
if leakage:
    print(f"Leaked seqs: {list(leakage)[:5]}")

# 3. Label validity
num_classes = 7
invalid_files = []
for split, files in [("train", train_labels), ("val", val_labels)]:
    for f in files:
        with open(f, 'r') as fp:
            for line in fp:
                parts = line.strip().split()
                if len(parts) != 5:
                    invalid_files.append((f, "Not 5 parts"))
                    continue
                cls_id = int(parts[0])
                if not (0 <= cls_id < num_classes):
                    invalid_files.append((f, f"Invalid class {cls_id}"))
                coords = [float(x) for x in parts[1:]]
                if any(x < 0 or x > 1 for x in coords):
                    invalid_files.append((f, f"Invalid coords {coords}"))

print(f"Invalid files found: {len(invalid_files)}")

# 4. Visual checks
check_dir = r"g:\downloads\idd-detection\check_overlays"
os.makedirs(check_dir, exist_ok=True)

NAMES = ["person", "bicycle", "motorcycle", "auto_rickshaw", "car", "bus", "truck"]

def get_img_path(label_path, img_dir):
    base = os.path.splitext(os.path.basename(label_path))[0]
    for ext in ['.jpg', '.jpeg', '.png']:
        cand = os.path.join(img_dir, base + ext)
        if os.path.exists(cand):
            return cand
    return None

def draw_boxes(img_path, label_path, out_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read {img_path}")
        return
    h, w = img.shape[:2]
    
    if os.path.exists(label_path):
        with open(label_path, 'r') as fp:
            for line in fp:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    x_center, y_center, width, height = [float(x) for x in parts[1:]]
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, NAMES[cls_id], (x1, max(y1-5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.imwrite(out_path, img)

random.seed(42)
sel_train = random.sample(train_labels, 30) if len(train_labels) >= 30 else train_labels
sel_val = random.sample(val_labels, 10) if len(val_labels) >= 10 else val_labels

for lbl in sel_train:
    img_path = get_img_path(lbl, os.path.join(images_dir, "train"))
    if img_path:
        out_path = os.path.join(check_dir, "train_" + os.path.basename(img_path))
        draw_boxes(img_path, lbl, out_path)

for lbl in sel_val:
    img_path = get_img_path(lbl, os.path.join(images_dir, "val"))
    if img_path:
        out_path = os.path.join(check_dir, "val_" + os.path.basename(img_path))
        draw_boxes(img_path, lbl, out_path)

print(f"Saved {len(sel_train) + len(sel_val)} images to {check_dir}")
