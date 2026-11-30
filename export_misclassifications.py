import os
import cv2
import torch
import shutil
from ultralytics import YOLO

def bbox_iou(box1, box2):
    # box: [cx, cy, w, h] (normalized)
    # Convert to [x1, y1, x2, y2]
    b1_x1, b1_x2 = box1[0] - box1[2] / 2, box1[0] + box1[2] / 2
    b1_y1, b1_y2 = box1[1] - box1[3] / 2, box1[1] + box1[3] / 2
    b2_x1, b2_x2 = box2[0] - box2[2] / 2, box2[0] + box2[2] / 2
    b2_y1, b2_y2 = box2[1] - box2[3] / 2, box2[1] + box2[3] / 2

    inter_rect_x1 = max(b1_x1, b2_x1)
    inter_rect_y1 = max(b1_y1, b2_y1)
    inter_rect_x2 = min(b1_x2, b2_x2)
    inter_rect_y2 = min(b1_y2, b2_y2)

    inter_area = max(inter_rect_x2 - inter_rect_x1, 0) * max(inter_rect_y2 - inter_rect_y1, 0)
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    
    iou = inter_area / (b1_area + b2_area - inter_area + 1e-16)
    return iou

def get_gt_labels(label_path):
    if not os.path.exists(label_path):
        return []
    with open(label_path, 'r') as f:
        lines = f.readlines()
    gt = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            c, x, y, w, h = map(float, parts)
            gt.append({'class': int(c), 'box': [x, y, w, h]})
    return gt

def main():
    model_path = 'results/weights/best.pt'
    images_dir = 'idd_yolo/images/val'
    labels_dir = 'idd_yolo/labels/val'
    
    out_dir_auto = 'misclassified_auto_as_car_truck'
    out_dir_truck = 'misclassified_truck_as_auto'
    os.makedirs(out_dir_auto, exist_ok=True)
    os.makedirs(out_dir_truck, exist_ok=True)
    
    model = YOLO(model_path)
    
    auto_count = 0
    truck_count = 0
    max_count = 20
    
    classes = {0: 'person', 1: 'bicycle', 2: 'motorcycle', 3: 'auto_rickshaw', 4: 'car', 5: 'bus', 6: 'truck'}
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    
    print(f"Starting inference on {len(image_files)} validation images...")
    
    for img_name in image_files:
        if auto_count >= max_count and truck_count >= max_count:
            break
            
        img_path = os.path.join(images_dir, img_name)
        label_path = os.path.join(labels_dir, img_name.replace('.jpg', '.txt'))
        
        gt_boxes = get_gt_labels(label_path)
        if not gt_boxes:
            continue
            
        # Run inference
        results = model.predict(img_path, verbose=False)[0]
        
        pred_boxes = []
        for box in results.boxes:
            # normalized cx, cy, w, h
            xywhn = box.xywhn[0].cpu().numpy()
            cls = int(box.cls[0].cpu().item())
            conf = float(box.conf[0].cpu().item())
            # xyxy for drawing
            xyxy = box.xyxy[0].cpu().numpy()
            pred_boxes.append({'class': cls, 'box': xywhn, 'conf': conf, 'xyxy': xyxy})
            
        # Match GT and Pred
        found_auto_as_car_truck = False
        found_truck_as_auto = False
        
        # for drawing
        draw_boxes_auto = []
        draw_boxes_truck = []
        
        for gt in gt_boxes:
            best_iou = 0
            best_pred = None
            for p in pred_boxes:
                iou = bbox_iou(gt['box'], p['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_pred = p
            
            # IoU > 0.4 to count as a match for the same object
            if best_iou > 0.4 and best_pred is not None:
                if gt['class'] == 3 and best_pred['class'] in [4, 6]:
                    found_auto_as_car_truck = True
                    draw_boxes_auto.append((gt, best_pred))
                elif gt['class'] == 6 and best_pred['class'] == 3:
                    found_truck_as_auto = True
                    draw_boxes_truck.append((gt, best_pred))
                    
        if found_auto_as_car_truck and auto_count < max_count:
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            for gt, p in draw_boxes_auto:
                # draw GT box (green)
                gx, gy, gw, gh = gt['box']
                gx1, gy1 = int((gx - gw/2)*w), int((gy - gh/2)*h)
                gx2, gy2 = int((gx + gw/2)*w), int((gy + gh/2)*h)
                cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                cv2.putText(img, 'GT: auto', (gx1, gy1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # draw Pred box (red)
                px1, py1, px2, py2 = map(int, p['xyxy'])
                cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)
                pred_label = f"Pred: {classes[p['class']]} {p['conf']:.2f}"
                cv2.putText(img, pred_label, (px1, py1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
            out_path = os.path.join(out_dir_auto, img_name)
            cv2.imwrite(out_path, img)
            auto_count += 1
            
        if found_truck_as_auto and truck_count < max_count:
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            for gt, p in draw_boxes_truck:
                # draw GT box (green)
                gx, gy, gw, gh = gt['box']
                gx1, gy1 = int((gx - gw/2)*w), int((gy - gh/2)*h)
                gx2, gy2 = int((gx + gw/2)*w), int((gy + gh/2)*h)
                cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                cv2.putText(img, 'GT: truck', (gx1, gy1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # draw Pred box (red)
                px1, py1, px2, py2 = map(int, p['xyxy'])
                cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)
                pred_label = f"Pred: {classes[p['class']]} {p['conf']:.2f}"
                cv2.putText(img, pred_label, (px1, py1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
            out_path = os.path.join(out_dir_truck, img_name)
            cv2.imwrite(out_path, img)
            truck_count += 1
            
    print(f"Exported {auto_count} images of auto_as_car_truck")
    print(f"Exported {truck_count} images of truck_as_auto")

if __name__ == '__main__':
    main()
